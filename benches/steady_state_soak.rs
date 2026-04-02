use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use bf_tree::{BfTree, Config, LeafInsertResult, WalConfig};
use hdrhistogram::Histogram;
use rand::distributions::Distribution;
use rand::Rng;
use zipf::ZipfDistribution;

const CACHE_SIZE: usize = 64 * 1024 * 1024;
const WAL_BUDGET: usize = 256 * 1024 * 1024;
const WAL_SEGMENT_SIZE: usize = 64 * 1024 * 1024;
const MEM_PAGES_MAX_PAGES: usize = 512 * 1024;
const VALUE_SIZE: usize = 64;
const ZIPF_EXPONENT: f64 = 1.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CheckpointPolicy {
    Adaptive,
    Smooth,
}

#[derive(Clone, Debug)]
struct SoakParams {
    seconds: usize,
    interval_seconds: usize,
    writers: usize,
    readers: usize,
    checkpoint_threads: usize,
    preload_items: usize,
    wal_target: usize,
    page_target: usize,
    max_extra_inserts: usize,
    hold_inserts: usize,
    wal_overcommit: usize,
    wal_unbounded_growth: bool,
    defer_mem_page_replay: bool,
    sealed_overlay: bool,
    point_overlay: bool,
    point_overlay_drainer: bool,
    sealed_overlay_drainer: bool,
    checkpoint_policy: CheckpointPolicy,
}

struct SoakSetup {
    _dir: tempfile::TempDir,
    tree: Arc<BfTree>,
    stop: Arc<AtomicBool>,
    next_key: Arc<AtomicU64>,
    visible_count: Arc<AtomicU64>,
    pending_visible: Arc<Mutex<BTreeSet<u64>>>,
    checkpoint_thread: Option<JoinHandle<()>>,
    checkpoint_threads: Vec<JoinHandle<()>>,
    point_overlay_drainer_thread: Option<JoinHandle<()>>,
    sealed_overlay_drainer_thread: Option<JoinHandle<()>>,
    reader_threads: Vec<JoinHandle<Histogram<u64>>>,
    read_ops: Arc<AtomicU64>,
    value: Vec<u8>,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_checkpoint_policy() -> CheckpointPolicy {
    match std::env::var("BFTREE_SOAK_CHECKPOINT_POLICY")
        .ok()
        .as_deref()
    {
        Some("smooth") => CheckpointPolicy::Smooth,
        _ => CheckpointPolicy::Adaptive,
    }
}

fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|s| matches!(s.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(default)
}

fn load_params() -> SoakParams {
    SoakParams {
        seconds: env_usize("BFTREE_SOAK_SECONDS", 120),
        interval_seconds: env_usize("BFTREE_SOAK_INTERVAL_SECONDS", 5),
        writers: env_usize("BFTREE_SOAK_WRITERS", 2).max(1),
        readers: env_usize("BFTREE_SOAK_READERS", 2),
        checkpoint_threads: env_usize("BFTREE_SOAK_CHECKPOINT_THREADS", 1),
        preload_items: env_usize("BFTREE_SOAK_PRELOAD", 1_000_000),
        wal_target: env_usize("BFTREE_SOAK_WAL_TARGET", WAL_BUDGET * 3 / 4),
        page_target: env_usize("BFTREE_SOAK_PAGE_TARGET", MEM_PAGES_MAX_PAGES * 3 / 4),
        max_extra_inserts: env_usize("BFTREE_SOAK_MAX_EXTRA", 2_000_000),
        hold_inserts: env_usize("BFTREE_SOAK_HOLD_INSERTS", 200_000),
        wal_overcommit: env_usize("BFTREE_SOAK_WAL_OVERCOMMIT", 0),
        wal_unbounded_growth: env_bool("BFTREE_SOAK_WAL_UNBOUNDED", false),
        defer_mem_page_replay: env_bool("BFTREE_SOAK_DEFER_MEM_PAGE_REPLAY", false),
        sealed_overlay: env_bool("BFTREE_SOAK_SEALED_OVERLAY", false),
        point_overlay: env_bool("BFTREE_SOAK_POINT_OVERLAY", false),
        point_overlay_drainer: env_bool("BFTREE_SOAK_POINT_OVERLAY_DRAINER", true),
        sealed_overlay_drainer: env_bool("BFTREE_SOAK_SEALED_OVERLAY_DRAINER", true),
        checkpoint_policy: env_checkpoint_policy(),
    }
}

fn hash_key(key: impl Hash) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

fn choose_zipf(rng: &mut impl Rng, exponent: f64, written_count: u64) -> u64 {
    if written_count == 0 {
        return 0;
    }
    written_count
        - ZipfDistribution::new(written_count as usize, exponent)
            .unwrap()
            .sample(rng) as u64
}

fn make_value() -> Vec<u8> {
    vec![0x5Au8; VALUE_SIZE]
}

fn current_rss_kb() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let mut info = std::mem::MaybeUninit::<libc::mach_task_basic_info>::zeroed();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        let status = unsafe {
            libc::task_info(
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                info.as_mut_ptr() as libc::task_info_t,
                &mut count,
            )
        };
        if status != libc::KERN_SUCCESS {
            return None;
        }
        let info = unsafe { info.assume_init() };
        return Some((info.resident_size as usize) / 1024);
    }

    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let resident_pages = statm.split_whitespace().nth(1)?.parse::<usize>().ok()?;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return None;
        }
        return Some(resident_pages * (page_size as usize) / 1024);
    }

    #[allow(unreachable_code)]
    None
}

fn make_config(
    db_path: &str,
    wal_path: &str,
    wal_overcommit: usize,
    wal_unbounded_growth: bool,
    defer_mem_page_replay: bool,
    sealed_overlay: bool,
    point_overlay: bool,
) -> Config {
    let mut config = Config::new(db_path, CACHE_SIZE);
    config.cb_min_record_size(4);
    config.evict_target_size(64 * 1024);
    config.mem_pages_max_pages(MEM_PAGES_MAX_PAGES);
    config.defer_mem_page_replay(defer_mem_page_replay);
    config.seal_mem_page_overlay(sealed_overlay);
    config.point_wal_overlay(point_overlay);

    let mut wal_config = WalConfig::new(wal_path);
    wal_config
        .total_budget(WAL_BUDGET)
        .overcommit_budget(wal_overcommit)
        .allow_unbounded_growth(wal_unbounded_growth)
        .max_segment_size(WAL_SEGMENT_SIZE);
    config.enable_write_ahead_log(Arc::new(wal_config));

    config
}

fn run_checkpoint_smooth_cycle(
    tree: &Arc<BfTree>,
    wal_used: usize,
    page_count: usize,
    wal_pressure_start: usize,
    wal_pressure_medium: usize,
    wal_pressure_high: usize,
    wal_pressure_severe: usize,
    page_pressure_start: usize,
    page_pressure_medium: usize,
    page_pressure_high: usize,
    page_pressure_severe: usize,
) -> bool {
    let (burst_count, flush_pages, sleep_ms) =
        if page_count >= page_pressure_severe || wal_used >= wal_pressure_severe {
            (4usize, 32usize, 0u64)
        } else if page_count >= page_pressure_high || wal_used >= wal_pressure_high {
            (3, 24, 0)
        } else if page_count >= page_pressure_medium || wal_used >= wal_pressure_medium {
            (2, 16, 2)
        } else if page_count >= page_pressure_start || wal_used >= wal_pressure_start {
            (1, 16, 10)
        } else {
            (1, 8, 40)
        };

    for burst in 0..burst_count {
        tree.checkpoint(flush_pages);

        let next_page_count = tree
            .mem_pages
            .as_ref()
            .map(|mem_pages| mem_pages.page_count())
            .unwrap_or(0);
        let next_wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);

        if next_page_count < page_pressure_start && next_wal_used < wal_pressure_start {
            break;
        }

        if burst + 1 < burst_count {
            std::thread::yield_now();
        }
    }

    if sleep_ms == 0 {
        std::thread::yield_now();
        true
    } else {
        std::thread::sleep(Duration::from_millis(sleep_ms));
        false
    }
}

fn spawn_checkpoint_thread(
    tree: Arc<BfTree>,
    stop: Arc<AtomicBool>,
    policy: CheckpointPolicy,
    drain_overlays_in_checkpoint: bool,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let page_pressure_start = MEM_PAGES_MAX_PAGES / 8;
        let page_pressure_medium = MEM_PAGES_MAX_PAGES / 4;
        let page_pressure_high = MEM_PAGES_MAX_PAGES * 3 / 8;
        let page_pressure_severe = MEM_PAGES_MAX_PAGES / 2;
        let wal_pressure_start = WAL_BUDGET * 3 / 8;
        let wal_pressure_medium = WAL_BUDGET / 2;
        let wal_pressure_high = WAL_BUDGET * 5 / 8;
        let wal_pressure_severe = WAL_BUDGET * 3 / 4;
        let overlay_pressure_start = 64 * 1024 * 1024;
        let overlay_pressure_medium = 256 * 1024 * 1024;
        let overlay_pressure_high = 512 * 1024 * 1024;
        let overlay_pressure_severe = 1024 * 1024 * 1024;

        while !stop.load(Ordering::Relaxed) {
            let page_count = tree
                .mem_pages
                .as_ref()
                .map(|mem_pages| mem_pages.page_count())
                .unwrap_or(0);
            let mem_page_bytes = tree
                .mem_pages
                .as_ref()
                .map(|mem_pages| mem_pages.total_bytes())
                .unwrap_or(0);
            let wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
            let point_overlay_bytes = tree
                .point_overlay_stats()
                .map(|(bytes, _)| bytes)
                .unwrap_or(0);
            let sealed_overlay_bytes = tree
                .sealed_overlay_stats()
                .map(|(bytes, _)| bytes)
                .unwrap_or(0);
            let transient_overlay_bytes = point_overlay_bytes.saturating_add(sealed_overlay_bytes);
            let prefer_overlay_materialization = !drain_overlays_in_checkpoint
                && (sealed_overlay_bytes >= 32 * 1024 * 1024
                    || (transient_overlay_bytes >= overlay_pressure_start
                        && page_count <= page_pressure_start.max(16))
                    || (wal_used >= wal_pressure_high && transient_overlay_bytes > 0)
                    || (transient_overlay_bytes >= overlay_pressure_medium
                        && transient_overlay_bytes
                            >= mem_page_bytes.saturating_mul(4).max(128 * 1024 * 1024)));

            if policy == CheckpointPolicy::Smooth {
                run_checkpoint_smooth_cycle(
                    &tree,
                    wal_used,
                    page_count,
                    wal_pressure_start,
                    wal_pressure_medium,
                    wal_pressure_high,
                    wal_pressure_severe,
                    page_pressure_start,
                    page_pressure_medium,
                    page_pressure_high,
                    page_pressure_severe,
                );
                continue;
            }

            let (sleep_ms, flush_pages, checkpoint_first) = if page_count >= page_pressure_severe
                || wal_used >= wal_pressure_severe
                || transient_overlay_bytes >= overlay_pressure_severe
            {
                (0, 256, true)
            } else if page_count >= page_pressure_high
                || wal_used >= wal_pressure_high
                || transient_overlay_bytes >= overlay_pressure_high
            {
                (1, 128, true)
            } else if page_count >= page_pressure_medium
                || wal_used >= wal_pressure_medium
                || transient_overlay_bytes >= overlay_pressure_medium
            {
                (2, 96, true)
            } else if page_count >= page_pressure_start
                || wal_used >= wal_pressure_start
                || transient_overlay_bytes >= overlay_pressure_start
            {
                (8, 64, false)
            } else {
                (40, 32, false)
            };

            if checkpoint_first {
                if drain_overlays_in_checkpoint || prefer_overlay_materialization {
                    tree.checkpoint(flush_pages);
                } else {
                    tree.checkpoint_flush_only(flush_pages);
                }

                let page_count = tree
                    .mem_pages
                    .as_ref()
                    .map(|mem_pages| mem_pages.page_count())
                    .unwrap_or(0);
                let wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
                let point_overlay_bytes = tree
                    .point_overlay_stats()
                    .map(|(bytes, _)| bytes)
                    .unwrap_or(0);
                let sealed_overlay_bytes = tree
                    .sealed_overlay_stats()
                    .map(|(bytes, _)| bytes)
                    .unwrap_or(0);
                let transient_overlay_bytes =
                    point_overlay_bytes.saturating_add(sealed_overlay_bytes);

                if page_count >= page_pressure_high
                    || wal_used >= wal_pressure_high
                    || transient_overlay_bytes >= overlay_pressure_high
                {
                    std::thread::yield_now();
                    continue;
                }

                std::thread::sleep(Duration::from_millis(sleep_ms));
            } else {
                std::thread::sleep(Duration::from_millis(sleep_ms));
                if drain_overlays_in_checkpoint || prefer_overlay_materialization {
                    tree.checkpoint(flush_pages);
                } else {
                    tree.checkpoint_flush_only(flush_pages);
                }
            }
        }
    })
}

fn spawn_reader_thread(
    tree: Arc<BfTree>,
    visible_count: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    read_ops: Arc<AtomicU64>,
) -> JoinHandle<Histogram<u64>> {
    std::thread::spawn(move || {
        let mut rng = rand::thread_rng();
        let mut buf = vec![0u8; 1024];
        let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();

        while !stop.load(Ordering::Relaxed) {
            let written = visible_count.load(Ordering::Relaxed);
            let x = choose_zipf(&mut rng, ZIPF_EXPONENT, written);
            let key = hash_key(x).to_be_bytes();
            let start = Instant::now();
            let _ = tree.read(&key, &mut buf);
            let elapsed = start.elapsed().as_nanos() as u64;
            hist.record(elapsed.max(1)).unwrap();
            read_ops.fetch_add(1, Ordering::Relaxed);
        }

        hist
    })
}

fn spawn_point_overlay_drainer_thread(tree: Arc<BfTree>, stop: Arc<AtomicBool>) -> JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let point_overlay_bytes = tree
                .point_overlay_stats()
                .map(|(bytes, _)| bytes)
                .unwrap_or(0);
            let rss_bytes = current_rss_kb().unwrap_or(0).saturating_mul(1024);

            let (budget, bursts, sleep_ms) = if rss_bytes >= 5 * 1024 * 1024 * 1024
                || point_overlay_bytes >= 1024 * 1024 * 1024
            {
                (2_097_152usize, 4usize, 0u64)
            } else if rss_bytes >= 3 * 1024 * 1024 * 1024
                || point_overlay_bytes >= 512 * 1024 * 1024
            {
                (1_048_576usize, 3usize, 0u64)
            } else if rss_bytes >= 2 * 1024 * 1024 * 1024
                || point_overlay_bytes >= 256 * 1024 * 1024
            {
                (524_288usize, 2usize, 0u64)
            } else if point_overlay_bytes >= 64 * 1024 * 1024 {
                (262_144usize, 1usize, 1u64)
            } else if point_overlay_bytes > 0 {
                (65_536usize, 1usize, 5u64)
            } else {
                (0usize, 0usize, 25u64)
            };

            if budget > 0 {
                let mut drained_total = 0usize;
                for _ in 0..bursts {
                    let drained = tree.drain_point_overlay(budget);
                    drained_total = drained_total.saturating_add(drained);
                    if drained < budget {
                        break;
                    }
                }
                if drained_total > 0 {
                    std::thread::yield_now();
                    continue;
                }
            }

            if sleep_ms == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
    })
}

fn spawn_sealed_overlay_drainer_thread(tree: Arc<BfTree>, stop: Arc<AtomicBool>) -> JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let sealed_overlay_bytes = tree
                .sealed_overlay_stats()
                .map(|(bytes, _)| bytes)
                .unwrap_or(0);
            let rss_bytes = current_rss_kb().unwrap_or(0).saturating_mul(1024);

            let (budget, bursts, sleep_ms) = if rss_bytes >= 5 * 1024 * 1024 * 1024
                || sealed_overlay_bytes >= 1536 * 1024 * 1024
            {
                (1_048_576usize, 6usize, 0u64)
            } else if rss_bytes >= 3 * 1024 * 1024 * 1024
                || sealed_overlay_bytes >= 1024 * 1024 * 1024
            {
                (524_288usize, 4usize, 0u64)
            } else if rss_bytes >= 2 * 1024 * 1024 * 1024
                || sealed_overlay_bytes >= 512 * 1024 * 1024
            {
                (262_144usize, 3usize, 0u64)
            } else if sealed_overlay_bytes >= 128 * 1024 * 1024 {
                (131_072usize, 2usize, 0u64)
            } else if sealed_overlay_bytes > 0 {
                (32_768usize, 1usize, 2u64)
            } else {
                (0usize, 0usize, 25u64)
            };

            if budget > 0 {
                let mut drained_total = 0usize;
                for _ in 0..bursts {
                    let drained = tree.drain_sealed_overlay(budget);
                    drained_total = drained_total.saturating_add(drained);
                    if drained < budget {
                        break;
                    }
                }
                if drained_total > 0 {
                    std::thread::yield_now();
                    continue;
                }
            }

            if sleep_ms == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
    })
}

fn advance_visible_prefix(
    visible_count: &AtomicU64,
    pending_visible: &Mutex<BTreeSet<u64>>,
    inserted_count: u64,
) {
    let mut pending = pending_visible.lock().unwrap();
    let current = visible_count.load(Ordering::Relaxed);
    if inserted_count <= current {
        return;
    }

    if inserted_count == current + 1 {
        let mut next = inserted_count;
        while pending.remove(&(next + 1)) {
            next += 1;
        }
        visible_count.store(next, Ordering::Relaxed);
    } else {
        pending.insert(inserted_count);
    }
}

fn preload(tree: &Arc<BfTree>, visible_count: &Arc<AtomicU64>, start: u64, end: u64, value: &[u8]) {
    for x in start..end {
        let key = hash_key(x).to_be_bytes();
        let result = tree.insert(&key, value);
        assert!(matches!(result, LeafInsertResult::Success));
        visible_count.store(x + 1, Ordering::Relaxed);
    }
}

fn catch_up_after_preload(tree: &Arc<BfTree>) {
    let mut stable_rounds = 0usize;
    for _ in 0..128 {
        tree.checkpoint(256);

        let wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
        let mem_pages_count = tree
            .mem_pages
            .as_ref()
            .map(|mem_pages| mem_pages.page_count())
            .unwrap_or(0);
        let point_overlay_entries = tree
            .point_overlay_stats()
            .map(|(_, entries)| entries)
            .unwrap_or(0);

        if wal_used <= WAL_BUDGET / 8 && mem_pages_count == 0 && point_overlay_entries == 0 {
            stable_rounds += 1;
            if stable_rounds >= 3 {
                break;
            }
        } else {
            stable_rounds = 0;
        }
    }
}

fn warm_to_pressure(
    tree: &Arc<BfTree>,
    visible_count: &Arc<AtomicU64>,
    mut next_key: u64,
    value: &[u8],
    wal_target: usize,
    page_target: usize,
    max_extra_inserts: usize,
) -> u64 {
    for _ in 0..max_extra_inserts {
        let key = hash_key(next_key).to_be_bytes();
        let result = tree.insert(&key, value);
        assert!(matches!(result, LeafInsertResult::Success));
        next_key += 1;
        visible_count.store(next_key, Ordering::Relaxed);

        let wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
        let page_count = tree
            .mem_pages
            .as_ref()
            .map(|mem_pages| mem_pages.page_count())
            .unwrap_or(0);

        if wal_used >= wal_target && page_count >= page_target {
            break;
        }
    }
    next_key
}

fn sustain_pressure(
    tree: &Arc<BfTree>,
    visible_count: &Arc<AtomicU64>,
    mut next_key: u64,
    value: &[u8],
    extra_inserts: usize,
) -> u64 {
    for _ in 0..extra_inserts {
        let key = hash_key(next_key).to_be_bytes();
        let result = tree.insert(&key, value);
        assert!(matches!(result, LeafInsertResult::Success));
        next_key += 1;
        visible_count.store(next_key, Ordering::Relaxed);
    }
    next_key
}

fn build_setup(params: &SoakParams) -> SoakSetup {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("steady.db");
    let wal_path = dir.path().join("steady_wal");
    let db_path_str = db_path.to_str().unwrap().to_string();
    let wal_path_str = wal_path.to_str().unwrap().to_string();
    let stop = Arc::new(AtomicBool::new(false));
    let next_key = Arc::new(AtomicU64::new(0));
    let visible_count = Arc::new(AtomicU64::new(0));
    let pending_visible = Arc::new(Mutex::new(BTreeSet::new()));
    let read_ops = Arc::new(AtomicU64::new(0));
    let value = make_value();
    let preload_config = make_config(
        &db_path_str,
        &wal_path_str,
        params.wal_overcommit,
        params.wal_unbounded_growth,
        params.defer_mem_page_replay,
        params.sealed_overlay,
        false,
    );
    let preload_tree = Arc::new(BfTree::with_config(preload_config, None).unwrap());

    preload(
        &preload_tree,
        &visible_count,
        0,
        params.preload_items as u64,
        &value,
    );
    next_key.store(params.preload_items as u64, Ordering::Relaxed);
    catch_up_after_preload(&preload_tree);
    preload_tree.persist();
    preload_tree.sync_data();
    drop(preload_tree);

    let runtime_config = make_config(
        &db_path_str,
        &wal_path_str,
        params.wal_overcommit,
        params.wal_unbounded_growth,
        params.defer_mem_page_replay,
        params.sealed_overlay,
        params.point_overlay,
    );
    let tree = Arc::new(BfTree::with_config(runtime_config, None).unwrap());

    let mut checkpoint_threads = Vec::with_capacity(params.checkpoint_threads);
    let drain_overlays_in_checkpoint =
        !(params.point_overlay && (params.point_overlay_drainer || params.sealed_overlay_drainer));
    for _ in 0..params.checkpoint_threads {
        checkpoint_threads.push(spawn_checkpoint_thread(
            Arc::clone(&tree),
            Arc::clone(&stop),
            params.checkpoint_policy,
            drain_overlays_in_checkpoint,
        ));
    }

    let point_overlay_drainer_thread = if params.point_overlay && params.point_overlay_drainer {
        Some(spawn_point_overlay_drainer_thread(
            Arc::clone(&tree),
            Arc::clone(&stop),
        ))
    } else {
        None
    };
    let sealed_overlay_drainer_thread = if params.point_overlay && params.sealed_overlay_drainer {
        Some(spawn_sealed_overlay_drainer_thread(
            Arc::clone(&tree),
            Arc::clone(&stop),
        ))
    } else {
        None
    };

    let mut reader_threads = Vec::with_capacity(params.readers);
    for _ in 0..params.readers {
        reader_threads.push(spawn_reader_thread(
            Arc::clone(&tree),
            Arc::clone(&visible_count),
            Arc::clone(&stop),
            Arc::clone(&read_ops),
        ));
    }

    let next_key_value = warm_to_pressure(
        &tree,
        &visible_count,
        params.preload_items as u64,
        &value,
        params.wal_target,
        params.page_target,
        params.max_extra_inserts,
    );
    let next_key_value = sustain_pressure(
        &tree,
        &visible_count,
        next_key_value,
        &value,
        params.hold_inserts,
    );
    next_key.store(next_key_value, Ordering::Relaxed);

    let final_wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
    let final_page_count = tree
        .mem_pages
        .as_ref()
        .map(|mem_pages| mem_pages.page_count())
        .unwrap_or(0);
    let (final_overlay_bytes, final_overlay_pages) = tree.sealed_overlay_stats().unwrap_or((0, 0));
    let (final_point_overlay_bytes, final_point_overlay_entries) =
        tree.point_overlay_stats().unwrap_or((0, 0));
    eprintln!(
        "steady_state_soak/setup preload={} warm_wal={} warm_pages={} hold_inserts={} wal_overcommit={} wal_unbounded_growth={} defer_mem_page_replay={} sealed_overlay={} point_overlay={} reached_wal={} reached_pages={} final_wal={} final_pages={} final_overlay_mb={:.1} final_overlay_pages={} final_point_overlay_mb={:.1} final_point_overlay_entries={}",
        params.preload_items,
        params.wal_target,
        params.page_target,
        params.hold_inserts,
        params.wal_overcommit,
        params.wal_unbounded_growth,
        params.defer_mem_page_replay,
        params.sealed_overlay,
        params.point_overlay,
        final_wal_used >= params.wal_target,
        final_page_count >= params.page_target,
        final_wal_used,
        final_page_count,
        final_overlay_bytes as f64 / (1024.0 * 1024.0),
        final_overlay_pages,
        final_point_overlay_bytes as f64 / (1024.0 * 1024.0),
        final_point_overlay_entries
    );

    SoakSetup {
        _dir: dir,
        tree,
        stop,
        next_key,
        visible_count,
        pending_visible,
        checkpoint_thread: None,
        checkpoint_threads,
        point_overlay_drainer_thread,
        sealed_overlay_drainer_thread,
        reader_threads,
        read_ops,
        value,
    }
}

fn spawn_writer_thread(
    tree: Arc<BfTree>,
    deadline: Instant,
    next_key: Arc<AtomicU64>,
    visible_count: Arc<AtomicU64>,
    pending_visible: Arc<Mutex<BTreeSet<u64>>>,
    write_ops: Arc<AtomicU64>,
    value: Vec<u8>,
) -> JoinHandle<Histogram<u64>> {
    std::thread::spawn(move || {
        let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();

        while Instant::now() < deadline {
            let key_id = next_key.fetch_add(1, Ordering::Relaxed);
            let key = hash_key(key_id).to_be_bytes();
            let start = Instant::now();
            let result = tree.insert(&key, &value);
            let elapsed = start.elapsed().as_nanos() as u64;
            assert!(matches!(result, LeafInsertResult::Success));
            hist.record(elapsed.max(1)).unwrap();
            write_ops.fetch_add(1, Ordering::Relaxed);
            advance_visible_prefix(&visible_count, &pending_visible, key_id + 1);
        }

        hist
    })
}

fn print_histogram(name: &str, hist: &Histogram<u64>) {
    eprintln!(
        "{} histogram: count={} mean={:.1}ns p50={}ns p90={}ns p95={}ns p99={}ns p999={}ns max={}ns",
        name,
        hist.len(),
        hist.mean(),
        hist.value_at_quantile(0.50),
        hist.value_at_quantile(0.90),
        hist.value_at_quantile(0.95),
        hist.value_at_quantile(0.99),
        hist.value_at_quantile(0.999),
        hist.max(),
    );
}

fn main() {
    let params = load_params();
    let mut setup = build_setup(&params);
    let write_ops = Arc::new(AtomicU64::new(0));
    let deadline = Instant::now() + Duration::from_secs(params.seconds as u64);
    let start = Instant::now();
    let mut writer_threads = Vec::with_capacity(params.writers);

    for _ in 0..params.writers {
        writer_threads.push(spawn_writer_thread(
            Arc::clone(&setup.tree),
            deadline,
            Arc::clone(&setup.next_key),
            Arc::clone(&setup.visible_count),
            Arc::clone(&setup.pending_visible),
            Arc::clone(&write_ops),
            setup.value.clone(),
        ));
    }

    let mut last_write_ops = 0u64;
    let mut last_read_ops = 0u64;
    while Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let sleep_for = Duration::from_secs(params.interval_seconds as u64).min(remaining);
        if sleep_for.is_zero() {
            break;
        }
        std::thread::sleep(sleep_for);

        let (wal_used, wal_capacity, wal_total) = setup.tree.wal_usage().unwrap_or((0, 0, 0));
        let mem_pages = setup.tree.mem_pages.as_ref();
        let mem_pages_bytes = mem_pages.map(|m| m.total_bytes()).unwrap_or(0);
        let mem_pages_count = mem_pages.map(|m| m.page_count()).unwrap_or(0);
        let (sealed_overlay_bytes, sealed_overlay_pages) =
            setup.tree.sealed_overlay_stats().unwrap_or((0, 0));
        let (point_overlay_bytes, point_overlay_entries) =
            setup.tree.point_overlay_stats().unwrap_or((0, 0));
        let rss_kb = current_rss_kb().unwrap_or(0);
        let total_write_ops = write_ops.load(Ordering::Relaxed);
        let total_read_ops = setup.read_ops.load(Ordering::Relaxed);
        let write_delta = total_write_ops.saturating_sub(last_write_ops);
        let read_delta = total_read_ops.saturating_sub(last_read_ops);
        last_write_ops = total_write_ops;
        last_read_ops = total_read_ops;
        let metrics = setup.tree.wal_metrics.report_and_reset();

        eprintln!(
            "rss: {:.1}MB | mem_pages: {:.1}MB/{} | sealed_overlay: {:.1}MB/{} | point_overlay: {:.1}MB/{} | wal={}/{}MB wal_total={:.1}GB | writes={} reads={} | {} (time: {:.3}s)",
            rss_kb as f64 / 1024.0,
            mem_pages_bytes as f64 / (1024.0 * 1024.0),
            mem_pages_count,
            sealed_overlay_bytes as f64 / (1024.0 * 1024.0),
            sealed_overlay_pages,
            point_overlay_bytes as f64 / (1024.0 * 1024.0),
            point_overlay_entries,
            wal_used / (1024 * 1024),
            wal_capacity / (1024 * 1024),
            wal_total as f64 / (1024.0 * 1024.0 * 1024.0),
            write_delta,
            read_delta,
            metrics,
            start.elapsed().as_secs_f64(),
        );
    }

    setup.stop.store(true, Ordering::Relaxed);

    let mut write_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for handle in writer_threads {
        write_hist.add(&handle.join().unwrap()).unwrap();
    }

    let mut read_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for handle in setup.reader_threads.drain(..) {
        read_hist.add(&handle.join().unwrap()).unwrap();
    }

    if let Some(handle) = setup.checkpoint_thread.take() {
        let _ = handle.join();
    }
    for handle in setup.checkpoint_threads.drain(..) {
        let _ = handle.join();
    }
    if let Some(handle) = setup.point_overlay_drainer_thread.take() {
        let _ = handle.join();
    }
    if let Some(handle) = setup.sealed_overlay_drainer_thread.take() {
        let _ = handle.join();
    }

    print_histogram("write", &write_hist);
    print_histogram("point_read", &read_hist);
}
