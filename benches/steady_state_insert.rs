use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, SamplingMode};
use hdrhistogram::Histogram;
use rand::distributions::Distribution;
use rand::Rng;
use zipf::ZipfDistribution;

use bf_tree::{BfTree, Config, LeafInsertResult, WalConfig};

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PressureProfile {
    Mid,
    Late,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_checkpoint_policy() -> CheckpointPolicy {
    match std::env::var("BFTREE_STEADY_CHECKPOINT_POLICY")
        .ok()
        .as_deref()
    {
        Some("smooth") => CheckpointPolicy::Smooth,
        _ => CheckpointPolicy::Adaptive,
    }
}

fn env_pressure_profile() -> PressureProfile {
    match std::env::var("BFTREE_STEADY_PRESSURE_PROFILE")
        .ok()
        .as_deref()
    {
        Some("mid") => PressureProfile::Mid,
        _ => PressureProfile::Late,
    }
}

fn env_wal_overcommit() -> usize {
    env_usize("BFTREE_STEADY_WAL_OVERCOMMIT", 0)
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

fn make_config(db_path: &str, wal_path: &str) -> Config {
    let wal_overcommit = env_wal_overcommit();
    let mut config = Config::new(db_path, CACHE_SIZE);
    config.cb_min_record_size(4);
    config.evict_target_size(64 * 1024);
    config.mem_pages_max_pages(MEM_PAGES_MAX_PAGES);

    let mut wal_config = WalConfig::new(wal_path);
    wal_config
        .total_budget(WAL_BUDGET)
        .overcommit_budget(wal_overcommit)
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

        while !stop.load(Ordering::Relaxed) {
            let page_count = tree
                .mem_pages
                .as_ref()
                .map(|mem_pages| mem_pages.page_count())
                .unwrap_or(0);
            let wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);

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

            let (sleep_ms, flush_pages, checkpoint_first) =
                if page_count >= page_pressure_severe || wal_used >= wal_pressure_severe {
                    (1, 128, true)
                } else if page_count >= page_pressure_high || wal_used >= wal_pressure_high {
                    (2, 96, true)
                } else if page_count >= page_pressure_medium || wal_used >= wal_pressure_medium {
                    (8, 64, false)
                } else if page_count >= page_pressure_start || wal_used >= wal_pressure_start {
                    (20, 32, false)
                } else {
                    (75, 16, false)
                };

            if checkpoint_first {
                tree.checkpoint(flush_pages);

                let page_count = tree
                    .mem_pages
                    .as_ref()
                    .map(|mem_pages| mem_pages.page_count())
                    .unwrap_or(0);
                let wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);

                if page_count >= page_pressure_high || wal_used >= wal_pressure_high {
                    std::thread::yield_now();
                    continue;
                }

                std::thread::sleep(Duration::from_millis(sleep_ms));
            } else {
                std::thread::sleep(Duration::from_millis(sleep_ms));
                tree.checkpoint(flush_pages);
            }
        }
    })
}

fn spawn_reader_thread(
    tree: Arc<BfTree>,
    visible_count: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut rng = rand::thread_rng();
        let mut buf = vec![0u8; 1024];
        while !stop.load(Ordering::Relaxed) {
            let written = visible_count.load(Ordering::Relaxed);
            let x = choose_zipf(&mut rng, ZIPF_EXPONENT, written);
            let key = hash_key(x).to_be_bytes();
            let _ = tree.read(&key, &mut buf);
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

struct BenchSetup {
    _dir: tempfile::TempDir,
    tree: Arc<BfTree>,
    stop: Arc<AtomicBool>,
    next_key: Arc<AtomicU64>,
    visible_count: Arc<AtomicU64>,
    pending_visible: Arc<Mutex<BTreeSet<u64>>>,
    checkpoint_thread: Option<JoinHandle<()>>,
    reader_threads: Vec<JoinHandle<()>>,
    value: Vec<u8>,
}

impl Drop for BenchSetup {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.checkpoint_thread.take() {
            let _ = handle.join();
        }
        for handle in self.reader_threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn build_setup(reader_count: usize) -> BenchSetup {
    let pressure_profile = env_pressure_profile();
    let preload_items = env_usize("BFTREE_STEADY_PRELOAD", 1_000_000);
    let (default_wal_target, default_page_target, default_max_extra, default_hold_inserts) =
        match pressure_profile {
            PressureProfile::Mid => (
                WAL_BUDGET / 2,
                MEM_PAGES_MAX_PAGES / 4,
                1_000_000usize,
                0usize,
            ),
            PressureProfile::Late => (
                WAL_BUDGET * 3 / 4,
                MEM_PAGES_MAX_PAGES * 3 / 4,
                2_000_000usize,
                200_000usize,
            ),
        };
    let wal_target = env_usize("BFTREE_STEADY_WAL_TARGET", default_wal_target);
    let page_target = env_usize("BFTREE_STEADY_PAGE_TARGET", default_page_target);
    let max_extra_inserts = env_usize("BFTREE_STEADY_MAX_EXTRA", default_max_extra);
    let hold_inserts = env_usize("BFTREE_STEADY_HOLD_INSERTS", default_hold_inserts);
    let checkpoint_policy = env_checkpoint_policy();

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("steady.db");
    let wal_path = dir.path().join("steady_wal");
    let config = make_config(db_path.to_str().unwrap(), wal_path.to_str().unwrap());
    let tree = Arc::new(BfTree::with_config(config, None).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let next_key = Arc::new(AtomicU64::new(0));
    let visible_count = Arc::new(AtomicU64::new(0));
    let pending_visible = Arc::new(Mutex::new(BTreeSet::new()));
    let value = make_value();

    let checkpoint_thread =
        spawn_checkpoint_thread(Arc::clone(&tree), Arc::clone(&stop), checkpoint_policy);

    preload(&tree, &visible_count, 0, preload_items as u64, &value);
    next_key.store(preload_items as u64, Ordering::Relaxed);

    let mut reader_threads = Vec::with_capacity(reader_count);
    for _ in 0..reader_count {
        reader_threads.push(spawn_reader_thread(
            Arc::clone(&tree),
            Arc::clone(&visible_count),
            Arc::clone(&stop),
        ));
    }

    let next_key_value = warm_to_pressure(
        &tree,
        &visible_count,
        preload_items as u64,
        &value,
        wal_target,
        page_target,
        max_extra_inserts,
    );
    let next_key_value =
        sustain_pressure(&tree, &visible_count, next_key_value, &value, hold_inserts);
    next_key.store(next_key_value, Ordering::Relaxed);

    let final_wal_used = tree.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
    let final_page_count = tree
        .mem_pages
        .as_ref()
        .map(|mem_pages| mem_pages.page_count())
        .unwrap_or(0);
    eprintln!(
        "steady_state_insert/setup profile={pressure_profile:?} readers={reader_count} preload={} warm_wal={} warm_pages={} hold_inserts={} final_wal={} final_pages={}",
        preload_items,
        wal_target,
        page_target,
        hold_inserts,
        final_wal_used,
        final_page_count
    );

    BenchSetup {
        _dir: dir,
        tree,
        stop,
        next_key,
        visible_count,
        pending_visible,
        checkpoint_thread: Some(checkpoint_thread),
        reader_threads,
        value,
    }
}

fn run_measured_inserts(
    setup: &mut BenchSetup,
    measured_inserts: usize,
    writer_count: usize,
) -> Histogram<u64> {
    let writer_count = writer_count.max(1);
    let start_key = setup.next_key.load(Ordering::Relaxed);
    let end_key = start_key + measured_inserts as u64;
    let mut handles = Vec::with_capacity(writer_count);

    for _ in 0..writer_count {
        let tree = Arc::clone(&setup.tree);
        let value = setup.value.clone();
        let next_key = Arc::clone(&setup.next_key);
        let visible_count = Arc::clone(&setup.visible_count);
        let pending_visible = Arc::clone(&setup.pending_visible);

        handles.push(std::thread::spawn(move || {
            let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();

            loop {
                let key_id = next_key.fetch_add(1, Ordering::Relaxed);
                if key_id >= end_key {
                    break;
                }

                let key = hash_key(key_id).to_be_bytes();
                let start = Instant::now();
                let result = tree.insert(&key, &value);
                let elapsed = start.elapsed().as_nanos() as u64;
                assert!(matches!(result, LeafInsertResult::Success));
                hist.record(elapsed.max(1)).unwrap();
                advance_visible_prefix(&visible_count, &pending_visible, key_id + 1);
            }

            hist
        }));
    }

    let mut combined = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for handle in handles {
        combined.add(&handle.join().unwrap()).unwrap();
    }
    combined
}

fn bench_steady_state_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("steady_state_insert");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);

    let measured_inserts = env_usize("BFTREE_STEADY_MEASURED_INSERTS", 200_000);
    let writer_count = env_usize("BFTREE_STEADY_WRITERS", 1).max(1);
    let configured_readers = env_usize("BFTREE_STEADY_READERS", writer_count);
    let pressure_profile = env_pressure_profile();

    for &(name, with_reader) in &[("with_reader", true), ("no_reader", false)] {
        let reader_count = if with_reader { configured_readers } else { 0 };
        let bench_name =
            format!("{name}_{pressure_profile:?}_w{writer_count}_r{reader_count}").to_lowercase();
        group.bench_function(BenchmarkId::new("insert", bench_name), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                let mut combined = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();

                for _ in 0..iters {
                    let mut setup = build_setup(reader_count);
                    let start = Instant::now();
                    let hist = run_measured_inserts(&mut setup, measured_inserts, writer_count);
                    total += start.elapsed();
                    combined.add(&hist).unwrap();
                    black_box(setup.tree.wal_usage());
                }

                eprintln!(
                    "steady_state_insert/{name}: count={} mean={:.1}ns p99={}ns p999={}ns max={}ns",
                    combined.len(),
                    combined.mean(),
                    combined.value_at_quantile(0.99),
                    combined.value_at_quantile(0.999),
                    combined.max()
                );

                total
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_steady_state_insert);
criterion_main!(benches);
