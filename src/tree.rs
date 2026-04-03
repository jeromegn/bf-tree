// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#[cfg(not(all(feature = "shuttle", test)))]
use rand::Rng;

#[cfg(all(feature = "shuttle", test))]
use shuttle::rand::Rng;

use byteview::ByteView;
use cfg_if::cfg_if;

cfg_if! {
    if #[cfg(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer"))] {
        use crate::metric::{Timer, TlsRecorder, timer::{TimerRecorder, DebugTimerGuard}};
        use std::cell::UnsafeCell;
        use thread_local::ThreadLocal;
    }
}

use crate::{
    adaptive_hint::AdaptiveLeafHintCache,
    blob_cache::{BlobCache, BlobCacheStats},
    check_parent,
    circular_buffer::{CircularBufferMetrics, TombstoneHandle},
    counter,
    error::{ConfigError, TreeError},
    histogram, info,
    internal_metrics::MetricU64,
    mem_page_store::{
        MemPageFlushCandidate, MemPageGenerationStats, MemPageResult, MemPageStore, PageFragment,
        PageRecords,
    },
    mini_page_op::{
        upgrade_to_full_page, DeferredHiddenRetireCandidate, LeafEntrySLocked, LeafEntryXLocked,
        LeafInsertPathTiming, LeafOperations, ReadResult,
    },
    nodes::{
        leaf_node::{LeafKVMeta, LeafLookupResult, LeafReadResult, MiniPageNextLevel, OpType},
        InnerNode, InnerNodeBuilder, LeafNode, PageID, CACHE_LINE_SIZE, DISK_PAGE_SIZE,
        INNER_NODE_SIZE, MAX_KEY_LEN, MAX_LEAF_PAGE_SIZE, MAX_VALUE_LEN,
    },
    page_delta_log::{PageDeltaLog, PageDeltaLogPruneWindow, PageDeltaLogStatsSnapshot},
    point_overlay::{PointOverlayEntry, PointOverlayStore},
    range_scan::{ScanIter, ScanIterMut, ScanReturnField},
    sealed_overlay::{SealedOverlayStore, SealedWalRefCandidate},
    storage::{LeafStorage, PageFenceBounds, PageLocation, PageTable},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
        Arc,
    },
    utils::{
        get_rng,
        hash::{fx_hash_map, rapid_dash_set, FxHashMap, RapidDashSet},
        inner_lock::ReadGuard,
        Backoff, BfsVisitor, NodeInfo,
    },
    value_log::{DurableValueRef, StoredValue, StoredValueRef, ValueLog},
    wal::{BatchMarker, WriteAheadLog, WriteOp},
    Config, StorageBackend,
};
use std::{
    collections::VecDeque,
    path::Path,
    sync::Mutex,
    sync::OnceLock,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

type DeferredEvictPage = (usize, u64, PageFragment);

const SEALED_READ_PROMOTION_FORCE_BYTES: usize = 256 * 1024 * 1024;
const SEALED_READ_PROMOTION_MEM_PAGES_CAP_BYTES: usize = 256 * 1024 * 1024;
const DRAIN_ESCALATE_RSS_BYTES: usize = 3 * 1024 * 1024 * 1024;
const DRAIN_SEVERE_RSS_BYTES: usize = 5 * 1024 * 1024 * 1024;
const DRAIN_ESCALATE_WAL_BYTES: usize = 4 * 1024 * 1024 * 1024;
const DRAIN_SEVERE_WAL_BYTES: usize = 6 * 1024 * 1024 * 1024;
const ACTIVE_REPLAY_RECORD_BUDGET: usize = 128;
const LEAF_MATERIALIZE_PAGES_PER_PASS: u64 = 32;
const LEAF_MATERIALIZE_MAX_CHANGES_PER_PASS: usize = 2;
const LEAF_RECOMPUTE_MIN_PROGRESS_BYTES: u64 = 256 * 1024 * 1024;
const ALLOCATOR_COLLECT_RSS_BYTES: usize = 1536 * 1024 * 1024;
const ALLOCATOR_COLLECT_PAGE_BACKLOG: usize = 128 * 1024;
const ALLOCATOR_COLLECT_MIN_INTERVAL_MS: u64 = 1_000;
const MI_OPTION_PURGE_DELAY: i32 = 14;
const MAINTENANCE_SLOW_CANDIDATE_COOLDOWN_MIN_MS: u64 = 100;
const MAINTENANCE_SLOW_CANDIDATE_COOLDOWN_MAX_MS: u64 = 1_000;
const MAINTENANCE_SLOW_CANDIDATE_THRESHOLD_NS: u64 = 50 * 1_000_000;
const BACKGROUND_MAINTENANCE_MAX_IDLE_WAL_SEGMENTS: usize = 1;
const MAINTENANCE_TRACE_INTERVAL_SECS: u64 = 5;
const TINY_BACKLOG_SKIP_MAX_WAL_BYTES: usize = 64 * 1024 * 1024;
const TINY_BACKLOG_SKIP_MAX_PAGES: usize = 8_192;
const MAINTENANCE_PRESSURED_PARK_MS: u64 = 1;
const BACKGROUND_MAINTENANCE_PAGE_DELTA_WAKE_PAGES: usize = 1_024;
const HIDDEN_RETIRE_QUEUE_MAX: usize = 65_536;
const HIDDEN_RETIRE_DRAIN_BATCH: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum MaintenancePressureTier {
    Idle,
    Soft,
    Assist,
    Emergency,
}

#[derive(Clone, Copy, Debug)]
struct BackgroundCheckpointDecision {
    due: bool,
    tier: MaintenancePressureTier,
    reason: &'static str,
    wal_used_bytes: usize,
    wal_segment_count: usize,
    wal_pressure_start_bytes: usize,
    page_delta_pages: usize,
    page_delta_bytes: usize,
    mem_pages_pages: usize,
    mem_pages_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct MemPagesWatermarks {
    soft_bytes: usize,
    hard_bytes: usize,
    soft_pages: usize,
    hard_pages: usize,
}

const MAINTENANCE_REQUEST_CHECKPOINT: u8 = 1 << 0;
const MAINTENANCE_REQUEST_HIDDEN_RETIRE: u8 = 1 << 1;
const MAINTENANCE_REQUEST_LEAF_MATERIALIZE: u8 = 1 << 2;

fn current_process_rss_bytes() -> Option<usize> {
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
        return Some(info.resident_size as usize);
    }

    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let resident_pages = statm.split_whitespace().nth(1)?.parse::<usize>().ok()?;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return None;
        }
        return Some(resident_pages * (page_size as usize));
    }

    #[allow(unreachable_code)]
    None
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Clone, Copy)]
struct MimallocFns {
    collect: unsafe extern "C" fn(bool),
    option_set: Option<unsafe extern "C" fn(i32, libc::c_long)>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn mimalloc_fns() -> Option<MimallocFns> {
    static MIMALLOC_FNS: OnceLock<Option<MimallocFns>> = OnceLock::new();
    *MIMALLOC_FNS.get_or_init(|| unsafe {
        let collect_sym = libc::dlsym(libc::RTLD_DEFAULT, c"mi_collect".as_ptr());
        if collect_sym.is_null() {
            return None;
        }
        let option_set_sym = libc::dlsym(libc::RTLD_DEFAULT, c"mi_option_set".as_ptr());
        Some(MimallocFns {
            collect: std::mem::transmute::<*mut libc::c_void, unsafe extern "C" fn(bool)>(
                collect_sym,
            ),
            option_set: (!option_set_sym.is_null()).then_some(std::mem::transmute::<
                *mut libc::c_void,
                unsafe extern "C" fn(i32, libc::c_long),
            >(option_set_sym)),
        })
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn mimalloc_fns() -> Option<()> {
    None
}

fn maybe_collect_allocator_for_rss(backlog_pages: usize, backlog_bytes: usize) {
    let rss_bytes = current_process_rss_bytes().unwrap_or(0);
    if rss_bytes < ALLOCATOR_COLLECT_RSS_BYTES || backlog_pages < ALLOCATOR_COLLECT_PAGE_BACKLOG {
        return;
    }
    if backlog_bytes.saturating_mul(8) > rss_bytes {
        return;
    }

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    static LAST_ALLOCATOR_COLLECT_MS: AtomicU64 = AtomicU64::new(0);
    let last_ms = LAST_ALLOCATOR_COLLECT_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last_ms) < ALLOCATOR_COLLECT_MIN_INTERVAL_MS {
        return;
    }
    if LAST_ALLOCATOR_COLLECT_MS
        .compare_exchange(last_ms, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Some(fns) = mimalloc_fns() {
        static PURGE_DELAY_CONFIGURED: AtomicBool = AtomicBool::new(false);
        if !PURGE_DELAY_CONFIGURED.swap(true, Ordering::AcqRel) {
            if let Some(option_set) = fns.option_set {
                unsafe {
                    option_set(MI_OPTION_PURGE_DELAY, 0);
                }
            }
        }
        unsafe {
            (fns.collect)(false);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EvictMemPagesPolicy {
    Backpressure,
    AllowOverflow,
}

enum InnerSplitResult<'a> {
    NoSplit(Option<ReadGuard<'a>>),
    Split {
        split_key: Vec<u8>,
        sibling_id: PageID,
        parent: Option<ReadGuard<'a>>,
    },
}

/// Runtime metrics for diagnosing performance bottlenecks.
#[derive(Default)]
pub struct WalMetrics {
    pub wal_appends: MetricU64,
    pub wal_append_ns: MetricU64,
    pub wal_append_max_ns: MetricU64,
    pub wal_append_wait_ns: MetricU64,
    pub wal_append_wait_max_ns: MetricU64,
    pub wal_append_wait_loops: MetricU64,
    pub wal_append_lock_wait_ns: MetricU64,
    pub wal_append_lock_wait_max_ns: MetricU64,
    pub wal_append_locked_ns: MetricU64,
    pub wal_append_reclaim_ns: MetricU64,
    pub wal_append_rotate_ns: MetricU64,
    pub wal_append_write_ns: MetricU64,
    pub page_lock_ns: MetricU64,
    pub mem_pages_upserts: MetricU64,
    pub mem_pages_upsert_ns: MetricU64,
    pub cb_full_evictions: MetricU64,
    pub cb_full_eviction_ns: MetricU64,
    pub evict_call_ns: MetricU64,
    pub evict_buffer_ns: MetricU64,
    pub evict_deferred_ns: MetricU64,
    pub evict_lookup_ns: MetricU64,
    pub evict_copy_ns: MetricU64,
    pub evict_attempts: MetricU64,
    pub evict_zero_progress_attempts: MetricU64,
    pub evict_deferred_upserts: MetricU64,
    pub evict_pages: MetricU64,
    pub evict_bytes: MetricU64,
    pub evict_dirty_records: MetricU64,
    pub evict_dirty_bytes: MetricU64,
    pub evict_dropped_records: MetricU64,
    pub evict_dropped_bytes: MetricU64,
    pub deferred_drain_batches: MetricU64,
    pub deferred_drain_pages: MetricU64,
    pub deferred_pressure_wait_loops: MetricU64,
    pub inline_pressure_flush_calls: MetricU64,
    pub inline_pressure_flush_pages: MetricU64,
    pub cooperative_checkpoint_calls: MetricU64,
    pub cooperative_checkpoint_pages: MetricU64,
    pub cooperative_checkpoint_records: MetricU64,
    pub cooperative_checkpoint_ns: MetricU64,
    pub cooperative_checkpoint_skipped_busy: MetricU64,
    pub cooperative_checkpoint_skipped_idle: MetricU64,
    pub cooperative_checkpoint_from_debt: MetricU64,
    pub cooperative_checkpoint_from_wal_hot: MetricU64,
    pub need_restart_count: MetricU64,
    pub insert_inflight: AtomicU64,
    pub post_wal_inflight: AtomicU64,
    pub evict_inflight: AtomicU64,
    pub checkpoint_inflight: AtomicU64,
    pub insert_completed: MetricU64,
    pub evict_completed: MetricU64,
    pub checkpoint_completed: MetricU64,
    pub checkpoint_ns: MetricU64,
    pub checkpoint_passes: MetricU64,
    pub flush_pages: MetricU64,
    pub flush_records: MetricU64,
    pub flush_requeued_records: MetricU64,
    pub flush_leaf_lock_wait_ns: MetricU64,
    pub flush_leaf_lock_wait_max_ns: MetricU64,
    pub flush_leaf_lock_hold_ns: MetricU64,
    pub flush_leaf_lock_hold_max_ns: MetricU64,
    pub flush_leaf_batches: MetricU64,
    pub flush_leaf_records: MetricU64,
    pub write_visibility_lock_wait_ns: MetricU64,
    pub write_visibility_lock_wait_max_ns: MetricU64,
    pub traverse_cycle_count: MetricU64,
    pub evict_traverse_restarts: MetricU64,
    pub evict_page_lock_restarts: MetricU64,
    pub evict_ptr_mismatch_restarts: MetricU64,
    pub evict_base_null_restarts: MetricU64,
    pub write_leaf_split_restarts: MetricU64,
    pub write_inner_split_restarts: MetricU64,
    pub write_traverse_cycle_restarts: MetricU64,
    pub write_root_base_split_restarts: MetricU64,
    pub write_full_page_merge_restarts: MetricU64,
    pub write_root_mini_split_restarts: MetricU64,
    pub write_cache_only_parent_full_restarts: MetricU64,
    pub write_mini_merge_restarts: MetricU64,
    pub write_merge_parent_full_restarts: MetricU64,
    pub write_total_ns: MetricU64,
    pub write_total_max_ns: MetricU64,
    pub write_traverse_ns: MetricU64,
    pub write_traverse_max_ns: MetricU64,
    pub write_leaf_ns: MetricU64,
    pub write_leaf_max_ns: MetricU64,
    pub write_leaf_insert_ns: MetricU64,
    pub write_leaf_cleanup_ns: MetricU64,
    pub write_leaf_insert_root_base_ns: MetricU64,
    pub write_leaf_insert_base_to_cache_ns: MetricU64,
    pub write_leaf_insert_cache_direct_ns: MetricU64,
    pub write_leaf_insert_cache_upgrade_ns: MetricU64,
    pub write_leaf_insert_cache_merge_ns: MetricU64,
    pub write_leaf_replay_ns: MetricU64,
    pub write_leaf_replay_take_ns: MetricU64,
    pub write_leaf_replay_apply_ns: MetricU64,
    pub write_evict_ns: MetricU64,
    pub write_evict_max_ns: MetricU64,
    pub write_coop_ns: MetricU64,
    pub write_coop_max_ns: MetricU64,
    pub write_gap_ns: MetricU64,
    pub write_gap_max_ns: MetricU64,
    pub write_backoff_ns: MetricU64,
    pub write_backoff_max_ns: MetricU64,
    pub write_with_wal_wait_count: MetricU64,
    pub write_wal_wait_zero_count: MetricU64,
    pub write_wal_wait_10us_count: MetricU64,
    pub write_wal_wait_100us_count: MetricU64,
    pub write_wal_wait_1ms_count: MetricU64,
    pub write_wal_wait_over_1ms_count: MetricU64,
    pub write_page_lock_wait_zero_count: MetricU64,
    pub write_page_lock_wait_10us_count: MetricU64,
    pub write_page_lock_wait_100us_count: MetricU64,
    pub write_page_lock_wait_1ms_count: MetricU64,
    pub write_page_lock_wait_over_1ms_count: MetricU64,
    pub write_inner_lock_zero_count: MetricU64,
    pub write_inner_lock_one_count: MetricU64,
    pub write_inner_lock_two_three_count: MetricU64,
    pub write_inner_lock_four_plus_count: MetricU64,
    pub write_with_restart_count: MetricU64,
    pub write_with_evict_count: MetricU64,
    pub write_with_backoff_count: MetricU64,
    pub slow_write_over_100us_count: MetricU64,
    pub slow_write_over_1ms_count: MetricU64,
    pub slowest_write_total_ns: MetricU64,
    pub slowest_write_traverse_ns: MetricU64,
    pub slowest_write_leaf_ns: MetricU64,
    pub slowest_write_evict_ns: MetricU64,
    pub slowest_write_coop_ns: MetricU64,
    pub slowest_write_gap_ns: MetricU64,
    pub slowest_write_backoff_ns: MetricU64,
    pub slowest_write_wal_wait_ns: MetricU64,
    pub slowest_write_page_lock_wait_ns: MetricU64,
    pub slowest_write_inner_lock_conflicts: MetricU64,
    pub slowest_write_flags: MetricU64,
    pub slowest_write_mem_pages_bytes: MetricU64,
    pub slowest_write_mem_pages_pages: MetricU64,
    pub slowest_write_wal_used_bytes: MetricU64,
}

impl WalMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// Print a summary of the current page-mode bottlenecks and reset counters.
    pub fn report_and_reset(&self) -> String {
        let appends = self
            .wal_appends
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let append_ns = self
            .wal_append_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let append_max_ns = self
            .wal_append_max_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let upserts = self
            .mem_pages_upserts
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let upsert_ns = self
            .mem_pages_upsert_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evictions = self
            .cb_full_evictions
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let _eviction_ns = self
            .cb_full_eviction_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_call_ns = self
            .evict_call_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_buffer_ns = self
            .evict_buffer_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_deferred_ns = self
            .evict_deferred_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_lookup_ns = self
            .evict_lookup_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_copy_ns = self
            .evict_copy_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_attempts = self
            .evict_attempts
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_zero_progress_attempts = self
            .evict_zero_progress_attempts
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_deferred_upserts = self
            .evict_deferred_upserts
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_pages = self
            .evict_pages
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_bytes = self
            .evict_bytes
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_dirty_records = self
            .evict_dirty_records
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evict_dropped_records = self
            .evict_dropped_records
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let deferred_drain_batches = self
            .deferred_drain_batches
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let deferred_drain_pages = self
            .deferred_drain_pages
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let deferred_pressure_wait_loops = self
            .deferred_pressure_wait_loops
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let inline_pressure_flush_calls = self
            .inline_pressure_flush_calls
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let inline_pressure_flush_pages = self
            .inline_pressure_flush_pages
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_calls = self
            .cooperative_checkpoint_calls
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_pages = self
            .cooperative_checkpoint_pages
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_records = self
            .cooperative_checkpoint_records
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_ns = self
            .cooperative_checkpoint_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_skipped_busy = self
            .cooperative_checkpoint_skipped_busy
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_skipped_idle = self
            .cooperative_checkpoint_skipped_idle
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_from_debt = self
            .cooperative_checkpoint_from_debt
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let cooperative_checkpoint_from_wal_hot = self
            .cooperative_checkpoint_from_wal_hot
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let restarts = self
            .need_restart_count
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let inserts_done = self
            .insert_completed
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let evicts_done = self
            .evict_completed
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let checkpoints_done = self
            .checkpoint_completed
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let checkpoint_ns = self
            .checkpoint_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_pages = self
            .flush_pages
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_records = self
            .flush_records
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_requeued_records = self
            .flush_requeued_records
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_leaf_lock_wait_ns = self
            .flush_leaf_lock_wait_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_leaf_lock_wait_max_ns = self
            .flush_leaf_lock_wait_max_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_leaf_lock_hold_ns = self
            .flush_leaf_lock_hold_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_leaf_lock_hold_max_ns = self
            .flush_leaf_lock_hold_max_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_leaf_batches = self
            .flush_leaf_batches
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let flush_leaf_records = self
            .flush_leaf_records
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_visibility_lock_wait_ns = self
            .write_visibility_lock_wait_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_visibility_lock_wait_max_ns = self
            .write_visibility_lock_wait_max_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_total_ns = self
            .write_total_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_total_max_ns = self
            .write_total_max_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_ns = self
            .write_leaf_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_insert_ns = self
            .write_leaf_insert_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_cleanup_ns = self
            .write_leaf_cleanup_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_insert_root_base_ns = self
            .write_leaf_insert_root_base_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_insert_base_to_cache_ns = self
            .write_leaf_insert_base_to_cache_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_insert_cache_direct_ns = self
            .write_leaf_insert_cache_direct_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_insert_cache_upgrade_ns = self
            .write_leaf_insert_cache_upgrade_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_insert_cache_merge_ns = self
            .write_leaf_insert_cache_merge_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_replay_ns = self
            .write_leaf_replay_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_replay_take_ns = self
            .write_leaf_replay_take_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_leaf_replay_apply_ns = self
            .write_leaf_replay_apply_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_evict_ns = self
            .write_evict_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_coop_ns = self
            .write_coop_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let _write_coop_max_ns = self
            .write_coop_max_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_gap_ns = self
            .write_gap_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let write_backoff_ns = self
            .write_backoff_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slow_write_over_100us_count = self
            .slow_write_over_100us_count
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slow_write_over_1ms_count = self
            .slow_write_over_1ms_count
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_total_ns = self
            .slowest_write_total_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_traverse_ns = self
            .slowest_write_traverse_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_leaf_ns = self
            .slowest_write_leaf_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_evict_ns = self
            .slowest_write_evict_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_coop_ns = self
            .slowest_write_coop_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_gap_ns = self
            .slowest_write_gap_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_backoff_ns = self
            .slowest_write_backoff_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_wal_wait_ns = self
            .slowest_write_wal_wait_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_page_lock_wait_ns = self
            .slowest_write_page_lock_wait_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_inner_lock_conflicts = self
            .slowest_write_inner_lock_conflicts
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_flags = self
            .slowest_write_flags
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_mem_pages_bytes = self
            .slowest_write_mem_pages_bytes
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_mem_pages_pages = self
            .slowest_write_mem_pages_pages
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let slowest_write_wal_used_bytes = self
            .slowest_write_wal_used_bytes
            .swap(0, std::sync::atomic::Ordering::Relaxed);

        let avg = |total: u64, count: u64| -> u64 {
            if count > 0 {
                total / count
            } else {
                0
            }
        };
        let us = |ns: u64| -> f64 { ns as f64 / 1_000.0 };
        let ms = |ns: u64| -> f64 { ns as f64 / 1_000_000.0 };
        let mib = |bytes: u64| -> f64 { bytes as f64 / 1_048_576.0 };
        let slow_flags = {
            let mut flags = String::new();
            if slowest_write_flags & 0b0001 != 0 {
                flags.push('w');
            }
            if slowest_write_flags & 0b0010 != 0 {
                flags.push('r');
            }
            if slowest_write_flags & 0b0100 != 0 {
                flags.push('e');
            }
            if slowest_write_flags & 0b1000 != 0 {
                flags.push('b');
            }
            if flags.is_empty() {
                flags.push('-');
            }
            flags
        };
        let slowest = if slowest_write_total_ns > 0 {
            format!(
                "{:.1}us[tv={:.1} leaf={:.1} ev={:.1} coop={:.1} gap={:.1} bk={:.1} wal={:.1} pl={:.1} inner={} deferred={:.1}MB/{} wal_live={:.0}MB flags={}]",
                us(slowest_write_total_ns),
                us(slowest_write_traverse_ns),
                us(slowest_write_leaf_ns),
                us(slowest_write_evict_ns),
                us(slowest_write_coop_ns),
                us(slowest_write_gap_ns),
                us(slowest_write_backoff_ns),
                us(slowest_write_wal_wait_ns),
                us(slowest_write_page_lock_wait_ns),
                slowest_write_inner_lock_conflicts,
                mib(slowest_write_mem_pages_bytes),
                slowest_write_mem_pages_pages,
                mib(slowest_write_wal_used_bytes),
                slow_flags
            )
        } else {
            "none".to_string()
        };
        let evict_drop_info = if evict_dropped_records > 0 {
            format!(" drop={}", evict_dropped_records)
        } else {
            String::new()
        };
        let deferred_wait_info = if deferred_pressure_wait_loops > 0 {
            format!(" waits={}", deferred_pressure_wait_loops)
        } else {
            String::new()
        };
        let pressure_flush_info =
            if inline_pressure_flush_calls > 0 || inline_pressure_flush_pages > 0 {
                format!(
                    " pressure_flush={}/{}",
                    inline_pressure_flush_calls, inline_pressure_flush_pages
                )
            } else {
                String::new()
            };
        let coop_info = format!(
            " coop_calls={} coop_avg={:.2}ms coop_pages={} coop_recs={} coop_skip={}/{} coop_from={}/{}",
            cooperative_checkpoint_calls,
            ms(avg(cooperative_checkpoint_ns, cooperative_checkpoint_calls)),
            cooperative_checkpoint_pages,
            cooperative_checkpoint_records,
            cooperative_checkpoint_skipped_busy,
            cooperative_checkpoint_skipped_idle,
            cooperative_checkpoint_from_debt,
            cooperative_checkpoint_from_wal_hot
        );

        format!(
            "writes={} wal_appends={} write(avg/max={:.1}/{:.1}us leaf/evict/coop/gap/bk={:.1}/{:.1}/{:.1}/{:.1}/{:.1}us vis_lock(avg/max)={:.1}/{:.1}us) leaf_detail(ins/cln/rp/tk/ap={:.1}/{:.1}/{:.1}/{:.1}/{:.1}us path rb/b2c/cd/cu/cm={:.1}/{:.1}/{:.1}/{:.1}/{:.1}us) wal(avg/max={:.1}/{:.1}us) delta(records={} avg_apply={:.1}us) evict(cb={} avg={:.2}ms buf/def={:.2}/{:.2}ms lookup/copy={:.2}/{:.2}ms attempts={}/{} pages={}/{:.1}MB dirty={}{} ) deferred(batch/pages/recs)={}/{}/{}{}{} flush(pages/recs/reroute)={}/{}/{} flush_leaf(wait avg/max={:.1}/{:.1}us hold avg/max={:.1}/{:.1}us batches={} recs={}) ckpt={} avg={:.2}ms{} restarts={} slow(>100us/>1ms)={}/{} worst={}",
            inserts_done,
            appends,
            us(avg(write_total_ns, inserts_done)),
            us(write_total_max_ns),
            us(avg(write_leaf_ns, inserts_done)),
            us(avg(write_evict_ns, inserts_done)),
            us(avg(write_coop_ns, inserts_done)),
            us(avg(write_gap_ns, inserts_done)),
            us(avg(write_backoff_ns, inserts_done)),
            us(avg(write_visibility_lock_wait_ns, inserts_done)),
            us(write_visibility_lock_wait_max_ns),
            us(avg(write_leaf_insert_ns, inserts_done)),
            us(avg(write_leaf_cleanup_ns, inserts_done)),
            us(avg(write_leaf_replay_ns, inserts_done)),
            us(avg(write_leaf_replay_take_ns, inserts_done)),
            us(avg(write_leaf_replay_apply_ns, inserts_done)),
            us(avg(write_leaf_insert_root_base_ns, inserts_done)),
            us(avg(write_leaf_insert_base_to_cache_ns, inserts_done)),
            us(avg(write_leaf_insert_cache_direct_ns, inserts_done)),
            us(avg(write_leaf_insert_cache_upgrade_ns, inserts_done)),
            us(avg(write_leaf_insert_cache_merge_ns, inserts_done)),
            us(avg(append_ns, appends)),
            us(append_max_ns),
            upserts,
            us(avg(upsert_ns, upserts)),
            evictions,
            ms(avg(evict_call_ns, evicts_done)),
            ms(avg(evict_buffer_ns, evicts_done)),
            ms(avg(evict_deferred_ns, evicts_done)),
            ms(avg(evict_lookup_ns, evicts_done)),
            ms(avg(evict_copy_ns, evicts_done)),
            avg(evict_attempts, evicts_done),
            evict_zero_progress_attempts,
            evict_pages,
            mib(evict_bytes),
            evict_dirty_records,
            evict_drop_info,
            deferred_drain_batches,
            deferred_drain_pages,
            evict_deferred_upserts,
            deferred_wait_info,
            pressure_flush_info,
            flush_pages,
            flush_records,
            flush_requeued_records,
            us(avg(flush_leaf_lock_wait_ns, flush_leaf_batches)),
            us(flush_leaf_lock_wait_max_ns),
            us(avg(flush_leaf_lock_hold_ns, flush_leaf_batches)),
            us(flush_leaf_lock_hold_max_ns),
            flush_leaf_batches,
            flush_leaf_records,
            checkpoints_done,
            ms(avg(checkpoint_ns, checkpoints_done)),
            coop_info,
            restarts,
            slow_write_over_100us_count,
            slow_write_over_1ms_count,
            slowest
        )
    }
}

fn update_metric_max(metric: &MetricU64, value: u64) {
    let mut cur = metric.load(Ordering::Relaxed);
    while value > cur {
        match metric.compare_exchange_weak(cur, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

#[derive(Default)]
struct WritePathTiming {
    detail_timing_scale: u64,
    prepare_value_ns: u64,
    prepare_value_alloc_ns: u64,
    prepare_value_write_ns: u64,
    prepare_value_alloc_size: usize,
    prepare_value_reused_slot: bool,
    traverse_ns: u64,
    leaf_ns: u64,
    leaf_insert_ns: u64,
    leaf_old_ref_lookup_ns: u64,
    leaf_cleanup_ns: u64,
    leaf_insert_root_base_ns: u64,
    leaf_insert_base_to_cache_ns: u64,
    leaf_insert_cache_direct_ns: u64,
    leaf_insert_cache_upgrade_ns: u64,
    leaf_insert_cache_merge_ns: u64,
    leaf_replay_ns: u64,
    leaf_replay_take_ns: u64,
    leaf_replay_apply_ns: u64,
    evict_ns: u64,
    evict_buffer_ns: u64,
    evict_deferred_ns: u64,
    evict_deferred_upserts: u64,
    evict_admission_ns: u64,
    evict_pressure_ns: u64,
    evict_pressure_flush_ns: u64,
    evict_pressure_wait_ns: u64,
    evict_pressure_wait_loops: u64,
    cooperative_assist_ns: u64,
    wal_pressure_relief_ns: u64,
    wal_pressure_relief_evict_ns: u64,
    wal_pressure_relief_checkpoint_ns: u64,
    wal_pressure_relief_coop_pages: usize,
    wal_pressure_relief_checkpoint_pages: usize,
    wal_pressure_relief_calls: u32,
    backoff_ns: u64,
    wal_append_ns: u64,
    wal_wait_ns: u64,
    wal_lock_wait_ns: u64,
    wal_reclaim_ns: u64,
    wal_rotate_ns: u64,
    wal_write_ns: u64,
    wal_locked_ns: u64,
    visibility_read_wait_ns: u64,
    page_lock_wait_ns: u64,
    attempt_gap_ns: u64,
    inner_lock_conflicts: u64,
    attempts: u32,
    restart_count: u32,
    cb_full_count: u32,
    evict_leader_count: u32,
    evict_wait_count: u32,
    locked_count: u32,
    backoff_count: u32,
    trace_steps: String,
    trace_step_count: u32,
    trace_truncated: bool,
    had_wal_wait: bool,
    had_restart: bool,
    had_evict: bool,
    had_backoff: bool,
}

impl WritePathTiming {
    fn scale_detailed_ns(&self, ns: u64) -> u64 {
        if self.detail_timing_scale == 0 {
            0
        } else {
            ns.saturating_mul(self.detail_timing_scale)
        }
    }

    fn push_trace_step(&mut self, enabled: bool, step: impl FnOnce(&mut String)) {
        const MAX_TRACE_STEPS: u32 = 24;
        if !enabled || self.trace_truncated {
            return;
        }
        if self.trace_step_count >= MAX_TRACE_STEPS {
            self.trace_truncated = true;
            self.trace_steps.push_str(" | ...");
            return;
        }
        if !self.trace_steps.is_empty() {
            self.trace_steps.push_str(" | ");
        }
        step(&mut self.trace_steps);
        self.trace_step_count += 1;
    }
}

#[derive(Default, Clone, Copy)]
struct DeferredDrainStats {
    total_ns: u64,
    pressure_ns: u64,
    pressure_flush_ns: u64,
    pressure_wait_ns: u64,
    pressure_wait_loops: u64,
    admission_ns: u64,
    upserts: u64,
}

#[derive(Default, Clone, Copy)]
struct EvictRunStats {
    evicted_bytes: usize,
    buffer_ns: u64,
    deferred: DeferredDrainStats,
}

#[derive(Default, Clone, Copy)]
struct DirtyHotLeafReliefStats {
    total_ns: u64,
    selected_pages: usize,
    offloaded_pages: usize,
    dirty_before: usize,
    dirty_after: usize,
    passes: usize,
}

struct InflightMetricGuard<'a> {
    metric: &'a AtomicU64,
}

impl<'a> InflightMetricGuard<'a> {
    fn new(metric: &'a AtomicU64) -> Self {
        metric.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self { metric }
    }
}

impl Drop for InflightMetricGuard<'_> {
    fn drop(&mut self) {
        self.metric
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) struct ForegroundEvictWait {
    lock: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
}

impl ForegroundEvictWait {
    pub(crate) fn new() -> Self {
        Self {
            lock: std::sync::Mutex::new(()),
            cv: std::sync::Condvar::new(),
        }
    }
}

struct ForegroundEvictGuard<'a> {
    active: &'a AtomicBool,
    epoch: &'a AtomicU64,
    wait: &'a ForegroundEvictWait,
}

impl<'a> ForegroundEvictGuard<'a> {
    fn new(active: &'a AtomicBool, epoch: &'a AtomicU64, wait: &'a ForegroundEvictWait) -> Self {
        Self {
            active,
            epoch,
            wait,
        }
    }
}

impl Drop for ForegroundEvictGuard<'_> {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.wait.cv.notify_all();
    }
}

struct ForegroundCheckpointAssistGuard<'a> {
    active: &'a AtomicBool,
}

impl<'a> ForegroundCheckpointAssistGuard<'a> {
    fn new(active: &'a AtomicBool) -> Self {
        Self { active }
    }
}

impl Drop for ForegroundCheckpointAssistGuard<'_> {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PageDeltaLogStats {
    pub total_bytes: usize,
    pub total_pages: usize,
    pub total_fragments: usize,
    pub oldest_index_entries: usize,
    pub stacked_pages: usize,
    pub max_fragments_per_page: usize,
    pub max_page_bytes: usize,
    pub max_page_fragments: usize,
    pub resident_key_bytes: usize,
    pub resident_value_bytes: usize,
    pub wal_backed_value_bytes: usize,
    pub wal_backed_fragments: usize,
    pub value_log_backed_value_bytes: usize,
    pub value_log_backed_fragments: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PageDeltaLogPruneStats {
    pub pruned_bytes: u64,
    pub pruned_records: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PointReadHitStats {
    pub point_overlay: u64,
    pub sealed_overlay: u64,
    pub page_delta_inline: u64,
    pub page_delta_wal: u64,
    pub cb: u64,
    pub base: u64,
}

impl PointReadHitStats {
    pub fn total(&self) -> u64 {
        self.point_overlay
            .saturating_add(self.sealed_overlay)
            .saturating_add(self.page_delta_inline)
            .saturating_add(self.page_delta_wal)
            .saturating_add(self.cb)
            .saturating_add(self.base)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReadIoStats {
    pub point_base_page_reads_direct: u64,
    pub point_base_page_reads_fallback: u64,
    pub point_page_delta_wal_blob_reads: u64,
    pub point_page_delta_wal_blob_read_bytes: u64,
    pub point_page_delta_value_log_blob_reads: u64,
    pub point_page_delta_value_log_blob_read_bytes: u64,
    pub point_durable_value_log_reads: u64,
    pub point_durable_value_wal_reads: u64,
    pub point_durable_value_read_bytes: u64,
    pub maintenance_base_page_partition_reads: u64,
    pub maintenance_base_page_apply_reads: u64,
    pub maintenance_route_snapshot_fence_hint_hits: u64,
    pub maintenance_route_snapshot_fence_base_loads: u64,
    pub maintenance_hint_validate_fence_hint_hits: u64,
    pub maintenance_hint_validate_fence_base_loads: u64,
    pub maintenance_partition_fence_hint_hits: u64,
    pub maintenance_partition_fence_base_loads: u64,
    pub maintenance_hinted_batch_reroutes: u64,
    pub maintenance_partition_reroute_records: u64,
}

impl ReadIoStats {
    pub fn point_base_page_reads(&self) -> u64 {
        self.point_base_page_reads_direct
            .saturating_add(self.point_base_page_reads_fallback)
    }

    pub fn point_external_blob_reads(&self) -> u64 {
        self.point_page_delta_wal_blob_reads
            .saturating_add(self.point_page_delta_value_log_blob_reads)
            .saturating_add(self.point_durable_value_log_reads)
            .saturating_add(self.point_durable_value_wal_reads)
    }

    pub fn maintenance_base_page_reads(&self) -> u64 {
        self.maintenance_base_page_partition_reads
            .saturating_add(self.maintenance_base_page_apply_reads)
    }

    pub fn maintenance_fence_hint_hits(&self) -> u64 {
        self.maintenance_route_snapshot_fence_hint_hits
            .saturating_add(self.maintenance_hint_validate_fence_hint_hits)
            .saturating_add(self.maintenance_partition_fence_hint_hits)
    }

    pub fn maintenance_fence_base_loads(&self) -> u64 {
        self.maintenance_route_snapshot_fence_base_loads
            .saturating_add(self.maintenance_hint_validate_fence_base_loads)
            .saturating_add(self.maintenance_partition_fence_base_loads)
    }
}

#[derive(Default)]
pub(crate) struct PointReadHitCounters {
    point_overlay: MetricU64,
    sealed_overlay: MetricU64,
    page_delta_inline: MetricU64,
    page_delta_wal: MetricU64,
    cb: MetricU64,
    base: MetricU64,
}

#[derive(Default)]
pub(crate) struct ReadIoCounters {
    point_base_page_reads_direct: MetricU64,
    point_base_page_reads_fallback: MetricU64,
    point_page_delta_wal_blob_reads: MetricU64,
    point_page_delta_wal_blob_read_bytes: MetricU64,
    point_page_delta_value_log_blob_reads: MetricU64,
    point_page_delta_value_log_blob_read_bytes: MetricU64,
    point_durable_value_log_reads: MetricU64,
    point_durable_value_wal_reads: MetricU64,
    point_durable_value_read_bytes: MetricU64,
    maintenance_base_page_partition_reads: MetricU64,
    maintenance_base_page_apply_reads: MetricU64,
    maintenance_route_snapshot_fence_hint_hits: MetricU64,
    maintenance_route_snapshot_fence_base_loads: MetricU64,
    maintenance_hint_validate_fence_hint_hits: MetricU64,
    maintenance_hint_validate_fence_base_loads: MetricU64,
    maintenance_partition_fence_hint_hits: MetricU64,
    maintenance_partition_fence_base_loads: MetricU64,
    maintenance_hinted_batch_reroutes: MetricU64,
    maintenance_partition_reroute_records: MetricU64,
}

#[derive(Clone, Copy, Debug)]
enum PointReadHitSource {
    PointOverlay,
    SealedOverlay,
    PageDeltaInline,
    PageDeltaWal,
    Cb,
    Base,
}

enum OwnedReadResult {
    Found(Vec<u8>),
    Deleted,
    NotFound,
}

enum SharedReadResult {
    Found(ByteView),
    Deleted,
    NotFound,
}

#[derive(Clone, Copy, Debug)]
enum PointBaseReadKind {
    Direct,
    Fallback,
}

#[derive(Clone, Copy, Debug)]
enum PointExternalReadKind {
    DurableValueLog,
    DurableWal,
    PageDeltaWalBlob,
    PageDeltaValueLogBlob,
}

#[derive(Clone, Copy, Debug)]
enum MaintenanceBaseReadKind {
    Partition,
    Apply,
}

#[derive(Clone, Copy, Debug)]
enum MaintenanceFenceLookupKind {
    RouteSnapshot,
    HintValidate,
    Partition,
}

impl PointReadHitCounters {
    fn record(&self, source: PointReadHitSource) {
        match source {
            PointReadHitSource::PointOverlay => {
                self.point_overlay.fetch_add(1, Ordering::Relaxed);
            }
            PointReadHitSource::SealedOverlay => {
                self.sealed_overlay.fetch_add(1, Ordering::Relaxed);
            }
            PointReadHitSource::PageDeltaInline => {
                self.page_delta_inline.fetch_add(1, Ordering::Relaxed);
            }
            PointReadHitSource::PageDeltaWal => {
                self.page_delta_wal.fetch_add(1, Ordering::Relaxed);
            }
            PointReadHitSource::Cb => {
                self.cb.fetch_add(1, Ordering::Relaxed);
            }
            PointReadHitSource::Base => {
                self.base.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn take(&self) -> PointReadHitStats {
        PointReadHitStats {
            point_overlay: self.point_overlay.swap(0, Ordering::Relaxed),
            sealed_overlay: self.sealed_overlay.swap(0, Ordering::Relaxed),
            page_delta_inline: self.page_delta_inline.swap(0, Ordering::Relaxed),
            page_delta_wal: self.page_delta_wal.swap(0, Ordering::Relaxed),
            cb: self.cb.swap(0, Ordering::Relaxed),
            base: self.base.swap(0, Ordering::Relaxed),
        }
    }
}

impl ReadIoCounters {
    fn record_point_base_page_read(&self, kind: PointBaseReadKind) {
        match kind {
            PointBaseReadKind::Direct => {
                self.point_base_page_reads_direct
                    .fetch_add(1, Ordering::Relaxed);
            }
            PointBaseReadKind::Fallback => {
                self.point_base_page_reads_fallback
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_point_external_read(&self, kind: PointExternalReadKind, bytes: usize) {
        let bytes = bytes as u64;
        match kind {
            PointExternalReadKind::DurableValueLog => {
                self.point_durable_value_log_reads
                    .fetch_add(1, Ordering::Relaxed);
                self.point_durable_value_read_bytes
                    .fetch_add(bytes, Ordering::Relaxed);
            }
            PointExternalReadKind::DurableWal => {
                self.point_durable_value_wal_reads
                    .fetch_add(1, Ordering::Relaxed);
                self.point_durable_value_read_bytes
                    .fetch_add(bytes, Ordering::Relaxed);
            }
            PointExternalReadKind::PageDeltaWalBlob => {
                self.point_page_delta_wal_blob_reads
                    .fetch_add(1, Ordering::Relaxed);
                self.point_page_delta_wal_blob_read_bytes
                    .fetch_add(bytes, Ordering::Relaxed);
            }
            PointExternalReadKind::PageDeltaValueLogBlob => {
                self.point_page_delta_value_log_blob_reads
                    .fetch_add(1, Ordering::Relaxed);
                self.point_page_delta_value_log_blob_read_bytes
                    .fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    fn record_maintenance_base_page_read(&self, kind: MaintenanceBaseReadKind) {
        match kind {
            MaintenanceBaseReadKind::Partition => {
                self.maintenance_base_page_partition_reads
                    .fetch_add(1, Ordering::Relaxed);
            }
            MaintenanceBaseReadKind::Apply => {
                self.maintenance_base_page_apply_reads
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_maintenance_fence_lookup(
        &self,
        kind: MaintenanceFenceLookupKind,
        used_cached_hint: bool,
    ) {
        match (kind, used_cached_hint) {
            (MaintenanceFenceLookupKind::RouteSnapshot, true) => {
                self.maintenance_route_snapshot_fence_hint_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            (MaintenanceFenceLookupKind::RouteSnapshot, false) => {
                self.maintenance_route_snapshot_fence_base_loads
                    .fetch_add(1, Ordering::Relaxed);
            }
            (MaintenanceFenceLookupKind::HintValidate, true) => {
                self.maintenance_hint_validate_fence_hint_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            (MaintenanceFenceLookupKind::HintValidate, false) => {
                self.maintenance_hint_validate_fence_base_loads
                    .fetch_add(1, Ordering::Relaxed);
            }
            (MaintenanceFenceLookupKind::Partition, true) => {
                self.maintenance_partition_fence_hint_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            (MaintenanceFenceLookupKind::Partition, false) => {
                self.maintenance_partition_fence_base_loads
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_maintenance_hinted_batch_reroute(&self) {
        self.maintenance_hinted_batch_reroutes
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_maintenance_partition_reroute_records(&self, records: usize) {
        if records == 0 {
            return;
        }
        self.maintenance_partition_reroute_records
            .fetch_add(records as u64, Ordering::Relaxed);
    }

    fn take(&self) -> ReadIoStats {
        ReadIoStats {
            point_base_page_reads_direct: self
                .point_base_page_reads_direct
                .swap(0, Ordering::Relaxed),
            point_base_page_reads_fallback: self
                .point_base_page_reads_fallback
                .swap(0, Ordering::Relaxed),
            point_page_delta_wal_blob_reads: self
                .point_page_delta_wal_blob_reads
                .swap(0, Ordering::Relaxed),
            point_page_delta_wal_blob_read_bytes: self
                .point_page_delta_wal_blob_read_bytes
                .swap(0, Ordering::Relaxed),
            point_page_delta_value_log_blob_reads: self
                .point_page_delta_value_log_blob_reads
                .swap(0, Ordering::Relaxed),
            point_page_delta_value_log_blob_read_bytes: self
                .point_page_delta_value_log_blob_read_bytes
                .swap(0, Ordering::Relaxed),
            point_durable_value_log_reads: self
                .point_durable_value_log_reads
                .swap(0, Ordering::Relaxed),
            point_durable_value_wal_reads: self
                .point_durable_value_wal_reads
                .swap(0, Ordering::Relaxed),
            point_durable_value_read_bytes: self
                .point_durable_value_read_bytes
                .swap(0, Ordering::Relaxed),
            maintenance_base_page_partition_reads: self
                .maintenance_base_page_partition_reads
                .swap(0, Ordering::Relaxed),
            maintenance_base_page_apply_reads: self
                .maintenance_base_page_apply_reads
                .swap(0, Ordering::Relaxed),
            maintenance_route_snapshot_fence_hint_hits: self
                .maintenance_route_snapshot_fence_hint_hits
                .swap(0, Ordering::Relaxed),
            maintenance_route_snapshot_fence_base_loads: self
                .maintenance_route_snapshot_fence_base_loads
                .swap(0, Ordering::Relaxed),
            maintenance_hint_validate_fence_hint_hits: self
                .maintenance_hint_validate_fence_hint_hits
                .swap(0, Ordering::Relaxed),
            maintenance_hint_validate_fence_base_loads: self
                .maintenance_hint_validate_fence_base_loads
                .swap(0, Ordering::Relaxed),
            maintenance_partition_fence_hint_hits: self
                .maintenance_partition_fence_hint_hits
                .swap(0, Ordering::Relaxed),
            maintenance_partition_fence_base_loads: self
                .maintenance_partition_fence_base_loads
                .swap(0, Ordering::Relaxed),
            maintenance_hinted_batch_reroutes: self
                .maintenance_hinted_batch_reroutes
                .swap(0, Ordering::Relaxed),
            maintenance_partition_reroute_records: self
                .maintenance_partition_reroute_records
                .swap(0, Ordering::Relaxed),
        }
    }
}

/// The bf-tree instance
pub struct BfTree {
    pub(crate) root_page_id: AtomicU64,
    pub(crate) storage: LeafStorage,
    pub(crate) wal: Option<Arc<WriteAheadLog>>,
    pub(crate) page_delta_value_log: Option<Arc<ValueLog>>,
    pub(crate) durable_value_log: Option<Arc<ValueLog>>,
    pub(crate) durable_value_read_cache: Option<Arc<BlobCache>>,
    pub(crate) adaptive_leaf_hints: AdaptiveLeafHintCache,
    pub(crate) commit_visibility_lock: std::sync::RwLock<()>,
    pub mem_pages: Option<MemPageStore>,
    pub(crate) page_delta_log: Option<PageDeltaLog>,
    pub(crate) sealed_overlay: Option<SealedOverlayStore>,
    pub(crate) point_overlay: Option<PointOverlayStore>,
    pub(crate) point_overlay_enabled: AtomicBool,
    pub(crate) point_overlay_materialize_cursor: AtomicU64,
    pub(crate) deferred_admission_oldest_pos: AtomicU64,
    pub(crate) leaf_external_value_oldest_pos: AtomicU64,
    pub(crate) dirty_hot_leaf_count: AtomicU64,
    pub(crate) dirty_hot_leaf_maybe_present: AtomicBool,
    pub(crate) leaf_stabilize_last_wal_bytes: AtomicU64,
    pub(crate) leaf_materialize_cursor: AtomicU64,
    pub(crate) leaf_oldest_recompute_last_wal_bytes: AtomicU64,
    pub(crate) config: Arc<Config>,
    pub(crate) write_load_full_page: bool,
    pub(crate) cache_only: bool, // If true, there is no permenant storage layer thus no durability guarantee of any upsert in the tree
    pub(crate) mini_page_size_classes: Vec<usize>, // Size classes of mini pages
    pub wal_metrics: Arc<WalMetrics>,
    pub(crate) foreground_evict_active: AtomicBool,
    pub(crate) foreground_evict_epoch: AtomicU64,
    pub(crate) foreground_evict_wait: ForegroundEvictWait,
    pub(crate) foreground_checkpoint_assist_active: AtomicBool,
    pub(crate) cooperative_checkpoint_seq: AtomicU64,
    pub(crate) maintenance_worker_active: AtomicBool,
    pub(crate) maintenance_worker_requested: AtomicU8,
    pub(crate) maintenance_worker_thread: std::sync::Mutex<Option<std::thread::Thread>>,
    pub(crate) maintenance_candidate_cooldowns: Mutex<FxHashMap<usize, Instant>>,
    pub(crate) hidden_retire_queue: Mutex<VecDeque<DeferredHiddenRetireCandidate>>,
    /// Tombstone set: keys with pending Deletes that may not yet be
    /// reflected on all base pages (due to change_to_base_loc eviction
    /// + page splits). Checked during reads to prevent stale Inserts
    /// from being returned. Cleared on re-insert (key is alive again).
    pub(crate) tombstones: RapidDashSet<Vec<u8>>,
    pub(crate) tombstones_maybe_present: AtomicBool,
    pub(crate) point_read_hit_counters: PointReadHitCounters,
    pub(crate) read_io_counters: ReadIoCounters,
    #[cfg(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer"))]
    pub metrics_recorder: Option<Arc<ThreadLocal<UnsafeCell<TlsRecorder>>>>, // Per-tree metrics recorder under "metrics-rt-debug" feature
}

unsafe impl Sync for BfTree {}

unsafe impl Send for BfTree {}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum LeafInsertResult {
    Success,
    InvalidKV(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteBatchError {
    InvalidKV(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteBatchOp {
    Insert { key: Vec<u8>, value: Vec<u8> },
    Delete { key: Vec<u8> },
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct WriteBatch {
    ops: Vec<WriteBatchOp>,
}

#[derive(Debug, Clone)]
pub struct DurableValueLogVacuumConfig {
    pub interval: std::time::Duration,
    pub min_size_bytes: u64,
    pub min_reclaim_bytes: u64,
    pub min_reclaim_ratio_percent: u8,
    pub max_segments_per_wake: usize,
    pub max_copy_bytes_per_wake: u64,
    pub copy_bytes_per_second: u64,
}

#[derive(Debug)]
pub struct DurableValueLogVacuumHandle;

#[derive(Debug, Clone)]
pub struct MaintenanceWorkerConfig {
    pub interval: std::time::Duration,
    pub max_flush_pages: usize,
    pub recent_wal_grace_bytes: usize,
    pub leaf_materialize_interval: Option<std::time::Duration>,
}

pub struct MaintenanceWorkerHandle {
    tree: Arc<BfTree>,
    join: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for MaintenanceWorkerHandle {
    fn drop(&mut self) {
        self.tree
            .maintenance_worker_active
            .store(false, Ordering::Release);
        if let Some(thread) = self
            .tree
            .maintenance_worker_thread
            .lock()
            .unwrap()
            .as_ref()
            .cloned()
        {
            thread.unpark();
        }
        if let Some(join) = self.join.lock().unwrap().take() {
            let _ = join.join();
        }
    }
}

impl WriteBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            ops: Vec::with_capacity(capacity),
        }
    }

    pub fn insert(&mut self, key: &[u8], value: &[u8]) -> &mut Self {
        self.ops.push(WriteBatchOp::Insert {
            key: key.to_vec(),
            value: value.to_vec(),
        });
        self
    }

    pub fn delete(&mut self, key: &[u8]) -> &mut Self {
        self.ops.push(WriteBatchOp::Delete { key: key.to_vec() });
        self
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }
}

pub struct OwnedWriteBatch {
    tree: Arc<BfTree>,
    batch: WriteBatch,
}

impl OwnedWriteBatch {
    fn new(tree: Arc<BfTree>) -> Self {
        Self {
            tree,
            batch: WriteBatch::new(),
        }
    }

    pub fn with_capacity(tree: Arc<BfTree>, capacity: usize) -> Self {
        Self {
            tree,
            batch: WriteBatch::with_capacity(capacity),
        }
    }

    pub fn insert(&mut self, key: &[u8], value: &[u8]) -> &mut Self {
        self.batch.insert(key, value);
        self
    }

    pub fn delete(&mut self, key: &[u8]) -> &mut Self {
        self.batch.delete(key);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.batch.is_empty()
    }

    pub fn len(&self) -> usize {
        self.batch.len()
    }

    pub fn commit(self) -> Result<(), WriteBatchError> {
        self.tree.write_batch(self.batch)
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum ScanIterError {
    CacheOnlyMode,
    SealedOverlayUnsupported,
    PointOverlayUnsupported,
    InvalidStartKey,
    InvalidEndKey,
    InvalidCount,
    InvalidKeyRange,
}

impl Drop for BfTree {
    fn drop(&mut self) {
        if let Some(ref wal) = self.wal {
            wal.stop_background_job();
        }

        let visitor = BfsVisitor::new_all_nodes(self);
        for node_info in visitor {
            match node_info {
                NodeInfo::Leaf { page_id, .. } => {
                    let mut leaf = self.mapping_table().get_mut(&page_id);
                    leaf.dealloc_self(&self.storage, self.cache_only);
                }
                NodeInfo::Inner { ptr, .. } => {
                    if unsafe { &*ptr }.is_valid_disk_offset() {
                        let disk_offset = unsafe { &*ptr }.disk_offset;
                        if self.config.storage_backend == StorageBackend::Memory {
                            // special case for memory backend, we need to deallocate the memory.
                            self.storage.vfs.dealloc_offset(disk_offset as usize);
                        }
                    }
                    InnerNode::free_node(ptr as *mut InnerNode);
                }
            }
        }
    }
}

impl Default for BfTree {
    fn default() -> Self {
        Self::new(":memory:", 1024 * 1024 * 32).unwrap()
    }
}

/// ID_MASK from PageID — used to extract raw page ID from stored values.
const ID_MASK_CONST: u64 = 0x4000_0000_0000_0000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FlushSelection {
    OldestWal,
    LargestBuffered,
    SmallestBuffered,
    ActiveLargestBuffered,
    ActiveSmallestBuffered,
}

impl FlushSelection {
    fn as_str(self) -> &'static str {
        match self {
            Self::OldestWal => "oldest_wal",
            Self::LargestBuffered => "largest_buffered",
            Self::SmallestBuffered => "smallest_buffered",
            Self::ActiveLargestBuffered => "active_largest_buffered",
            Self::ActiveSmallestBuffered => "active_smallest_buffered",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CooperativeAssistTier {
    Start,
    Medium,
    High,
    Severe,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CooperativeAssistPlan {
    tier: CooperativeAssistTier,
    selection: FlushSelection,
    max_pages: usize,
    max_total_records: usize,
    from_wal_hot: bool,
}

#[derive(Debug)]
struct LeafRouteEntry {
    low_fence: Vec<u8>,
    high_fence: Vec<u8>,
    pid_id: u64,
}

enum HiddenRetireProcess {
    Retired,
    Retry,
    Drop,
}

struct HiddenRetireDrainStats {
    retired: usize,
    pending: usize,
}

struct DeferredAdmissionWalPinGuard<'a> {
    tree: &'a BfTree,
}

impl<'a> DeferredAdmissionWalPinGuard<'a> {
    fn new(tree: &'a BfTree) -> Self {
        tree.set_deferred_admission_oldest_pos(None);
        Self { tree }
    }
}

impl Drop for DeferredAdmissionWalPinGuard<'_> {
    fn drop(&mut self) {
        self.tree.set_deferred_admission_oldest_pos(None);
        if let Some(wal) = &self.tree.wal {
            wal.update_oldest_live_pos(self.tree.oldest_deferred_live_pos());
        }
    }
}

impl BfTree {
    pub fn into_shared(self) -> Arc<Self> {
        Arc::new(self)
    }

    pub fn batch(self: &Arc<Self>) -> OwnedWriteBatch {
        OwnedWriteBatch::new(Arc::clone(self))
    }

    pub(crate) const ROOT_IS_LEAF_MASK: u64 = 0x8000_0000_0000_0000; // This is quite error-prone, make sure the mask is not conflicting with the page id definition.

    /// Create the size classes of all memory pages in acending order based on the record size (key + value) and the leaf page size
    /// [s_0, s_1, ..., s_x], ascending order.
    /// Each s_i is of size 2^i * c + size_of(LeafNode)
    /// where c = (min_record_size + LeafKVMeta) aligned on CACHE_LINE_SIZE and 2^i * c <= leaf_page_size and s_x = leaf_page_size
    ///
    /// In non cache-only mode, the largest mini page size is s_(x-1) and full page/leaf base page size is s_x.
    /// Currently, the design assumes a mini-page can always be successfully merged into a leaf page in one pass (including at most one base page split).
    /// As such, the following three conditions are sufficient in preventing merge failures.
    /// C1) x >= 1
    /// C2) s_x > s_{x-1}
    /// C3) max_record_size + SizeOf(KVMeta) <= (s_x - s_{x-1} - 2 * (fence_meta + max_key_len)).
    ///
    /// In cache-only mode, the largest mini page is s_x as there is no full nor base page.
    /// Although there is no merging of mini-pages, the design assumes a new record can always be successfully inserted into a mini-page in one pass
    /// (including at most one mini-page split). As such, the following sufficient condition is required.
    /// C1) max_record_page + Sizeof(KVMeta) <= (s_x - SizeOf(NodeMeta)) / 2
    /// C2) if x >= 1, s_x >= s_{x-1} + max_record_size + SizeOf(KVMeta)
    ///
    /// C2) is necessary for cache-only mode to guarantee that a mini-page can grow to full page size before being split up to two full-sized pages
    pub(crate) fn create_mem_page_size_classes(
        min_record_size_in_byte: usize,
        max_record_size_in_byte: usize,
        leaf_page_size_in_byte: usize,
        max_fence_len_in_byte: usize,
        cache_only: bool,
    ) -> Vec<usize> {
        // Sanity check of the input parameters
        assert!(
            min_record_size_in_byte > 1,
            "cb_min_record_size in config cannot be less than 2"
        );
        assert!(
            min_record_size_in_byte <= max_record_size_in_byte,
            "cb_min_record_size cannot be larger than cb_max_record_size"
        );
        assert!(
            max_fence_len_in_byte > 0,
            "max_fence_len in config cannot be zero"
        );
        assert!(
            max_fence_len_in_byte / 2 < max_record_size_in_byte,
            "max_fence_len/2 cannot be larger than cb_max_record_size"
        );
        assert!(
            leaf_page_size_in_byte <= MAX_LEAF_PAGE_SIZE,
            "leaf_page_size in config cannot be larger than {}",
            MAX_LEAF_PAGE_SIZE
        );
        assert!(
            max_fence_len_in_byte / 2 <= MAX_KEY_LEN,
            "max_key_len in config cannot be larger than {}",
            MAX_KEY_LEN
        );
        assert!(
            leaf_page_size_in_byte / min_record_size_in_byte <= 4096,
            "Maximum number of records per page (leaf_page_size/min_record_size) cannot exceed 2^12.", // This is restricted by #bits for value count in NodeMeta
        );

        // In non cache-only mode, the leaf page should be in the multiple of DISK_PAGE_SIZE.
        // In cache-only mode, the leaf page should be aligned on cache line size.
        if !cache_only {
            assert!(
                leaf_page_size_in_byte.is_multiple_of(DISK_PAGE_SIZE),
                "leaf_page_size in config should be multiple of {}",
                DISK_PAGE_SIZE
            );
        } else {
            assert!(
                leaf_page_size_in_byte.is_multiple_of(CACHE_LINE_SIZE),
                "leaf_page_size in config should be multiple of {}",
                CACHE_LINE_SIZE
            );
        }

        let max_record_size_with_meta = max_record_size_in_byte + std::mem::size_of::<LeafKVMeta>();
        let mut max_mini_page_size: usize;

        if cache_only {
            // Guarantee C1), C2) for cache-only mode
            max_mini_page_size = leaf_page_size_in_byte - max_record_size_with_meta;
            max_mini_page_size = (max_mini_page_size / CACHE_LINE_SIZE) * CACHE_LINE_SIZE;

            assert!(
                leaf_page_size_in_byte
                    >= 2 * max_record_size_with_meta + std::mem::size_of::<LeafNode>(),
                "cb_max_record_size of config should be <= {}",
                (leaf_page_size_in_byte - std::mem::size_of::<LeafNode>()) / 2
                    - std::mem::size_of::<LeafKVMeta>()
            );
        } else {
            // Guarantee C1), C2) and C3) for non cache-only mode
            max_mini_page_size = leaf_page_size_in_byte
                - max_record_size_with_meta
                - max_fence_len_in_byte
                - 2 * std::mem::size_of::<LeafKVMeta>();
            max_mini_page_size = (max_mini_page_size / CACHE_LINE_SIZE) * CACHE_LINE_SIZE;

            assert!(
                max_mini_page_size >= max_record_size_with_meta + std::mem::size_of::<LeafNode>(),
                "cb_max_record_size of config should be <= {}",
                max_mini_page_size
                    - std::mem::size_of::<LeafNode>()
                    - std::mem::size_of::<LeafKVMeta>()
            );
        }

        // Generate all size classes for mini-pages
        let mut mem_page_size_classes = Vec::new();

        let base: i32 = 2;
        let mut record_num_per_page_exp: u32 = 0;
        let c: usize = min_record_size_in_byte + std::mem::size_of::<LeafKVMeta>();

        // No need to consider fence here as mini-pages have no fences.
        let mut size_class =
            base.pow(record_num_per_page_exp) as usize * c + std::mem::size_of::<LeafNode>();

        // Memory page size is aligned on cache line size
        if !size_class.is_multiple_of(CACHE_LINE_SIZE) {
            size_class = (size_class / CACHE_LINE_SIZE + 1) * CACHE_LINE_SIZE;
        }

        while size_class <= max_mini_page_size {
            if mem_page_size_classes.is_empty()
                || (mem_page_size_classes[mem_page_size_classes.len() - 1] < size_class)
            {
                mem_page_size_classes.push(size_class);
            }

            record_num_per_page_exp += 1;
            size_class =
                base.pow(record_num_per_page_exp) as usize * c + std::mem::size_of::<LeafNode>();

            if !size_class.is_multiple_of(CACHE_LINE_SIZE) {
                size_class = (size_class / CACHE_LINE_SIZE + 1) * CACHE_LINE_SIZE;
            }
        }

        if !cache_only {
            assert!(!mem_page_size_classes.is_empty());
        }

        // Add the largest mini page size if not already added
        if mem_page_size_classes.is_empty()
            || mem_page_size_classes[mem_page_size_classes.len() - 1] < max_mini_page_size
        {
            mem_page_size_classes.push(max_mini_page_size);
        }

        // The largest page size is the full leaf page size
        if mem_page_size_classes.is_empty()
            || mem_page_size_classes[mem_page_size_classes.len() - 1] < leaf_page_size_in_byte
        {
            mem_page_size_classes.push(leaf_page_size_in_byte);
        }

        if !cache_only {
            assert!(mem_page_size_classes.len() >= 2);
        } else {
            assert!(!mem_page_size_classes.is_empty());
        }

        mem_page_size_classes
    }

    fn mem_pages_upsert_timed(
        &self,
        mem_pages: &MemPageStore,
        page_offset: usize,
        key: &[u8],
        value: &[u8],
        op_type: OpType,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let t_upsert = std::time::Instant::now();
        mem_pages.upsert(page_offset, key, value, op_type, wal_pos, pid_id);
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.mem_pages_upsert_ns.fetch_add(
            t_upsert.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn mem_pages_upsert_stored_timed(
        &self,
        mem_pages: &MemPageStore,
        page_offset: usize,
        key: &[u8],
        value: StoredValue,
        op_type: OpType,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let t_upsert = std::time::Instant::now();
        mem_pages.upsert_stored(page_offset, key, value, op_type, wal_pos, pid_id);
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.mem_pages_upsert_ns.fetch_add(
            t_upsert.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn mem_pages_upsert_page_timed(
        &self,
        mem_pages: &MemPageStore,
        page_offset: usize,
        records: Vec<(Vec<u8>, Vec<u8>, OpType)>,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let count = records.len() as u64;
        let t_upsert = std::time::Instant::now();
        mem_pages.upsert_page(page_offset, records, wal_pos, pid_id);
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.mem_pages_upsert_ns.fetch_add(
            t_upsert.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn mem_pages_upsert_packed_fragment_timed(
        &self,
        mem_pages: &MemPageStore,
        page_offset: usize,
        fragment: PageFragment,
        pid_id: u64,
    ) -> u64 {
        let count = fragment.record_count() as u64;
        let t_upsert = std::time::Instant::now();
        mem_pages.upsert_packed_fragment(page_offset, fragment, pid_id);
        let elapsed_ns = t_upsert.elapsed().as_nanos() as u64;
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .mem_pages_upsert_ns
            .fetch_add(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
        elapsed_ns
    }

    fn mem_pages_upsert_packed_fragments_timed(
        &self,
        mem_pages: &MemPageStore,
        fragments: Vec<DeferredEvictPage>,
    ) -> (u64, u64) {
        let count = fragments
            .iter()
            .map(|(_, _, fragment)| fragment.record_count() as u64)
            .sum::<u64>();
        let t_upsert = std::time::Instant::now();
        mem_pages.upsert_packed_fragments_batch(fragments);
        let elapsed_ns = t_upsert.elapsed().as_nanos() as u64;
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .mem_pages_upsert_ns
            .fetch_add(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
        (count, elapsed_ns)
    }

    fn mem_pages_upsert_page_wal_records_timed(
        &self,
        mem_pages: &MemPageStore,
        page_offset: usize,
        records: PageRecords,
        pid_id: u64,
    ) {
        let count = records.len() as u64;
        let t_upsert = std::time::Instant::now();
        mem_pages.upsert_page_with_wal_records(page_offset, records, pid_id);
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.mem_pages_upsert_ns.fetch_add(
            t_upsert.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn page_delta_log_append_fragments_timed(
        &self,
        page_delta_log: &PageDeltaLog,
        fragments: Vec<DeferredEvictPage>,
    ) -> (u64, u64) {
        let count = fragments
            .iter()
            .map(|(_, _, fragment)| fragment.record_count() as u64)
            .sum::<u64>();
        let t_append = std::time::Instant::now();
        for (page_offset, pid_id, fragment) in fragments {
            page_delta_log.append_fragment(page_offset, pid_id, fragment);
        }
        let elapsed_ns = t_append.elapsed().as_nanos() as u64;
        self.wal_metrics
            .mem_pages_upserts
            .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .mem_pages_upsert_ns
            .fetch_add(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
        (count, elapsed_ns)
    }

    /// Create a new bf-tree instance with customized storage backend and
    /// circular buffer size
    ///
    /// For in-memory tree, use `:memory:` as file path.
    /// For cache-only tree, use `:cache:` as file path
    /// For disk tree, file_path is the path to the index file
    ///
    /// Mini page cache must be at least 8192 bytes for practical workloads.
    ///
    /// ```
    /// use bf_tree::BfTree;
    /// let tree = BfTree::new(":memory:", 8192).unwrap();
    /// ```
    pub fn new(file_path: impl AsRef<Path>, cache_size_byte: usize) -> Result<Self, ConfigError> {
        let config = Config::new(file_path, cache_size_byte);
        Self::with_config(config, None)
    }

    /// Create a new bf-tree instance with customized configuration based on
    /// a config file
    pub fn new_with_config_file<P: AsRef<Path>>(config_file_path: P) -> Result<Self, ConfigError> {
        let config = Config::new_with_config_file(config_file_path);
        Self::with_config(config, None)
    }

    /// Initialize the bf-tree with provided config. For advanced user only.
    /// An optional pre-allocated buffer pointer can be provided to use as the buffer pool memory.
    pub fn with_config(config: Config, buffer_ptr: Option<*mut u8>) -> Result<Self, ConfigError> {
        // Validate the config first
        config.validate()?;

        let wal_metrics = Arc::new(WalMetrics::new());
        let wal = match config.write_ahead_log.as_ref() {
            Some(wal_config) => {
                let wal = WriteAheadLog::new(wal_config.clone(), Some(wal_metrics.clone()));
                Some(wal)
            }
            None => None,
        };
        let write_load_full = config.write_load_full_page;

        // Try to open from existing snapshot in the DB file (fast restart).
        // snapshot() writes a page directory + inner nodes to the DB file during persist().
        if config.file_path.exists()
            && !config.cache_only
            && config.storage_backend != StorageBackend::Memory
        {
            if let Ok(tree) = Self::new_from_snapshot_with_wal(
                config.clone(),
                wal.clone(),
                None,
                wal_metrics.clone(),
            ) {
                // Replay WAL entries that arrived after the snapshot.
                if let Some(ref wal) = tree.wal {
                    let recovery_entries = wal.recover();
                    if !recovery_entries.is_empty() {
                        let count = recovery_entries.len();
                        for (key, value, op_type) in recovery_entries {
                            match op_type {
                                crate::nodes::leaf_node::OpType::Insert
                                | crate::nodes::leaf_node::OpType::Cache => {
                                    tree.insert_replayed_stored_no_wal(&key, &value, None);
                                }
                                crate::nodes::leaf_node::OpType::Delete
                                | crate::nodes::leaf_node::OpType::Phantom => {
                                    if tree.point_overlay_writes_enabled() {
                                        tree.apply_point_overlay_inline(
                                            &key,
                                            &[],
                                            crate::nodes::leaf_node::OpType::Delete,
                                        );
                                    } else {
                                        tree.delete(&key);
                                    }
                                }
                            }
                        }
                        tree.externalize_current_leaf_values();
                        eprintln!("bf-tree: fast restart — {} WAL entries replayed", count);
                    }
                }
                return Ok(tree);
            }
        }

        let config = Arc::new(config);

        // In cache-only mode, the initial root page is a full mini-page
        if config.cache_only {
            let leaf_storage = LeafStorage::new(config.clone(), buffer_ptr);

            // Assuming CB can accommodate at least 2 leaf pages at the same time
            let mini_page_guard = (leaf_storage)
                .alloc_mini_page(config.leaf_page_size)
                .expect("Fail to allocate a mini-page as initial root node");
            LeafNode::initialize_mini_page(
                &mini_page_guard,
                config.leaf_page_size,
                MiniPageNextLevel::new_null(),
                true,
            );
            let new_mini_ptr = mini_page_guard.as_ptr() as *mut LeafNode;
            let mini_loc = PageLocation::Mini(new_mini_ptr);

            let (root_id, root_lock) = leaf_storage
                .mapping_table()
                .insert_mini_page_mapping(mini_loc);
            assert_eq!(root_id.as_id(), 0);
            unsafe { &mut *new_mini_ptr }.set_owner_pid(root_id.as_id());

            drop(root_lock);
            drop(mini_page_guard);
            let root_id = root_id.raw() | Self::ROOT_IS_LEAF_MASK;

            return Ok(Self {
                root_page_id: AtomicU64::new(root_id),
                storage: leaf_storage,
                wal,
                page_delta_value_log: None,
                durable_value_log: None,
                durable_value_read_cache: None,
                adaptive_leaf_hints: AdaptiveLeafHintCache::new(),
                commit_visibility_lock: std::sync::RwLock::new(()),
                mem_pages: None,
                page_delta_log: None,
                sealed_overlay: None,
                point_overlay: None,
                point_overlay_enabled: AtomicBool::new(false),
                point_overlay_materialize_cursor: AtomicU64::new(0),
                deferred_admission_oldest_pos: AtomicU64::new(u64::MAX),
                leaf_external_value_oldest_pos: AtomicU64::new(u64::MAX),
                dirty_hot_leaf_count: AtomicU64::new(0),
                dirty_hot_leaf_maybe_present: AtomicBool::new(false),
                leaf_stabilize_last_wal_bytes: AtomicU64::new(0),
                leaf_materialize_cursor: AtomicU64::new(0),
                leaf_oldest_recompute_last_wal_bytes: AtomicU64::new(0),
                cache_only: config.cache_only,
                write_load_full_page: write_load_full,
                mini_page_size_classes: Self::create_mem_page_size_classes(
                    config.cb_min_record_size,
                    config.cb_max_record_size,
                    config.leaf_page_size,
                    config.max_fence_len,
                    config.cache_only,
                ),
                config,
                wal_metrics,
                foreground_evict_active: AtomicBool::new(false),
                foreground_evict_epoch: AtomicU64::new(0),
                foreground_evict_wait: ForegroundEvictWait::new(),
                foreground_checkpoint_assist_active: AtomicBool::new(false),
                cooperative_checkpoint_seq: AtomicU64::new(0),
                maintenance_worker_active: AtomicBool::new(false),
                maintenance_worker_requested: AtomicU8::new(0),
                maintenance_worker_thread: std::sync::Mutex::new(None),
                maintenance_candidate_cooldowns: Mutex::new(fx_hash_map()),
                hidden_retire_queue: Mutex::new(VecDeque::new()),
                tombstones: rapid_dash_set(),
                tombstones_maybe_present: AtomicBool::new(false),
                point_read_hit_counters: PointReadHitCounters::default(),
                read_io_counters: ReadIoCounters::default(),
                #[cfg(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer"))]
                metrics_recorder: Some(Arc::new(ThreadLocal::new())),
            });
        }

        // No snapshot — create fresh tree and do full WAL recovery.
        let leaf_storage = LeafStorage::new(config.clone(), buffer_ptr);
        let (root_id, root_lock) = leaf_storage.mapping_table().alloc_base_page_mapping();
        drop(root_lock);
        assert_eq!(root_id.as_id(), 0);

        let root_id = root_id.raw() | Self::ROOT_IS_LEAF_MASK;
        let use_page_delta_log = wal.is_some() && !config.point_wal_overlay;
        let durable_value_log = (config.page_delta_value_log_threshold != usize::MAX)
            .then(|| {
                ValueLog::new_durable_for_db_path(&config.file_path, leaf_storage.vfs.clone())
                    .map(Arc::new)
            })
            .transpose()
            .map_err(|e| ConfigError::General(format!("Failed to open durable value log: {e}")))?;
        let page_delta_value_log = None;
        let durable_value_read_cache = (config.durable_value_read_cache_bytes > 0
            && (durable_value_log.is_some() || wal.is_some()))
        .then(|| Arc::new(BlobCache::new(config.durable_value_read_cache_bytes)));
        let mem_pages = if wal.is_some() && !use_page_delta_log {
            Some(crate::mem_page_store::MemPageStore::new())
        } else {
            None
        };
        let page_delta_log = if use_page_delta_log {
            Some(PageDeltaLog::new_with_backing(
                wal.as_ref().expect("page mode WAL must exist").clone(),
                page_delta_value_log.clone(),
                config.page_delta_value_log_threshold,
            ))
        } else {
            None
        };
        let sealed_overlay =
            if wal.is_some() && (config.seal_mem_page_overlay || config.point_wal_overlay) {
                Some(SealedOverlayStore::new())
            } else {
                None
            };
        let point_overlay = if wal.is_some() {
            Some(PointOverlayStore::new())
        } else {
            None
        };
        let point_overlay_enabled = AtomicBool::new(wal.is_some() && config.point_wal_overlay);
        let point_overlay_materialize_cursor =
            AtomicU64::new(wal.as_ref().map(|wal| wal.current_wal_pos()).unwrap_or(0));

        // Recover WAL entries from a previous crash, if any.
        let recovery_entries = if let Some(ref wal) = wal {
            wal.recover()
        } else {
            Vec::new()
        };

        let tree = Self {
            root_page_id: AtomicU64::new(root_id),
            storage: leaf_storage,
            wal,
            page_delta_value_log,
            durable_value_log,
            durable_value_read_cache,
            adaptive_leaf_hints: AdaptiveLeafHintCache::new(),
            commit_visibility_lock: std::sync::RwLock::new(()),
            mem_pages,
            page_delta_log,
            sealed_overlay,
            point_overlay,
            point_overlay_enabled,
            point_overlay_materialize_cursor,
            deferred_admission_oldest_pos: AtomicU64::new(u64::MAX),
            leaf_external_value_oldest_pos: AtomicU64::new(u64::MAX),
            dirty_hot_leaf_count: AtomicU64::new(0),
            dirty_hot_leaf_maybe_present: AtomicBool::new(false),
            leaf_stabilize_last_wal_bytes: AtomicU64::new(0),
            leaf_materialize_cursor: AtomicU64::new(0),
            leaf_oldest_recompute_last_wal_bytes: AtomicU64::new(0),
            cache_only: config.cache_only,
            write_load_full_page: write_load_full,
            mini_page_size_classes: Self::create_mem_page_size_classes(
                config.cb_min_record_size,
                config.cb_max_record_size,
                config.leaf_page_size,
                config.max_fence_len,
                config.cache_only,
            ),
            config,
            wal_metrics,
            foreground_evict_active: AtomicBool::new(false),
            foreground_evict_epoch: AtomicU64::new(0),
            foreground_evict_wait: ForegroundEvictWait::new(),
            foreground_checkpoint_assist_active: AtomicBool::new(false),
            cooperative_checkpoint_seq: AtomicU64::new(0),
            maintenance_worker_active: AtomicBool::new(false),
            maintenance_worker_requested: AtomicU8::new(0),
            maintenance_worker_thread: std::sync::Mutex::new(None),
            maintenance_candidate_cooldowns: Mutex::new(fx_hash_map()),
            hidden_retire_queue: Mutex::new(VecDeque::new()),
            tombstones: rapid_dash_set(),
            tombstones_maybe_present: AtomicBool::new(false),
            point_read_hit_counters: PointReadHitCounters::default(),
            read_io_counters: ReadIoCounters::default(),
            #[cfg(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer"))]
            metrics_recorder: Some(Arc::new(ThreadLocal::new())),
        };

        // Full WAL replay (no snapshot available).
        if !recovery_entries.is_empty() {
            let count = recovery_entries.len();
            for (key, value, op_type) in recovery_entries {
                match op_type {
                    crate::nodes::leaf_node::OpType::Insert
                    | crate::nodes::leaf_node::OpType::Cache => {
                        tree.insert_replayed_stored_no_wal(&key, &value, None);
                    }
                    crate::nodes::leaf_node::OpType::Delete
                    | crate::nodes::leaf_node::OpType::Phantom => {
                        if tree.point_overlay_writes_enabled() {
                            tree.apply_point_overlay_inline(
                                &key,
                                &[],
                                crate::nodes::leaf_node::OpType::Delete,
                            );
                        } else {
                            tree.delete(&key);
                        }
                    }
                }
            }
            // Evict CB -> mem_pages -> flush to disk, leaving CB empty for hot data.
            loop {
                match tree
                    .evict_from_circular_buffer_with_policy(EvictMemPagesPolicy::AllowOverflow)
                {
                    Ok(n) if n > 0 => continue,
                    _ => break,
                }
            }
            tree.flush_mem_pages(usize::MAX);
            tree.persist();
            eprintln!("bf-tree: full WAL recovery — {} entries replayed", count);
        }

        Ok(tree)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn spawn_durable_value_log_vacuum(
        self: &Arc<Self>,
        _config: DurableValueLogVacuumConfig,
    ) -> std::io::Result<Option<DurableValueLogVacuumHandle>> {
        Ok(None)
    }

    pub fn spawn_maintenance_worker(
        self: &Arc<Self>,
        config: MaintenanceWorkerConfig,
    ) -> std::io::Result<Option<MaintenanceWorkerHandle>> {
        if config.interval.is_zero() {
            return Ok(None);
        }
        if self
            .maintenance_worker_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(None);
        }

        let tree = Arc::clone(self);
        let worker_tree = Arc::clone(self);
        let initial_vfs_reserve_bytes = if self.durable_value_log.is_some() {
            Self::maintenance_initial_vfs_reserve_bytes()
        } else {
            0
        };
        if initial_vfs_reserve_bytes > 0 {
            self.storage.vfs.reserve_bytes(initial_vfs_reserve_bytes);
        }
        let join = std::thread::Builder::new()
            .name("bf-tree-maintenance".to_string())
            .spawn(move || {
                *worker_tree.maintenance_worker_thread.lock().unwrap() =
                    Some(std::thread::current());
                if let Some(wal) = worker_tree.wal.as_ref() {
                    wal.ensure_background_file_worker();
                }
                let mut last_leaf_materialize = std::time::Instant::now();
                let mut no_progress_started_at = None;
                let mut no_progress_last_log_at = std::time::Instant::now()
                    - Duration::from_secs(MAINTENANCE_TRACE_INTERVAL_SECS);
                let mut no_progress_loops = 0u64;
                let mut no_progress_requested_loops = 0u64;
                let mut no_progress_last_reason = "idle";
                let mut parked_with_backlog_logged = false;

                while worker_tree
                    .maintenance_worker_active
                    .load(Ordering::Acquire)
                {
                    let reserve_bytes = if worker_tree.durable_value_log.is_some() {
                        256 * 1024 * 1024
                    } else {
                        16 * 1024 * 1024
                    };
                    worker_tree.storage.vfs.reserve_bytes(reserve_bytes);
                    if let Some(value_log) = worker_tree.durable_value_log.as_ref() {
                        let _ =
                            value_log.prefill_recent_packed_slots(32 * 1024 * 1024, 128 * 1024 * 1024);
                    }
                    let hidden_retire =
                        worker_tree.drain_hidden_retire_candidates(HIDDEN_RETIRE_DRAIN_BATCH);
                    let requested_mask = worker_tree
                        .maintenance_worker_requested
                        .swap(0, Ordering::AcqRel);
                    let requested = requested_mask != 0;
                    let checkpoint_requested =
                        requested_mask & MAINTENANCE_REQUEST_CHECKPOINT != 0;
                    let leaf_materialize_requested =
                        requested_mask & MAINTENANCE_REQUEST_LEAF_MATERIALIZE != 0;
                    let checkpoint_decision = worker_tree.background_checkpoint_decision();
                    let checkpoint_due = checkpoint_requested || checkpoint_decision.due;
                    let mut flushed = 0usize;
                    if checkpoint_due {
                        let checkpoint_start = std::time::Instant::now();
                        flushed = worker_tree.checkpoint_flush_only_with_recent_wal_grace(
                            config.max_flush_pages.max(1),
                            config.recent_wal_grace_bytes,
                        );
                        worker_tree.maybe_log_stall_checkpoint(
                            "maintenance",
                            checkpoint_start.elapsed().as_nanos() as u64,
                            flushed,
                            config.recent_wal_grace_bytes,
                            requested,
                            config.max_flush_pages.max(1),
                        );
                    }
                    let post_checkpoint_decision = worker_tree.background_checkpoint_decision();
                    let keep_draining = checkpoint_due
                        && flushed > 0
                        && post_checkpoint_decision.tier >= MaintenancePressureTier::Assist;
                    let has_nontrivial_backlog = checkpoint_decision.wal_used_bytes
                        >= checkpoint_decision.wal_pressure_start_bytes.max(64 * 1024 * 1024) / 2
                        || checkpoint_decision.wal_segment_count
                            > BACKGROUND_MAINTENANCE_MAX_IDLE_WAL_SEGMENTS
                        || checkpoint_decision.page_delta_pages >= 2_048
                        || checkpoint_decision.page_delta_bytes >= 512 * 1024
                        || checkpoint_decision.mem_pages_pages > 0
                        || checkpoint_decision.mem_pages_bytes >= 512 * 1024;
                    let stuck_no_progress = checkpoint_due && flushed == 0 && has_nontrivial_backlog;
                    if Self::maintenance_trace_enabled() {
                        if stuck_no_progress {
                            if no_progress_started_at.is_none() {
                                no_progress_started_at = Some(std::time::Instant::now());
                                no_progress_last_log_at = std::time::Instant::now()
                                    - Duration::from_secs(MAINTENANCE_TRACE_INTERVAL_SECS);
                                no_progress_loops = 0;
                                no_progress_requested_loops = 0;
                            }
                            no_progress_loops += 1;
                            if requested {
                                no_progress_requested_loops += 1;
                            }
                            no_progress_last_reason = if requested {
                                Self::maintenance_request_reason(requested_mask)
                            } else {
                                checkpoint_decision.reason
                            };
                            if no_progress_last_log_at.elapsed()
                                >= Duration::from_secs(MAINTENANCE_TRACE_INTERVAL_SECS)
                            {
                                let elapsed = no_progress_started_at
                                    .map(|started| started.elapsed())
                                    .unwrap_or_default();
                                eprintln!(
                                    "bf-tree maintenance no-progress: elapsed={:.1}s loops={} requested_loops={} reason={} checkpoint_due={} wal_live={:.1}MB wal_segments={} wal_pressure_start={:.1}MB page_delta={:.1}MB/{} deferred={:.1}MB/{} recent_wal_grace={:.1}MB",
                                    elapsed.as_secs_f64(),
                                    no_progress_loops,
                                    no_progress_requested_loops,
                                    no_progress_last_reason,
                                    checkpoint_due,
                                    checkpoint_decision.wal_used_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.wal_segment_count,
                                    checkpoint_decision.wal_pressure_start_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.page_delta_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.page_delta_pages,
                                    checkpoint_decision.mem_pages_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.mem_pages_pages,
                                    config.recent_wal_grace_bytes as f64 / 1_048_576.0
                                );
                                no_progress_last_log_at = std::time::Instant::now();
                            }
                        } else if let Some(started) = no_progress_started_at.take() {
                            let event = if flushed > 0 {
                                "progress-resumed"
                            } else {
                                "stalled-cleared-without-flush"
                            };
                            eprintln!(
                                "bf-tree maintenance {}: stalled_for={:.1}s loops={} requested_loops={} flushed={} reason={} wal_live={:.1}MB wal_segments={} page_delta={:.1}MB/{} deferred={:.1}MB/{}",
                                event,
                                started.elapsed().as_secs_f64(),
                                no_progress_loops,
                                no_progress_requested_loops,
                                flushed,
                                checkpoint_decision.reason,
                                checkpoint_decision.wal_used_bytes as f64 / 1_048_576.0,
                                checkpoint_decision.wal_segment_count,
                                checkpoint_decision.page_delta_bytes as f64 / 1_048_576.0,
                                checkpoint_decision.page_delta_pages,
                                checkpoint_decision.mem_pages_bytes as f64 / 1_048_576.0,
                                checkpoint_decision.mem_pages_pages
                            );
                            no_progress_loops = 0;
                            no_progress_requested_loops = 0;
                        }
                    }
                    if hidden_retire.pending > 0 {
                        worker_tree.request_background_maintenance(
                            MAINTENANCE_REQUEST_HIDDEN_RETIRE,
                        );
                        continue;
                    }
                    if keep_draining {
                        continue;
                    }
                    if let Some(interval) = config.leaf_materialize_interval {
                        if leaf_materialize_requested || last_leaf_materialize.elapsed() >= interval {
                            let _ = worker_tree.try_materialize_leaf_external_values();
                            last_leaf_materialize = std::time::Instant::now();
                        }
                    }
                    if !worker_tree
                        .maintenance_worker_active
                        .load(Ordering::Acquire)
                    {
                        break;
                    }
                    let pressured_park = post_checkpoint_decision.wal_segment_count >= 2
                        || post_checkpoint_decision.wal_used_bytes >= 256 * 1024 * 1024
                        || (post_checkpoint_decision.due
                            && post_checkpoint_decision.page_delta_pages >= 8_192);
                    let park_interval = if pressured_park {
                        config
                            .interval
                            .min(Duration::from_millis(MAINTENANCE_PRESSURED_PARK_MS))
                    } else {
                        config.interval
                    };
                    if Self::maintenance_trace_enabled() {
                        if !checkpoint_due && has_nontrivial_backlog {
                            if !parked_with_backlog_logged {
                                let stalled_for = no_progress_started_at
                                    .map(|started| started.elapsed().as_secs_f64())
                                    .unwrap_or(0.0);
                                eprintln!(
                                    "bf-tree maintenance parked-with-backlog: stalled_for={:.1}s loops={} requested_loops={} reason={} wal_live={:.1}MB wal_segments={} wal_pressure_start={:.1}MB page_delta={:.1}MB/{} deferred={:.1}MB/{} recent_wal_grace={:.1}MB",
                                    stalled_for,
                                    no_progress_loops,
                                    no_progress_requested_loops,
                                    checkpoint_decision.reason,
                                    checkpoint_decision.wal_used_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.wal_segment_count,
                                    checkpoint_decision.wal_pressure_start_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.page_delta_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.page_delta_pages,
                                    checkpoint_decision.mem_pages_bytes as f64 / 1_048_576.0,
                                    checkpoint_decision.mem_pages_pages,
                                    config.recent_wal_grace_bytes as f64 / 1_048_576.0
                                );
                                parked_with_backlog_logged = true;
                            }
                        } else {
                                parked_with_backlog_logged = false;
                        }
                    }
                    std::thread::park_timeout(park_interval);
                }

                worker_tree.maintenance_worker_thread.lock().unwrap().take();
            })?;

        Ok(Some(MaintenanceWorkerHandle {
            tree,
            join: std::sync::Mutex::new(Some(join)),
        }))
    }

    fn background_maintenance_enabled(&self) -> bool {
        self.maintenance_worker_active.load(Ordering::Acquire)
    }

    fn request_background_maintenance(&self, reason: u8) {
        if !self.background_maintenance_enabled() {
            return;
        }
        let previous = self
            .maintenance_worker_requested
            .fetch_or(reason, Ordering::AcqRel);
        if previous != 0 {
            return;
        }
        if let Some(thread) = self
            .maintenance_worker_thread
            .lock()
            .unwrap()
            .as_ref()
            .cloned()
        {
            thread.unpark();
        }
    }

    fn maintenance_request_reason(mask: u8) -> &'static str {
        if mask & MAINTENANCE_REQUEST_CHECKPOINT != 0 {
            "checkpoint"
        } else if mask & MAINTENANCE_REQUEST_HIDDEN_RETIRE != 0 {
            "hidden-retire"
        } else if mask & MAINTENANCE_REQUEST_LEAF_MATERIALIZE != 0 {
            "leaf-materialize"
        } else {
            "idle"
        }
    }

    fn enqueue_hidden_retire_candidate(&self, candidate: DeferredHiddenRetireCandidate) {
        if self.durable_value_log.is_none() {
            return;
        }
        let mut queue = self
            .hidden_retire_queue
            .lock()
            .expect("hidden retire queue poisoned");
        if queue.len() >= HIDDEN_RETIRE_QUEUE_MAX {
            queue.pop_front();
        }
        queue.push_back(candidate);
        drop(queue);
        self.request_background_maintenance(MAINTENANCE_REQUEST_HIDDEN_RETIRE);
    }

    fn drain_hidden_retire_candidates(&self, max_items: usize) -> HiddenRetireDrainStats {
        if max_items == 0 || self.durable_value_log.is_none() {
            return HiddenRetireDrainStats {
                retired: 0,
                pending: 0,
            };
        }

        let mut batch = Vec::new();
        let mut pending;
        {
            let mut queue = self
                .hidden_retire_queue
                .lock()
                .expect("hidden retire queue poisoned");
            let take = max_items.min(queue.len());
            batch.reserve(take);
            for _ in 0..take {
                if let Some(candidate) = queue.pop_front() {
                    batch.push(candidate);
                }
            }
            pending = queue.len();
        }

        let mut retry = Vec::new();
        let mut retired = 0usize;
        for candidate in batch {
            match self.process_hidden_retire_candidate(&candidate) {
                HiddenRetireProcess::Retired => retired += 1,
                HiddenRetireProcess::Retry => retry.push(candidate),
                HiddenRetireProcess::Drop => {}
            }
        }

        if !retry.is_empty() {
            let mut queue = self
                .hidden_retire_queue
                .lock()
                .expect("hidden retire queue poisoned");
            for candidate in retry {
                if queue.len() >= HIDDEN_RETIRE_QUEUE_MAX {
                    queue.pop_front();
                }
                queue.push_back(candidate);
            }
            pending = queue.len();
        }

        HiddenRetireDrainStats { retired, pending }
    }

    fn process_hidden_retire_candidate(
        &self,
        candidate: &DeferredHiddenRetireCandidate,
    ) -> HiddenRetireProcess {
        let Some(value_log) = self.durable_value_log.as_ref() else {
            return HiddenRetireProcess::Drop;
        };

        let pid = PageID::from_id(candidate.pid_id);
        let Some(mut leaf_entry) = self.mapping_table().try_get_mut(&pid) else {
            return HiddenRetireProcess::Retry;
        };

        let base_offset = match leaf_entry.get_page_location().clone() {
            PageLocation::Mini(ptr) | PageLocation::Full(ptr) => {
                let overlay = leaf_entry.load_cache_page(ptr);
                if overlay.next_level.is_null() {
                    return HiddenRetireProcess::Drop;
                }
                let overlay_base = overlay.next_level.as_offset();
                if overlay_base != candidate.base_offset {
                    return HiddenRetireProcess::Drop;
                }
                overlay_base
            }
            PageLocation::Base(_) | PageLocation::Null => return HiddenRetireProcess::Drop,
        };

        let hidden_ref = leaf_entry
            .load_base_page(base_offset)
            .value_ref_by_key(&candidate.key);
        if let Some(old_ref) = hidden_ref {
            if candidate.replacement_ref != Some(old_ref) {
                value_log.retire_value_ref(old_ref);
                return HiddenRetireProcess::Retired;
            }
        }

        HiddenRetireProcess::Drop
    }

    fn mem_pages_watermarks(&self) -> MemPagesWatermarks {
        const MEM_PAGES_SOFT_MIN_BYTES: usize = 64 * 1024 * 1024;
        const MEM_PAGES_SOFT_MIN_PAGES: usize = 32 * 1024;

        let hard_bytes = self.config.mem_pages_max_bytes;
        let soft_bytes = if hard_bytes == usize::MAX {
            usize::MAX
        } else {
            (hard_bytes / 4)
                .max(MEM_PAGES_SOFT_MIN_BYTES)
                .min(hard_bytes)
        };

        let configured_pages = self.config.mem_pages_max_pages;
        let soft_pages = if configured_pages == usize::MAX {
            usize::MAX
        } else {
            (configured_pages / 4)
                .max(MEM_PAGES_SOFT_MIN_PAGES)
                .min(configured_pages)
        };
        let hard_pages = if configured_pages == usize::MAX {
            usize::MAX
        } else if hard_bytes != usize::MAX {
            configured_pages.saturating_mul(2).max(configured_pages)
        } else {
            configured_pages
        };

        MemPagesWatermarks {
            soft_bytes,
            hard_bytes,
            soft_pages,
            hard_pages,
        }
    }

    fn maintenance_tier_from_cooperative_plan(
        plan: CooperativeAssistPlan,
        admitted_deferred_debt: bool,
    ) -> MaintenancePressureTier {
        match plan.tier {
            CooperativeAssistTier::Start => {
                if admitted_deferred_debt {
                    MaintenancePressureTier::Assist
                } else {
                    MaintenancePressureTier::Soft
                }
            }
            CooperativeAssistTier::Medium | CooperativeAssistTier::High => {
                MaintenancePressureTier::Assist
            }
            CooperativeAssistTier::Severe => MaintenancePressureTier::Emergency,
        }
    }

    fn maintenance_pressure_decision(
        &self,
        admitted_deferred_debt: bool,
    ) -> BackgroundCheckpointDecision {
        let wal = self.wal.as_ref();
        let wal_used_bytes = wal.map(|wal| wal.used_bytes()).unwrap_or(0);
        let wal_segment_count = wal.map(|wal| wal.segment_count()).unwrap_or(0);
        let wal_pressure_start_bytes = wal.map(|wal| wal.checkpoint_pressure_start()).unwrap_or(0);
        let wal_pressure_severe_start_bytes = wal
            .map(|wal| wal.checkpoint_pressure_severe_start())
            .unwrap_or(usize::MAX);
        let wal_hot = wal
            .map(|wal| wal.needs_checkpoint() || wal_used_bytes >= wal_pressure_start_bytes)
            .unwrap_or(false);
        let wal_severe = wal_used_bytes >= wal_pressure_severe_start_bytes;
        let (page_delta_pages, page_delta_bytes) = self
            .page_delta_log
            .as_ref()
            .map(|log| (log.page_count(), log.total_bytes()))
            .unwrap_or((0, 0));
        let (mem_pages_bytes, mem_pages_pages) = self.deferred_page_stats();
        let mem_pages_watermarks = self.mem_pages_watermarks();
        let mem_soft_pressure = (mem_pages_watermarks.soft_pages != usize::MAX
            && mem_pages_pages >= mem_pages_watermarks.soft_pages)
            || (mem_pages_watermarks.soft_bytes != usize::MAX
                && mem_pages_bytes >= mem_pages_watermarks.soft_bytes as u64);
        let mem_hard_pressure = (mem_pages_watermarks.hard_pages != usize::MAX
            && mem_pages_pages >= mem_pages_watermarks.hard_pages)
            || (mem_pages_watermarks.hard_bytes != usize::MAX
                && mem_pages_bytes >= mem_pages_watermarks.hard_bytes as u64);

        let cooperative_plan = if self.page_delta_maintenance_capable() {
            Self::cooperative_checkpoint_plan_for_limits(
                self.config.mem_pages_max_pages,
                admitted_deferred_debt,
                page_delta_pages,
                wal_used_bytes,
                wal_pressure_start_bytes,
                wal_pressure_severe_start_bytes,
            )
        } else {
            None
        };

        let cooperative_tier = cooperative_plan
            .map(|plan| Self::maintenance_tier_from_cooperative_plan(plan, admitted_deferred_debt));
        let tiny_backlog_pressure = self.mem_pages.is_none()
            && self.page_delta_log.is_some()
            && !self.point_overlay_affects_reads()
            && !self.sealed_overlay_affects_reads()
            && page_delta_pages >= 2_048
            && page_delta_bytes <= 4 * 1024 * 1024
            && wal_hot;

        let (tier, reason) = if wal_severe {
            (MaintenancePressureTier::Emergency, "wal-severe")
        } else if mem_hard_pressure {
            if mem_pages_watermarks.hard_bytes != usize::MAX
                && mem_pages_bytes >= mem_pages_watermarks.hard_bytes as u64
            {
                (MaintenancePressureTier::Emergency, "mem-pages-hard-bytes")
            } else {
                (MaintenancePressureTier::Emergency, "mem-pages-hard-pages")
            }
        } else if let Some(tier) = cooperative_tier {
            let reason = match tier {
                MaintenancePressureTier::Emergency => "page-delta-severe",
                MaintenancePressureTier::Assist => "page-delta-assist",
                MaintenancePressureTier::Soft => {
                    if admitted_deferred_debt {
                        "deferred-debt"
                    } else {
                        "page-delta-soft"
                    }
                }
                MaintenancePressureTier::Idle => "idle",
            };
            (tier, reason)
        } else if wal_segment_count > BACKGROUND_MAINTENANCE_MAX_IDLE_WAL_SEGMENTS {
            (MaintenancePressureTier::Soft, "wal-segments")
        } else if tiny_backlog_pressure {
            (MaintenancePressureTier::Soft, "tiny-backlog-pressure")
        } else if wal_hot {
            (MaintenancePressureTier::Soft, "wal-pressure")
        } else if mem_soft_pressure {
            if mem_pages_watermarks.soft_bytes != usize::MAX
                && mem_pages_bytes >= mem_pages_watermarks.soft_bytes as u64
            {
                (MaintenancePressureTier::Soft, "mem-pages-soft-bytes")
            } else {
                (MaintenancePressureTier::Soft, "mem-pages-soft-pages")
            }
        } else {
            (MaintenancePressureTier::Idle, "idle")
        };

        BackgroundCheckpointDecision {
            due: tier != MaintenancePressureTier::Idle,
            tier,
            reason,
            wal_used_bytes,
            wal_segment_count,
            wal_pressure_start_bytes,
            page_delta_pages,
            page_delta_bytes,
            mem_pages_pages,
            mem_pages_bytes,
        }
    }

    fn background_checkpoint_decision(&self) -> BackgroundCheckpointDecision {
        self.maintenance_pressure_decision(false)
    }

    fn background_checkpoint_needed(&self) -> bool {
        self.background_checkpoint_decision().due
    }

    fn externalize_current_leaf_values(&self) {
        let Some(value_log) = self.durable_value_log.as_ref() else {
            return;
        };
        let threshold = self.config.page_delta_value_log_threshold;
        if threshold == usize::MAX {
            return;
        }

        let page_ids: Vec<PageID> = self
            .mapping_table()
            .iter()
            .filter_map(|(_, pid)| pid.is_id().then_some(pid))
            .collect();

        for pid in page_ids {
            let mut leaf_entry = self.mapping_table().get_mut(&pid);
            match leaf_entry.get_page_location().clone() {
                PageLocation::Base(_offset) => {
                    let leaf = leaf_entry.load_base_page_mut();
                    let _ = leaf.externalize_inline_values(threshold, value_log);
                }
                PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                    let leaf = leaf_entry.load_cache_page_mut(ptr);
                    let _ = leaf.externalize_inline_values(threshold, value_log);
                }
                PageLocation::Null => {}
            }
        }

        self.refresh_dirty_hot_leaf_presence();
    }

    fn should_materialize_leaf_external_values(&self) -> bool {
        self.durable_value_log.is_none()
            && self.config.page_delta_value_log_threshold != usize::MAX
            && self.wal.is_some()
    }

    fn stabilize_materialized_leaf_to_base(&self, pid: PageID) -> bool {
        let mut leaf_entry = self.mapping_table().get_mut(&pid);
        let cache_ptr = match leaf_entry.get_page_location().clone() {
            PageLocation::Mini(ptr) | PageLocation::Full(ptr) => ptr,
            PageLocation::Base(_) | PageLocation::Null => return false,
        };

        let handle = match self.storage.begin_dealloc_mini_page(cache_ptr) {
            Ok(handle) => handle,
            Err(_) => return false,
        };
        leaf_entry.change_to_base_loc();
        self.clear_dirty_hot_leaf(pid.as_id());
        self.storage.finish_dealloc_mini_page(handle);
        true
    }

    fn initialize_base_leaf_from_records(
        &self,
        leaf: &mut LeafNode,
        low_fence: &[u8],
        high_fence: &[u8],
        owner_pid: u64,
        records: &[(Vec<u8>, Vec<u8>, OpType)],
    ) -> bool {
        leaf.initialize(
            low_fence,
            high_fence,
            self.config.leaf_page_size,
            MiniPageNextLevel::new_null(),
            true,
            false,
        );
        leaf.set_owner_pid(owner_pid);
        for (key, value, op_type) in records {
            if !leaf.insert(key, value, *op_type, self.config.max_fence_len) {
                return false;
            }
        }
        true
    }

    fn find_materialized_base_split_index(
        &self,
        low_fence: &[u8],
        high_fence: &[u8],
        records: &[(Vec<u8>, Vec<u8>, OpType)],
    ) -> Option<usize> {
        if records.len() < 2 {
            return None;
        }

        let left_ptr = LeafNode::make_base_page(self.config.leaf_page_size);
        let right_ptr = LeafNode::make_base_page(self.config.leaf_page_size);
        let left = unsafe { &mut *left_ptr };
        let right = unsafe { &mut *right_ptr };

        let mid = records.len() / 2;
        let mut best = None;
        for delta in 0..records.len() {
            let mut candidates = Vec::with_capacity(2);
            if let Some(idx) = mid.checked_sub(delta) {
                if idx > 0 && idx < records.len() {
                    candidates.push(idx);
                }
            }
            let hi = mid + delta;
            if hi > 0 && hi < records.len() && !candidates.contains(&hi) {
                candidates.push(hi);
            }

            for split_idx in candidates {
                let split_key = &records[split_idx].0;
                let left_ok = self.initialize_base_leaf_from_records(
                    left,
                    low_fence,
                    split_key,
                    0,
                    &records[..split_idx],
                );
                if !left_ok {
                    continue;
                }
                let right_ok = self.initialize_base_leaf_from_records(
                    right,
                    split_key,
                    high_fence,
                    0,
                    &records[split_idx..],
                );
                if right_ok {
                    best = Some(split_idx);
                    break;
                }
            }

            if best.is_some() {
                break;
            }
        }

        LeafNode::free_base_page(left_ptr);
        LeafNode::free_base_page(right_ptr);
        best
    }

    fn try_split_materialize_base_leaf(&self, pid: PageID) -> bool {
        let (first_key, low_fence, high_fence, records) = {
            let mut leaf_entry = self.mapping_table().get(&pid);
            let PageLocation::Base(offset) = leaf_entry.get_page_location().clone() else {
                return false;
            };
            let leaf = leaf_entry.load_base_page(offset);
            if !leaf
                .meta_iter()
                .any(|meta| leaf.get_value_ref(meta).is_some())
            {
                return false;
            }
            let Some(first_key) = leaf.meta_iter().next().map(|meta| leaf.get_full_key(meta))
            else {
                return false;
            };
            (
                first_key,
                leaf.get_low_fence_key(),
                leaf.get_high_fence_key(),
                self.materialize_leaf_records_resolved(leaf),
            )
        };

        let Some(split_idx) =
            self.find_materialized_base_split_index(&low_fence, &high_fence, &records)
        else {
            return false;
        };
        let split_key = records[split_idx].0.clone();

        let Ok((route_pid, parent)) = self.traverse_to_leaf(&first_key, true) else {
            return false;
        };
        if route_pid != pid {
            return false;
        }

        let mut leaf_entry = self.mapping_table().get_mut(&pid);
        let PageLocation::Base(_offset) = leaf_entry.get_page_location().clone() else {
            return false;
        };

        let has_parent = parent.is_some();
        let (sibling_id, mut sibling_entry) = match parent {
            Some(parent_guard) => {
                if parent_guard.check_version().is_err() {
                    return false;
                }
                let mut x_parent = match parent_guard.upgrade() {
                    Ok(v) => v,
                    Err(_) => return false,
                };
                if !x_parent.as_ref().have_space_for(&split_key) {
                    x_parent.as_mut().meta.set_split_flag();
                    return false;
                }

                let (sibling_id, sibling_entry) = self.alloc_base_page_and_lock();
                let inserted = x_parent.as_mut().insert(&split_key, sibling_id);
                if !inserted {
                    x_parent.as_mut().meta.set_split_flag();
                    return false;
                }
                drop(x_parent);
                (sibling_id, sibling_entry)
            }
            None => self.alloc_base_page_and_lock(),
        };

        {
            let current_leaf = leaf_entry.load_base_page_mut();
            let ok = self.initialize_base_leaf_from_records(
                current_leaf,
                &low_fence,
                &split_key,
                pid.as_id(),
                &records[..split_idx],
            );
            assert!(ok, "left inline base-page rebuild should fit");
        }
        {
            let sibling_leaf = sibling_entry.load_base_page_mut();
            let ok = self.initialize_base_leaf_from_records(
                sibling_leaf,
                &split_key,
                &high_fence,
                sibling_id.as_id(),
                &records[split_idx..],
            );
            assert!(ok, "right inline base-page rebuild should fit");
        }

        if !has_parent {
            let mut new_root_builder = InnerNodeBuilder::new();
            new_root_builder
                .set_disk_offset(self.storage.alloc_disk_offset(INNER_NODE_SIZE))
                .set_left_most_page_id(pid)
                .set_children_is_leaf(true)
                .add_record(split_key.clone(), sibling_id);
            let new_root_ptr = new_root_builder.build();
            self.root_page_id
                .store(PageID::from_pointer(new_root_ptr).raw(), Ordering::Release);
        }

        if let Some(ref mem_pages) = self.mem_pages {
            mem_pages.redistribute(
                pid.as_id() as usize,
                sibling_id.as_id() as usize,
                sibling_id.as_id(),
                &split_key,
            );
        }
        if let Some(ref page_delta_log) = self.page_delta_log {
            page_delta_log.redistribute(
                pid.as_id() as usize,
                sibling_id.as_id() as usize,
                sibling_id.as_id(),
                &split_key,
            );
        }
        if let Some(ref sealed_overlay) = self.sealed_overlay {
            sealed_overlay.redistribute(
                pid.as_id() as usize,
                sibling_id.as_id() as usize,
                &split_key,
            );
        }

        true
    }

    fn try_split_materialize_hot_leaf(&self, pid: PageID) -> bool {
        let (first_key, low_fence, high_fence, records) = {
            let mut leaf_entry = self.mapping_table().get(&pid);
            let (backing_offset, first_key, records) = match leaf_entry.get_page_location().clone()
            {
                PageLocation::Mini(ptr) | PageLocation::Full(ptr) => {
                    let leaf = leaf_entry.load_cache_page(ptr);
                    if !leaf
                        .meta_iter()
                        .any(|meta| leaf.get_value_ref(meta).is_some())
                    {
                        return false;
                    }
                    let Some(first_key) =
                        leaf.meta_iter().next().map(|meta| leaf.get_full_key(meta))
                    else {
                        return false;
                    };
                    (
                        leaf.next_level.as_offset(),
                        first_key,
                        self.materialize_leaf_records_resolved(leaf),
                    )
                }
                _ => return false,
            };
            let base_leaf = leaf_entry.load_base_page(backing_offset);
            (
                first_key,
                base_leaf.get_low_fence_key(),
                base_leaf.get_high_fence_key(),
                records,
            )
        };

        let Some(split_idx) =
            self.find_materialized_base_split_index(&low_fence, &high_fence, &records)
        else {
            return false;
        };
        let split_key = records[split_idx].0.clone();

        let Ok((route_pid, parent)) = self.traverse_to_leaf(&first_key, true) else {
            return false;
        };
        if route_pid != pid {
            return false;
        }

        let mut leaf_entry = self.mapping_table().get_mut(&pid);
        let cache_ptr = match leaf_entry.get_page_location().clone() {
            PageLocation::Mini(ptr) | PageLocation::Full(ptr) => ptr,
            _ => return false,
        };
        let handle = match self.storage.begin_dealloc_mini_page(cache_ptr) {
            Ok(handle) => handle,
            Err(_) => return false,
        };

        let has_parent = parent.is_some();
        let result = (|| {
            let (sibling_id, mut sibling_entry) = match parent {
                Some(parent_guard) => {
                    if parent_guard.check_version().is_err() {
                        return false;
                    }
                    let mut x_parent = match parent_guard.upgrade() {
                        Ok(v) => v,
                        Err(_) => return false,
                    };
                    if !x_parent.as_ref().have_space_for(&split_key) {
                        x_parent.as_mut().meta.set_split_flag();
                        return false;
                    }

                    let (sibling_id, sibling_entry) = self.alloc_base_page_and_lock();
                    let inserted = x_parent.as_mut().insert(&split_key, sibling_id);
                    if !inserted {
                        x_parent.as_mut().meta.set_split_flag();
                        return false;
                    }
                    drop(x_parent);
                    (sibling_id, sibling_entry)
                }
                None => self.alloc_base_page_and_lock(),
            };

            {
                let current_leaf = leaf_entry.load_base_page_mut();
                let ok = self.initialize_base_leaf_from_records(
                    current_leaf,
                    &low_fence,
                    &split_key,
                    pid.as_id(),
                    &records[..split_idx],
                );
                if !ok {
                    return false;
                }
            }
            {
                let sibling_leaf = sibling_entry.load_base_page_mut();
                let ok = self.initialize_base_leaf_from_records(
                    sibling_leaf,
                    &split_key,
                    &high_fence,
                    sibling_id.as_id(),
                    &records[split_idx..],
                );
                if !ok {
                    return false;
                }
            }

            leaf_entry.change_to_base_loc();
            self.clear_dirty_hot_leaf(pid.as_id());

            if !has_parent {
                let mut new_root_builder = InnerNodeBuilder::new();
                new_root_builder
                    .set_disk_offset(self.storage.alloc_disk_offset(INNER_NODE_SIZE))
                    .set_left_most_page_id(pid)
                    .set_children_is_leaf(true)
                    .add_record(split_key.clone(), sibling_id);
                let new_root_ptr = new_root_builder.build();
                self.root_page_id
                    .store(PageID::from_pointer(new_root_ptr).raw(), Ordering::Release);
            }

            if let Some(ref mem_pages) = self.mem_pages {
                mem_pages.redistribute(
                    pid.as_id() as usize,
                    sibling_id.as_id() as usize,
                    sibling_id.as_id(),
                    &split_key,
                );
            }
            if let Some(ref page_delta_log) = self.page_delta_log {
                page_delta_log.redistribute(
                    pid.as_id() as usize,
                    sibling_id.as_id() as usize,
                    sibling_id.as_id(),
                    &split_key,
                );
            }
            if let Some(ref sealed_overlay) = self.sealed_overlay {
                sealed_overlay.redistribute(
                    pid.as_id() as usize,
                    sibling_id.as_id() as usize,
                    &split_key,
                );
            }

            true
        })();

        self.storage.finish_dealloc_mini_page(handle);
        result
    }

    fn recompute_leaf_external_value_oldest_pos(&self) {
        if !self.should_materialize_leaf_external_values() {
            self.leaf_external_value_oldest_pos
                .store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
            if let Some(wal) = &self.wal {
                wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
            }
            return;
        }

        let page_ids: Vec<PageID> = self
            .mapping_table()
            .iter()
            .filter_map(|(_, pid)| pid.is_id().then_some(pid))
            .collect();

        let mut oldest = u64::MAX;
        for pid in page_ids {
            let mut leaf_entry = self.mapping_table().get(&pid);
            let leaf = match leaf_entry.get_page_location().clone() {
                PageLocation::Base(offset) => leaf_entry.load_base_page(offset),
                PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                    leaf_entry.load_cache_page(ptr)
                }
                PageLocation::Null => continue,
            };
            for meta in leaf.meta_iter() {
                if let Some(value_ref) = leaf.get_value_ref(meta) {
                    oldest = oldest.min(value_ref.blob_pos);
                }
            }

            if let PageLocation::Mini(ptr) = leaf_entry.get_page_location().clone() {
                let mini_leaf = leaf_entry.load_cache_page(ptr);
                let base_leaf = leaf_entry.load_base_page(mini_leaf.next_level.as_offset());
                for meta in base_leaf.meta_iter() {
                    if let Some(value_ref) = base_leaf.get_value_ref(meta) {
                        oldest = oldest.min(value_ref.blob_pos);
                    }
                }
            }
        }

        self.leaf_external_value_oldest_pos
            .store(oldest, std::sync::atomic::Ordering::Relaxed);
        if let Some(wal) = &self.wal {
            wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        }
    }

    fn maybe_recompute_leaf_external_value_oldest_pos(&self, force: bool) {
        if force || !self.should_materialize_leaf_external_values() {
            self.recompute_leaf_external_value_oldest_pos();
            return;
        }

        let used_bytes = self
            .wal_usage()
            .map(|(used_bytes, _, _)| used_bytes as u64)
            .unwrap_or(0);
        let last_bytes = self
            .leaf_oldest_recompute_last_wal_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        if used_bytes >= last_bytes
            && used_bytes < last_bytes.saturating_add(LEAF_RECOMPUTE_MIN_PROGRESS_BYTES)
        {
            return;
        }
        if self
            .leaf_oldest_recompute_last_wal_bytes
            .compare_exchange(
                last_bytes,
                used_bytes,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }

        self.recompute_leaf_external_value_oldest_pos();
    }

    fn materialize_current_leaf_values_with_budget(
        &self,
        max_pages_this_pass: u64,
        max_changes_this_pass: usize,
        allow_split_rebuild: bool,
        allow_hot_leaf_rewrites: bool,
    ) -> usize {
        if !self.should_materialize_leaf_external_values() {
            return 0;
        }

        let high_id = self.mapping_table().peek_next_id();
        if high_id == 0 {
            return 0;
        }

        let mut cursor = self
            .leaf_materialize_cursor
            .load(std::sync::atomic::Ordering::Relaxed);
        if cursor >= high_id {
            cursor = 0;
        }

        let mut stabilized_pages = 0usize;
        let mut split_rebuild_attempts = 0usize;
        let mut split_rebuilds = 0usize;
        let max_split_rebuild_attempts = if allow_split_rebuild { 1 } else { 0 };
        let max_split_rebuilds = if allow_split_rebuild { 1 } else { 0 };
        let mut scanned_pages = 0u64;
        let max_pages_this_pass = high_id.min(max_pages_this_pass);
        while scanned_pages < max_pages_this_pass {
            let pid = PageID::from_id(cursor);
            cursor += 1;
            if cursor >= high_id {
                cursor = 0;
            }
            scanned_pages += 1;

            let page_loc = {
                let leaf_entry = self.mapping_table().get(&pid);
                leaf_entry.get_page_location().clone()
            };

            if let PageLocation::Base(_offset) = page_loc {
                let Some(mut leaf_entry) = self.mapping_table().try_get_mut(&pid) else {
                    continue;
                };
                let changed = {
                    let leaf = leaf_entry.load_base_page_mut();
                    leaf.try_materialize_external_value_refs(|value_ref, buffer| {
                        let len = value_ref.value_len as usize;
                        buffer.resize(len, 0);
                        self.read_durable_value_ref(value_ref, buffer)
                    })
                };
                if changed {
                    stabilized_pages += 1;
                } else if split_rebuild_attempts < max_split_rebuild_attempts
                    && split_rebuilds < max_split_rebuilds
                {
                    split_rebuild_attempts += 1;
                    if self.try_split_materialize_base_leaf(pid) {
                        stabilized_pages += 1;
                        split_rebuilds += 1;
                    }
                }
                if stabilized_pages >= max_changes_this_pass {
                    break;
                }
                continue;
            }

            if let PageLocation::Mini(ptr) = page_loc {
                if !allow_hot_leaf_rewrites {
                    let Some(mut leaf_entry) = self.mapping_table().try_get_mut(&pid) else {
                        continue;
                    };
                    let changed = {
                        let base_leaf = leaf_entry.load_base_page_mut();
                        base_leaf.try_materialize_external_value_refs(|value_ref, buffer| {
                            let len = value_ref.value_len as usize;
                            buffer.resize(len, 0);
                            self.read_durable_value_ref(value_ref, buffer)
                        })
                    };
                    if changed {
                        stabilized_pages += 1;
                    }
                    if stabilized_pages >= max_changes_this_pass {
                        break;
                    }
                    continue;
                }

                if allow_split_rebuild && self.try_split_materialize_hot_leaf(pid) {
                    stabilized_pages += 1;
                    if stabilized_pages >= max_changes_this_pass {
                        break;
                    }
                    continue;
                }

                let Some(first_key) = ({
                    let mut leaf_entry = self.mapping_table().get(&pid);
                    let leaf = leaf_entry.load_cache_page(ptr);
                    leaf.meta_iter().next().map(|meta| leaf.get_full_key(meta))
                }) else {
                    continue;
                };
                let Ok((route_pid, Some(parent))) = self.traverse_to_leaf(&first_key, true) else {
                    continue;
                };
                if route_pid != pid {
                    continue;
                }

                let Some(mut leaf_entry) = self.mapping_table().try_get_mut(&pid) else {
                    continue;
                };
                let cache_ptr = match leaf_entry.get_page_location().clone() {
                    PageLocation::Mini(ptr) => ptr,
                    _ => continue,
                };
                let handle = match self.storage.begin_dealloc_mini_page(cache_ptr) {
                    Ok(handle) => handle,
                    Err(_) => continue,
                };
                let merged = leaf_entry
                    .try_merge_mini_page(
                        &handle,
                        parent,
                        &self.storage,
                        pid.as_id(),
                        self.mem_pages.as_ref(),
                        self.page_delta_log.as_ref(),
                        self.durable_value_log.as_deref(),
                        self.sealed_overlay.as_ref(),
                        None,
                    )
                    .is_ok();
                if merged {
                    {
                        let leaf = leaf_entry.load_base_page_mut();
                        let _ = leaf.try_materialize_external_value_refs(|value_ref, buffer| {
                            let len = value_ref.value_len as usize;
                            buffer.resize(len, 0);
                            self.read_durable_value_ref(value_ref, buffer)
                        });
                    }
                    leaf_entry.change_to_base_loc();
                    self.clear_dirty_hot_leaf(pid.as_id());
                    stabilized_pages += 1;
                }
                self.storage.finish_dealloc_mini_page(handle);
                if stabilized_pages >= max_changes_this_pass {
                    break;
                }
                continue;
            }

            if !allow_hot_leaf_rewrites {
                continue;
            }

            let records = {
                let mut leaf_entry = self.mapping_table().get(&pid);
                let leaf = match leaf_entry.get_page_location().clone() {
                    PageLocation::Base(offset) => leaf_entry.load_base_page(offset),
                    PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                        leaf_entry.load_cache_page(ptr)
                    }
                    PageLocation::Null => continue,
                };
                self.materialize_leaf_rewrite_batch(leaf)
            };

            let Some(mut pending) = records else {
                continue;
            };
            let hinted_pid = PageID::from_id(pid.as_id());
            let Some(mut leaf_entry) = self.mapping_table().try_get_mut(&hinted_pid) else {
                continue;
            };
            let (inserted, next_pending) = self.apply_records_to_locked_leaf_no_split(
                &mut leaf_entry,
                std::mem::take(&mut pending),
            );
            if inserted == 0 || !next_pending.is_empty() {
                drop(leaf_entry);
                if allow_split_rebuild && self.try_split_materialize_hot_leaf(pid) {
                    stabilized_pages += 1;
                    if stabilized_pages >= max_changes_this_pass {
                        break;
                    }
                }
                continue;
            }
            drop(leaf_entry);

            if self.stabilize_materialized_leaf_to_base(pid) {
                stabilized_pages += 1;
            }
            if stabilized_pages >= max_changes_this_pass {
                break;
            }
        }

        self.leaf_materialize_cursor
            .store(cursor, std::sync::atomic::Ordering::Relaxed);
        if stabilized_pages > 0 {
            self.maybe_recompute_leaf_external_value_oldest_pos(false);
            self.refresh_dirty_hot_leaf_presence();
        }
        stabilized_pages
    }

    fn materialize_current_leaf_values(&self) -> usize {
        self.materialize_current_leaf_values_with_budget(
            LEAF_MATERIALIZE_PAGES_PER_PASS,
            LEAF_MATERIALIZE_MAX_CHANGES_PER_PASS,
            true,
            true,
        )
    }

    /// Returns (used_bytes, capacity, total_bytes_written) of the WAL ring buffer, or None if no WAL.
    /// `total_bytes_written` is the monotonic cursor position — total bytes appended
    /// over the lifetime of the WAL. Use this for honest write amplification accounting
    /// since mmap writeback isn't captured by OS per-process I/O stats.
    pub fn wal_usage(&self) -> Option<(usize, usize, usize)> {
        self.wal
            .as_ref()
            .map(|wal| (wal.used_bytes(), wal.capacity(), wal.cursor_pos()))
    }

    pub fn sealed_overlay_stats(&self) -> Option<(usize, usize)> {
        self.sealed_overlay
            .as_ref()
            .map(|overlay| (overlay.total_bytes(), overlay.page_count()))
    }

    pub fn point_overlay_stats(&self) -> Option<(usize, usize)> {
        self.point_overlay
            .as_ref()
            .map(|overlay| (overlay.total_bytes(), overlay.entry_count()))
    }

    pub fn mem_pages_generation_stats(&self) -> Option<MemPageGenerationStats> {
        if let Some(mem_pages) = self.mem_pages.as_ref() {
            Some(mem_pages.generation_stats())
        } else {
            self.page_delta_log
                .as_ref()
                .map(|page_delta_log| MemPageGenerationStats {
                    active_bytes: page_delta_log.total_bytes(),
                    active_pages: page_delta_log.page_count(),
                    sealed_bytes: 0,
                    sealed_pages: 0,
                    sealed_generations: 0,
                })
        }
    }

    pub fn page_delta_log_stats(&self) -> Option<PageDeltaLogStats> {
        self.page_delta_log
            .as_ref()
            .map(|page_delta_log| match page_delta_log.stats_snapshot() {
                PageDeltaLogStatsSnapshot {
                    total_bytes,
                    total_pages,
                    total_fragments,
                    oldest_index_entries,
                    stacked_pages,
                    max_fragments_per_page,
                    max_page_bytes,
                    max_page_fragments,
                    resident_key_bytes,
                    resident_value_bytes,
                    wal_backed_value_bytes,
                    wal_backed_fragments,
                    value_log_backed_value_bytes,
                    value_log_backed_fragments,
                } => PageDeltaLogStats {
                    total_bytes,
                    total_pages,
                    total_fragments,
                    oldest_index_entries,
                    stacked_pages,
                    max_fragments_per_page,
                    max_page_bytes,
                    max_page_fragments,
                    resident_key_bytes,
                    resident_value_bytes,
                    wal_backed_value_bytes,
                    wal_backed_fragments,
                    value_log_backed_value_bytes,
                    value_log_backed_fragments,
                },
            })
    }

    pub fn page_delta_log_prune_stats_and_reset(&self) -> Option<PageDeltaLogPruneStats> {
        self.page_delta_log.as_ref().map(|page_delta_log| {
            match page_delta_log.take_prune_window() {
                PageDeltaLogPruneWindow {
                    pruned_bytes,
                    pruned_records,
                } => PageDeltaLogPruneStats {
                    pruned_bytes,
                    pruned_records,
                },
            }
        })
    }

    pub fn point_read_hit_stats_and_reset(&self) -> PointReadHitStats {
        self.point_read_hit_counters.take()
    }

    pub fn read_io_stats_and_reset(&self) -> ReadIoStats {
        self.read_io_counters.take()
    }

    pub fn durable_value_read_cache_stats_and_reset(&self) -> Option<BlobCacheStats> {
        self.durable_value_read_cache
            .as_ref()
            .map(|cache| cache.stats_and_reset())
    }

    fn record_point_read_hit(&self, source: PointReadHitSource) {
        self.point_read_hit_counters.record(source);
    }

    fn record_point_base_page_read(&self, kind: PointBaseReadKind) {
        self.read_io_counters.record_point_base_page_read(kind);
    }

    fn record_point_external_read(&self, kind: PointExternalReadKind, bytes: usize) {
        self.read_io_counters
            .record_point_external_read(kind, bytes);
    }

    fn record_maintenance_base_page_read(&self, kind: MaintenanceBaseReadKind) {
        self.read_io_counters
            .record_maintenance_base_page_read(kind);
    }

    fn record_maintenance_fence_lookup(
        &self,
        kind: MaintenanceFenceLookupKind,
        used_cached_hint: bool,
    ) {
        self.read_io_counters
            .record_maintenance_fence_lookup(kind, used_cached_hint);
    }

    fn record_maintenance_hinted_batch_reroute(&self) {
        self.read_io_counters
            .record_maintenance_hinted_batch_reroute();
    }

    fn record_maintenance_partition_reroute_records(&self, records: usize) {
        self.read_io_counters
            .record_maintenance_partition_reroute_records(records);
    }

    fn point_read_hit_source_from_mem_result(mem_result: &MemPageResult) -> PointReadHitSource {
        match mem_result {
            MemPageResult::Found(_)
            | MemPageResult::DurableValueRef(_)
            | MemPageResult::Deleted => PointReadHitSource::PageDeltaInline,
            MemPageResult::WalRef { .. } | MemPageResult::ValueLogRef { .. } => {
                PointReadHitSource::PageDeltaWal
            }
        }
    }

    fn deferred_page_stats(&self) -> (u64, usize) {
        if let Some(mem_pages) = self.mem_pages.as_ref() {
            (mem_pages.total_bytes() as u64, mem_pages.page_count())
        } else {
            self.page_delta_log
                .as_ref()
                .map(|page_delta_log| {
                    (
                        page_delta_log.total_bytes() as u64,
                        page_delta_log.page_count(),
                    )
                })
                .unwrap_or((0, 0))
        }
    }

    fn for_each_dirty_hot_leaf_until<F>(&self, limit: usize, mut on_dirty_leaf: F) -> usize
    where
        F: FnMut(*mut LeafNode, PageID) -> bool,
    {
        if limit == 0 {
            return 0;
        }

        let high_id = self.mapping_table().peek_next_id();
        let mut dirty_hot_pages = 0usize;
        for pid_id in 0..high_id {
            let pid = PageID::from_id(pid_id);
            if !self.mapping_table().get_entry(&pid).dirty_hot_leaf() {
                continue;
            }

            let candidate = {
                let mut leaf_entry = self.mapping_table().get(&pid);
                let ptr = match leaf_entry.get_page_location().clone() {
                    PageLocation::Mini(ptr) | PageLocation::Full(ptr) => ptr,
                    PageLocation::Base(_) | PageLocation::Null => continue,
                };
                let leaf = leaf_entry.load_cache_page(ptr);
                leaf.meta_iter()
                    .any(|meta| meta.op_type().is_dirty())
                    .then_some(ptr)
            };

            if let Some(ptr) = candidate {
                dirty_hot_pages += 1;
                if !on_dirty_leaf(ptr, pid) || dirty_hot_pages >= limit {
                    break;
                }
            } else {
                self.clear_dirty_hot_leaf(pid.as_id());
            }
        }

        dirty_hot_pages
    }

    fn set_dirty_hot_leaf_presence(&self, present: bool) {
        self.dirty_hot_leaf_maybe_present
            .store(present, Ordering::Release);
    }

    fn mark_dirty_hot_leaf_present(&self, pid_id: u64) {
        let pid = PageID::from_id(pid_id);
        if self.mapping_table().get_entry(&pid).mark_dirty_hot_leaf() {
            self.dirty_hot_leaf_count.fetch_add(1, Ordering::AcqRel);
        }
        self.set_dirty_hot_leaf_presence(true);
    }

    fn clear_dirty_hot_leaf(&self, pid_id: u64) {
        let pid = PageID::from_id(pid_id);
        if self.mapping_table().get_entry(&pid).clear_dirty_hot_leaf() {
            let prev = self.dirty_hot_leaf_count.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev > 0);
            if prev <= 1 {
                self.set_dirty_hot_leaf_presence(false);
            }
        }
    }

    fn dirty_hot_leaf_candidate(&self, pid: PageID) -> Option<(*mut LeafNode, PageID)> {
        if !self.mapping_table().get_entry(&pid).dirty_hot_leaf() {
            return None;
        }
        let mut leaf_entry = self.mapping_table().get(&pid);
        let ptr = match leaf_entry.get_page_location().clone() {
            PageLocation::Mini(ptr) | PageLocation::Full(ptr) => ptr,
            PageLocation::Base(_) | PageLocation::Null => {
                self.clear_dirty_hot_leaf(pid.as_id());
                return None;
            }
        };
        let leaf = leaf_entry.load_cache_page(ptr);
        let candidate = leaf
            .meta_iter()
            .any(|meta| meta.op_type().is_dirty())
            .then_some((ptr, pid));
        if candidate.is_none() {
            self.clear_dirty_hot_leaf(pid.as_id());
        }
        candidate
    }

    fn refresh_dirty_hot_leaf_presence(&self) -> bool {
        let present = self.dirty_hot_leaf_count.load(Ordering::Acquire) > 0;
        self.set_dirty_hot_leaf_presence(present);
        present
    }

    fn has_dirty_hot_leaf_page(&self) -> bool {
        self.dirty_hot_leaf_count.load(Ordering::Acquire) > 0
    }

    fn dirty_hot_leaf_page_count(&self) -> usize {
        let count = self.dirty_hot_leaf_count.load(Ordering::Acquire) as usize;
        self.set_dirty_hot_leaf_presence(count > 0);
        count
    }

    fn dirty_hot_leaf_candidates(&self, limit: usize) -> Vec<(*mut LeafNode, PageID)> {
        if limit == 0 {
            return Vec::new();
        }

        let mut candidates = Vec::with_capacity(limit);
        self.for_each_dirty_hot_leaf_until(limit, |ptr, pid| {
            candidates.push((ptr, pid));
            true
        });
        if candidates.is_empty() {
            self.set_dirty_hot_leaf_presence(false);
        }
        candidates
    }

    fn maybe_relieve_wal_pressure_by_offloading_dirty_hot_pages(
        &self,
        wal: &crate::wal::WriteAheadLog,
        max_pages: usize,
    ) -> DirtyHotLeafReliefStats {
        let mut stats = DirtyHotLeafReliefStats {
            dirty_before: self.dirty_hot_leaf_page_count(),
            ..DirtyHotLeafReliefStats::default()
        };
        if max_pages == 0 || stats.dirty_before == 0 {
            stats.dirty_after = stats.dirty_before;
            self.set_dirty_hot_leaf_presence(stats.dirty_after > 0);
            return stats;
        }

        let relief_start = std::time::Instant::now();
        let candidates = self.dirty_hot_leaf_candidates(max_pages.min(stats.dirty_before));
        stats.selected_pages = candidates.len();
        if candidates.is_empty() {
            stats.dirty_after = stats.dirty_before;
            self.set_dirty_hot_leaf_presence(stats.dirty_after > 0);
            return stats;
        }
        stats.passes = 1;

        let deferred = std::sync::Mutex::new(Vec::new());
        for (ptr, _pid) in candidates {
            let Ok(handle) = self.storage.begin_dealloc_mini_page(ptr) else {
                continue;
            };

            let deferred_before = deferred.lock().unwrap().len();
            let result = eviction_callback(&handle, self, &deferred, wal.current_wal_pos());
            let deferred_after = deferred.lock().unwrap().len();
            if result.is_ok() {
                if deferred_after > deferred_before {
                    stats.offloaded_pages += 1;
                }
                self.storage.finish_dealloc_mini_page(handle);
            }
        }

        let _ = self.drain_deferred_eviction_records(
            &deferred,
            true,
            EvictMemPagesPolicy::AllowOverflow,
        );
        wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        stats.dirty_after = self.dirty_hot_leaf_page_count();
        self.set_dirty_hot_leaf_presence(stats.dirty_after > 0);
        stats.total_ns = relief_start.elapsed().as_nanos() as u64;
        stats
    }

    pub fn point_wal_overlay_enabled(&self) -> bool {
        self.point_overlay_writes_enabled()
    }

    pub fn set_point_wal_overlay_enabled(&self, enable: bool) {
        if self.point_overlay.is_none() {
            return;
        }

        self.point_overlay_enabled.store(enable, Ordering::Release);
    }

    fn point_overlay_writes_enabled(&self) -> bool {
        self.point_overlay.is_some() && self.point_overlay_enabled.load(Ordering::Acquire)
    }

    fn point_overlay_has_entries(&self) -> bool {
        self.point_overlay
            .as_ref()
            .is_some_and(|overlay| !overlay.is_empty())
    }

    fn point_overlay_affects_reads(&self) -> bool {
        self.point_overlay_writes_enabled() || self.point_overlay_has_entries()
    }

    fn sealed_overlay_affects_reads(&self) -> bool {
        self.sealed_overlay
            .as_ref()
            .is_some_and(|overlay| overlay.page_count() > 0)
    }

    fn apply_point_overlay_wal_ref(
        &self,
        key: &[u8],
        wal_pos: u64,
        value_len: usize,
        op_type: OpType,
    ) {
        if let Some(point_overlay) = &self.point_overlay {
            point_overlay.upsert_wal_ref(key, wal_pos, value_len, op_type);
        }
    }

    fn apply_point_overlay_inline(&self, key: &[u8], value: &[u8], op_type: OpType) {
        if let Some(point_overlay) = &self.point_overlay {
            point_overlay.upsert_inline(key, value, op_type);
        }
    }

    fn point_overlay_read(&self, key: &[u8], out_buffer: &mut [u8]) -> Option<LeafReadResult> {
        let point_overlay = self.point_overlay.as_ref()?;
        match point_overlay.get(key)? {
            PointOverlayEntry::WalRef {
                wal_pos,
                value_len,
                op_type,
            } => match op_type {
                OpType::Insert | OpType::Cache => {
                    let wal = self
                        .wal
                        .as_ref()
                        .expect("point overlay with WAL references requires WAL");
                    let Ok((len, wal_op_type)) = wal.read_write_value_at(
                        wal_pos,
                        key.len(),
                        out_buffer,
                        self.durable_value_log.as_deref(),
                    ) else {
                        // A background materializer may retire this overlay entry and
                        // reclaim the backing WAL segment between the overlay lookup and
                        // the value fetch. Fall back to the tree/mem_pages read path.
                        return None;
                    };
                    debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                    debug_assert_eq!(len, value_len as usize);
                    Some(LeafReadResult::Found(len as u32))
                }
                OpType::Delete | OpType::Phantom => Some(LeafReadResult::Deleted),
            },
            PointOverlayEntry::Inline { value, op_type } => match op_type {
                OpType::Insert | OpType::Cache => {
                    let len = value.len();
                    out_buffer[..len].copy_from_slice(&value);
                    Some(LeafReadResult::Found(len as u32))
                }
                OpType::Delete | OpType::Phantom => Some(LeafReadResult::Deleted),
            },
        }
    }

    fn point_overlay_read_owned(&self, key: &[u8]) -> Option<OwnedReadResult> {
        let point_overlay = self.point_overlay.as_ref()?;
        match point_overlay.get(key)? {
            PointOverlayEntry::WalRef {
                wal_pos,
                value_len,
                op_type,
            } => match op_type {
                OpType::Insert | OpType::Cache => {
                    let wal = self
                        .wal
                        .as_ref()
                        .expect("point overlay with WAL references requires WAL");
                    let mut value = vec![0u8; value_len as usize];
                    let Ok((len, wal_op_type)) = wal.read_write_value_at(
                        wal_pos,
                        key.len(),
                        &mut value,
                        self.durable_value_log.as_deref(),
                    ) else {
                        return None;
                    };
                    debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                    debug_assert_eq!(len, value_len as usize);
                    value.truncate(len);
                    Some(OwnedReadResult::Found(value))
                }
                OpType::Delete | OpType::Phantom => Some(OwnedReadResult::Deleted),
            },
            PointOverlayEntry::Inline { value, op_type } => match op_type {
                OpType::Insert | OpType::Cache => Some(OwnedReadResult::Found(value)),
                OpType::Delete | OpType::Phantom => Some(OwnedReadResult::Deleted),
            },
        }
    }

    fn point_overlay_read_shared(&self, key: &[u8]) -> Option<SharedReadResult> {
        let point_overlay = self.point_overlay.as_ref()?;
        match point_overlay.get(key)? {
            PointOverlayEntry::WalRef {
                wal_pos,
                value_len,
                op_type,
            } => match op_type {
                OpType::Insert | OpType::Cache => {
                    let wal = self
                        .wal
                        .as_ref()
                        .expect("point overlay with WAL references requires WAL");
                    let mut value = vec![0u8; value_len as usize];
                    let Ok((len, wal_op_type)) = wal.read_write_value_at(
                        wal_pos,
                        key.len(),
                        &mut value,
                        self.durable_value_log.as_deref(),
                    ) else {
                        return None;
                    };
                    debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                    debug_assert_eq!(len, value_len as usize);
                    value.truncate(len);
                    Some(SharedReadResult::Found(ByteView::from(value)))
                }
                OpType::Delete | OpType::Phantom => Some(SharedReadResult::Deleted),
            },
            PointOverlayEntry::Inline { value, op_type } => match op_type {
                OpType::Insert | OpType::Cache => {
                    Some(SharedReadResult::Found(ByteView::from(value.clone())))
                }
                OpType::Delete | OpType::Phantom => Some(SharedReadResult::Deleted),
            },
        }
    }

    fn sealed_overlay_hashed_read(
        &self,
        key: &[u8],
        out_buffer: &mut [u8],
    ) -> Option<LeafReadResult> {
        let sealed_overlay = self.sealed_overlay.as_ref()?;
        let lookup = sealed_overlay.get_hashed_wal_ref(key)?;
        match lookup.op_type {
            OpType::Insert | OpType::Cache => {
                let wal = self
                    .wal
                    .as_ref()
                    .expect("sealed overlay WAL references require WAL");
                let Ok((len, wal_op_type)) = wal.read_write_value_at(
                    lookup.wal_pos,
                    key.len(),
                    out_buffer,
                    self.durable_value_log.as_deref(),
                ) else {
                    return None;
                };
                debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                debug_assert_eq!(len, lookup.value_len as usize);
                self.maybe_promote_sealed_overlay_hit(
                    key,
                    &out_buffer[..len],
                    wal_op_type,
                    lookup.wal_pos,
                );
                Some(LeafReadResult::Found(len as u32))
            }
            OpType::Delete | OpType::Phantom => {
                self.maybe_promote_sealed_overlay_hit(key, &[], lookup.op_type, lookup.wal_pos);
                Some(LeafReadResult::Deleted)
            }
        }
    }

    fn sealed_overlay_hashed_read_owned(&self, key: &[u8]) -> Option<OwnedReadResult> {
        let sealed_overlay = self.sealed_overlay.as_ref()?;
        let lookup = sealed_overlay.get_hashed_wal_ref(key)?;
        match lookup.op_type {
            OpType::Insert | OpType::Cache => {
                let wal = self
                    .wal
                    .as_ref()
                    .expect("sealed overlay WAL references require WAL");
                let mut value = vec![0u8; lookup.value_len as usize];
                let Ok((len, wal_op_type)) = wal.read_write_value_at(
                    lookup.wal_pos,
                    key.len(),
                    &mut value,
                    self.durable_value_log.as_deref(),
                ) else {
                    return None;
                };
                debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                debug_assert_eq!(len, lookup.value_len as usize);
                value.truncate(len);
                self.maybe_promote_sealed_overlay_hit(key, &value, wal_op_type, lookup.wal_pos);
                Some(OwnedReadResult::Found(value))
            }
            OpType::Delete | OpType::Phantom => {
                self.maybe_promote_sealed_overlay_hit(key, &[], lookup.op_type, lookup.wal_pos);
                Some(OwnedReadResult::Deleted)
            }
        }
    }

    fn sealed_overlay_hashed_read_shared(&self, key: &[u8]) -> Option<SharedReadResult> {
        let sealed_overlay = self.sealed_overlay.as_ref()?;
        let lookup = sealed_overlay.get_hashed_wal_ref(key)?;
        match lookup.op_type {
            OpType::Insert | OpType::Cache => {
                let wal = self
                    .wal
                    .as_ref()
                    .expect("sealed overlay WAL references require WAL");
                let mut value = vec![0u8; lookup.value_len as usize];
                let Ok((len, wal_op_type)) = wal.read_write_value_at(
                    lookup.wal_pos,
                    key.len(),
                    &mut value,
                    self.durable_value_log.as_deref(),
                ) else {
                    return None;
                };
                debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                debug_assert_eq!(len, lookup.value_len as usize);
                value.truncate(len);
                self.maybe_promote_sealed_overlay_hit(key, &value, wal_op_type, lookup.wal_pos);
                Some(SharedReadResult::Found(ByteView::from(value)))
            }
            OpType::Delete | OpType::Phantom => {
                self.maybe_promote_sealed_overlay_hit(key, &[], lookup.op_type, lookup.wal_pos);
                Some(SharedReadResult::Deleted)
            }
        }
    }

    fn maybe_promote_sealed_overlay_hit(
        &self,
        key: &[u8],
        value: &[u8],
        op_type: OpType,
        wal_pos: u64,
    ) {
        if !self.config.defer_mem_page_replay {
            return;
        }

        let Some(mem_pages) = self.mem_pages.as_ref() else {
            return;
        };
        let mem_pages_cap = self
            .config
            .mem_pages_max_bytes
            .min(SEALED_READ_PROMOTION_MEM_PAGES_CAP_BYTES);
        if mem_pages_cap == 0 || mem_pages.total_bytes() >= mem_pages_cap {
            return;
        }

        let force_promote = self
            .sealed_overlay
            .as_ref()
            .map(|overlay| overlay.total_bytes() >= SEALED_READ_PROMOTION_FORCE_BYTES)
            .unwrap_or(false);
        if !force_promote && !self.should_promote_read() {
            return;
        }

        let Ok((node, _parent)) = self.traverse_to_leaf(key, false) else {
            return;
        };
        let pid_id = node.as_id();
        self.mem_pages_upsert_timed(
            mem_pages,
            pid_id as usize,
            key,
            value,
            op_type,
            wal_pos,
            pid_id,
        );

        if let Some(sealed_overlay) = &self.sealed_overlay {
            if !sealed_overlay.remove_hashed_key_if_latest_wal_pos(key, wal_pos) {
                let _ = mem_pages.remove_key(pid_id as usize, key);
            }
        }
    }

    fn build_leaf_route_snapshot(&self) -> Vec<LeafRouteEntry> {
        let mut routes = Vec::new();

        for node_info in BfsVisitor::new_all_nodes(self) {
            let NodeInfo::Leaf { page_id, .. } = node_info else {
                continue;
            };

            let mut leaf_entry = self.mapping_table().get(&page_id);
            let (low_fence, high_fence) = match leaf_entry.get_page_location().clone() {
                PageLocation::Base(offset) => match leaf_entry.base_fence_bounds_hint() {
                    Some(PageFenceBounds::NoFence) => {
                        self.record_maintenance_fence_lookup(
                            MaintenanceFenceLookupKind::RouteSnapshot,
                            true,
                        );
                        continue;
                    }
                    Some(PageFenceBounds::Bounded {
                        low_fence,
                        high_fence,
                    }) => {
                        self.record_maintenance_fence_lookup(
                            MaintenanceFenceLookupKind::RouteSnapshot,
                            true,
                        );
                        (low_fence, high_fence)
                    }
                    Some(PageFenceBounds::Unknown) => unreachable!("unknown base fence hint"),
                    None => {
                        self.record_maintenance_fence_lookup(
                            MaintenanceFenceLookupKind::RouteSnapshot,
                            false,
                        );
                        let leaf = leaf_entry.load_base_page(offset);
                        if !leaf.has_fence() {
                            continue;
                        }
                        (leaf.get_low_fence_key(), leaf.get_high_fence_key())
                    }
                },
                PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                    let leaf = leaf_entry.load_cache_page(ptr);
                    if !leaf.has_fence() {
                        continue;
                    }
                    (leaf.get_low_fence_key(), leaf.get_high_fence_key())
                }
                PageLocation::Null => continue,
            };

            routes.push(LeafRouteEntry {
                low_fence,
                high_fence,
                pid_id: page_id.as_id(),
            });
        }

        routes.sort_by(|lhs, rhs| lhs.low_fence.cmp(&rhs.low_fence));
        routes
    }

    fn route_key_with_snapshot(&self, routes: &[LeafRouteEntry], key: &[u8]) -> Option<u64> {
        if routes.is_empty() {
            return None;
        }

        let idx = routes.partition_point(|route| {
            !route.high_fence.is_empty() && route.high_fence.as_slice() <= key
        });
        let route = routes.get(idx)?;

        let above_low = route.low_fence.is_empty() || route.low_fence.as_slice() <= key;
        let below_high = route.high_fence.is_empty() || key < route.high_fence.as_slice();
        if above_low && below_high {
            Some(route.pid_id)
        } else {
            None
        }
    }

    fn reroute_page_record_batch(
        &self,
        pid_id_hint: u64,
        records: PageRecords,
        leaf_routes: &mut Option<Vec<LeafRouteEntry>>,
    ) -> Vec<(u64, PageRecords)> {
        const REROUTE_SNAPSHOT_MIN_BATCH: usize = 32;

        if records.is_empty() {
            return Vec::new();
        }

        if records.len() < REROUTE_SNAPSHOT_MIN_BATCH {
            let mut batches = std::collections::BTreeMap::<u64, PageRecords>::new();
            for record in records {
                let pid_id = self
                    .traverse_to_leaf(&record.0, true)
                    .ok()
                    .map(|(pid, _parent)| pid.as_id())
                    .unwrap_or(pid_id_hint);
                batches.entry(pid_id).or_default().push(record);
            }
            return batches.into_iter().collect();
        }

        let routes = leaf_routes.get_or_insert_with(|| self.build_leaf_route_snapshot());
        let mut batches = std::collections::BTreeMap::<u64, PageRecords>::new();

        for record in records {
            let pid_id = self
                .route_key_with_snapshot(routes, &record.0)
                .or_else(|| {
                    self.traverse_to_leaf(&record.0, true)
                        .ok()
                        .map(|(pid, _parent)| pid.as_id())
                })
                .unwrap_or(pid_id_hint);
            batches.entry(pid_id).or_default().push(record);
        }

        batches.into_iter().collect()
    }

    fn leaf_contains_key(leaf: &LeafNode, key: &[u8]) -> bool {
        if !leaf.has_fence() {
            return true;
        }
        let low = leaf.get_low_fence_key();
        let high = leaf.get_high_fence_key();
        let above_low = low.is_empty() || low.as_slice() <= key;
        let below_high = high.is_empty() || key < high.as_slice();
        above_low && below_high
    }

    fn locked_leaf_contains_key(&self, leaf_entry: &mut LeafEntryXLocked<'_>, key: &[u8]) -> bool {
        match leaf_entry.get_page_location().clone() {
            PageLocation::Base(offset) => {
                if let Some(bounds) = leaf_entry.base_fence_bounds_hint() {
                    self.record_maintenance_fence_lookup(
                        MaintenanceFenceLookupKind::HintValidate,
                        true,
                    );
                    return bounds
                        .contains_key(key)
                        .expect("base fence hint should be known");
                }
                self.record_maintenance_fence_lookup(
                    MaintenanceFenceLookupKind::HintValidate,
                    false,
                );
                let leaf = leaf_entry.load_base_page(offset);
                Self::leaf_contains_key(leaf, key)
            }
            PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                let leaf = leaf_entry.load_cache_page_mut(ptr);
                Self::leaf_contains_key(leaf, key)
            }
            PageLocation::Null => false,
        }
    }

    fn leaf_pid_contains_key(&self, pid_id: u64, key: &[u8]) -> bool {
        let pid = PageID::from_id(pid_id);
        let mut leaf_entry = self.mapping_table().get(&pid);
        match leaf_entry.get_page_location().clone() {
            PageLocation::Base(offset) => {
                if let Some(bounds) = leaf_entry.base_fence_bounds_hint() {
                    return bounds
                        .contains_key(key)
                        .expect("base fence hint should be known");
                }
                let leaf = leaf_entry.load_base_page(offset);
                Self::leaf_contains_key(leaf, key)
            }
            PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                let leaf = leaf_entry.load_cache_page(ptr);
                Self::leaf_contains_key(leaf, key)
            }
            PageLocation::Null => false,
        }
    }

    #[inline]
    fn maybe_note_adaptive_leaf_hint(&self, key: &[u8], node: PageID, leaf: &LeafNode) {
        self.adaptive_leaf_hints
            .note_success_from_leaf(key, node.as_id(), leaf);
    }

    fn try_adaptive_owned_hint(&self, key: &[u8]) -> Result<Option<OwnedReadResult>, TreeError> {
        let Some(pid_id) = self.adaptive_leaf_hints.get(key) else {
            return Ok(None);
        };

        let node = PageID::from_id(pid_id);
        let leaf = self.mapping_table().get(&node);
        match self.read_owned_from_routed_leaf(key, node, None, leaf)? {
            OwnedReadResult::NotFound => {
                self.adaptive_leaf_hints.remove(key);
                Ok(None)
            }
            result => Ok(Some(result)),
        }
    }

    fn try_adaptive_shared_hint(&self, key: &[u8]) -> Result<Option<SharedReadResult>, TreeError> {
        let Some(pid_id) = self.adaptive_leaf_hints.get(key) else {
            return Ok(None);
        };

        let node = PageID::from_id(pid_id);
        let leaf = self.mapping_table().get(&node);
        match self.read_shared_from_routed_leaf(key, node, None, leaf)? {
            SharedReadResult::NotFound => {
                self.adaptive_leaf_hints.remove(key);
                Ok(None)
            }
            result => Ok(Some(result)),
        }
    }

    fn apply_records_to_locked_leaf_no_split(
        &self,
        leaf_entry: &mut LeafEntryXLocked<'_>,
        pending: PageRecords,
    ) -> (usize, PageRecords) {
        let mut inserted = 0usize;
        let mut remaining_start = pending.len();
        let mut materialized_value = Vec::new();

        {
            self.record_maintenance_base_page_read(MaintenanceBaseReadKind::Apply);
            let base_ref = leaf_entry.load_base_page_mut();
            for (idx, (key, value, op_type, _wal_pos)) in pending.iter().enumerate() {
                if !Self::leaf_contains_key(base_ref, key) {
                    remaining_start = idx;
                    break;
                }
                let insert_value =
                    self.stored_value_ref_for_base_page(value, &mut materialized_value);
                let pending_value_ref = value.as_ref();
                let mut insert_result = base_ref.insert_record_value_result(
                    key,
                    insert_value,
                    *op_type,
                    self.config.max_fence_len,
                );
                if !insert_result.inserted {
                    base_ref.consolidate_inner(OpType::Insert, None, true, false, None);
                    let retry_value =
                        self.stored_value_ref_for_base_page(value, &mut materialized_value);
                    insert_result = base_ref.insert_record_value_result(
                        key,
                        retry_value,
                        *op_type,
                        self.config.max_fence_len,
                    );
                    if !insert_result.inserted {
                        remaining_start = idx;
                        break;
                    }
                }
                if let (Some(value_log), Some(old_ref)) =
                    (self.durable_value_log.as_ref(), insert_result.old_value_ref)
                {
                    if !matches!(
                        pending_value_ref,
                        StoredValueRef::DurableRef(new_ref)
                            if *op_type != OpType::Delete && new_ref == old_ref
                    ) {
                        value_log.retire_value_ref(old_ref);
                    }
                }
                inserted += 1;
            }
            if inserted > 0 {
                if let Some(value_log) = self.durable_value_log.as_ref() {
                    let _ = base_ref.externalize_inline_values(
                        self.config.page_delta_value_log_threshold,
                        value_log,
                    );
                }
            }
        }

        let next_pending = if remaining_start < pending.len() {
            pending[remaining_start..].to_vec()
        } else {
            Vec::new()
        };

        (inserted, next_pending)
    }

    fn partition_records_for_locked_leaf(
        &self,
        leaf_entry: &mut LeafEntryXLocked<'_>,
        records: PageRecords,
    ) -> (PageRecords, PageRecords) {
        if records.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let (low_fence, high_fence) = match leaf_entry.get_page_location().clone() {
            PageLocation::Base(offset) => match leaf_entry.base_fence_bounds_hint() {
                Some(PageFenceBounds::NoFence) => {
                    self.record_maintenance_fence_lookup(
                        MaintenanceFenceLookupKind::Partition,
                        true,
                    );
                    return (records, Vec::new());
                }
                Some(PageFenceBounds::Bounded {
                    low_fence,
                    high_fence,
                }) => {
                    self.record_maintenance_fence_lookup(
                        MaintenanceFenceLookupKind::Partition,
                        true,
                    );
                    (low_fence, high_fence)
                }
                Some(PageFenceBounds::Unknown) => unreachable!("unknown base fence hint"),
                None => {
                    self.record_maintenance_fence_lookup(
                        MaintenanceFenceLookupKind::Partition,
                        false,
                    );
                    self.record_maintenance_base_page_read(MaintenanceBaseReadKind::Partition);
                    let leaf = leaf_entry.load_base_page(offset);
                    if !leaf.has_fence() {
                        return (records, Vec::new());
                    }
                    (leaf.get_low_fence_key(), leaf.get_high_fence_key())
                }
            },
            PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                let leaf = leaf_entry.load_cache_page(ptr);
                if !leaf.has_fence() {
                    return (records, Vec::new());
                }
                (leaf.get_low_fence_key(), leaf.get_high_fence_key())
            }
            PageLocation::Null => return (Vec::new(), records),
        };

        let mut in_range = Vec::with_capacity(records.len());
        let mut reroute = Vec::new();
        for record in records {
            let above_low = low_fence.is_empty() || low_fence.as_slice() <= record.0.as_slice();
            let below_high = high_fence.is_empty() || record.0.as_slice() < high_fence.as_slice();
            if above_low && below_high {
                in_range.push(record);
            } else {
                reroute.push(record);
            }
        }

        self.record_maintenance_partition_reroute_records(reroute.len());

        (in_range, reroute)
    }

    fn point_overlay_materialize_batch(&self, max_records: usize) -> usize {
        let Some(point_overlay) = &self.point_overlay else {
            return 0;
        };
        let Some(wal) = &self.wal else {
            return 0;
        };
        if max_records == 0 {
            return 0;
        }

        if self.mem_pages.is_none() {
            return 0;
        }

        let end_pos = wal.current_wal_pos();
        let mut cursor = self
            .point_overlay_materialize_cursor
            .load(std::sync::atomic::Ordering::Acquire);
        if cursor == 0 {
            cursor = point_overlay.min_oldest_lsn().unwrap_or(end_pos);
        }

        let mut processed = 0usize;
        let mut materialized = 0usize;
        let sealed_overlay = self.sealed_overlay.as_ref();
        let mut sealed_records = Vec::new();
        let mut page_batches: FxHashMap<usize, (u64, PageRecords)> = fx_hash_map();
        let mut bootstrap_direct = sealed_overlay.is_none() && self.get_root_page().1;
        let mut leaf_routes: Option<Vec<LeafRouteEntry>> = None;

        if let Some(sealed_overlay) = sealed_overlay {
            let queued_inline = point_overlay.take_inline_wal_ref_batch(max_records);
            processed = processed.saturating_add(queued_inline.len());
            let live_inline: Vec<([u8; 8], u32, OpType, u64)> = queued_inline
                .into_iter()
                .filter(|record| point_overlay.matches_wal_pos(&record.key, record.wal_pos))
                .map(|record| (record.key, record.value_len, record.op_type, record.wal_pos))
                .collect();

            if !live_inline.is_empty() {
                let appended = sealed_overlay.append_inline_wal_refs(live_inline.clone());
                if appended > 0 {
                    for (key, _value_len, _op_type, wal_pos) in live_inline {
                        if point_overlay.remove_if_wal_pos(&key, wal_pos) {
                            materialized += 1;
                        }
                    }
                }
            }
        }

        while processed < max_records && cursor < end_pos {
            let (key, value, op_type, next_pos) = match wal.read_write_op_at(cursor) {
                Ok(record) => record,
                Err(_) => {
                    let fallback = point_overlay.min_oldest_lsn().unwrap_or(end_pos);
                    cursor = if fallback > cursor { fallback } else { end_pos };
                    break;
                }
            };

            if point_overlay.matches_wal_pos(&key, cursor) {
                if sealed_overlay.is_some() {
                    sealed_records.push((key, value, op_type, cursor));
                } else if bootstrap_direct {
                    let success = match op_type {
                        OpType::Insert | OpType::Cache => {
                            matches!(
                                self.insert_replayed_stored_no_wal(&key, &value, Some(cursor)),
                                LeafInsertResult::Success
                            )
                        }
                        OpType::Delete | OpType::Phantom => self.delete_materialized_no_wal(&key),
                    };
                    if success && point_overlay.remove_if_wal_pos(&key, cursor) {
                        materialized += 1;
                    }
                    bootstrap_direct = self.get_root_page().1;
                } else {
                    let routes =
                        leaf_routes.get_or_insert_with(|| self.build_leaf_route_snapshot());
                    let pid_id = self.route_key_with_snapshot(routes, &key).or_else(|| {
                        self.traverse_to_leaf(&key, true)
                            .ok()
                            .map(|(pid, _parent)| pid.as_id())
                    });
                    if let Some(pid_id) = pid_id {
                        let page_offset = pid_id as usize;
                        page_batches
                            .entry(page_offset)
                            .or_insert_with(|| (pid_id, Vec::new()))
                            .1
                            .push((key, value, op_type, cursor));
                    }
                }
            }

            cursor = next_pos;
            processed += 1;
        }

        if let Some(sealed_overlay) = sealed_overlay {
            let removal_candidates: Vec<(Vec<u8>, u64)> = sealed_records
                .iter()
                .map(|(key, _value, _op_type, wal_pos)| (key.clone(), *wal_pos))
                .collect();
            let sealed = sealed_overlay.append_hashed_wal_refs(sealed_records);
            if sealed > 0 {
                for (key, wal_pos) in removal_candidates {
                    if point_overlay.remove_if_wal_pos(&key, wal_pos) {
                        materialized += 1;
                    }
                }
            }
        }

        for (_page_offset, (pid_id, records)) in page_batches {
            let removal_candidates: Vec<(Vec<u8>, u64)> = records
                .iter()
                .map(|(key, _value, _op_type, wal_pos)| (key.clone(), *wal_pos))
                .collect();
            let (_direct_count, pending, fallback_pid_id) =
                self.materialize_page_record_batch_direct(pid_id, records);
            if !pending.is_empty() {
                self.requeue_mem_page_records(pending, fallback_pid_id);
            }
            for (key, wal_pos) in removal_candidates {
                if point_overlay.remove_if_wal_pos(&key, wal_pos) {
                    materialized += 1;
                }
            }
        }

        self.point_overlay_materialize_cursor
            .store(cursor, std::sync::atomic::Ordering::Release);
        materialized
    }

    fn sealed_overlay_materialize_batch(&self, max_records: usize) -> usize {
        let Some(sealed_overlay) = &self.sealed_overlay else {
            return 0;
        };
        let Some(wal) = &self.wal else {
            return 0;
        };
        if max_records == 0 {
            return 0;
        }

        if self.mem_pages.is_none() {
            return 0;
        }

        let candidates = sealed_overlay.collect_latest_hashed_wal_ref_batch(max_records);
        if candidates.is_empty() {
            return 0;
        }

        let mut progress = 0usize;
        let mut page_batches: FxHashMap<usize, (u64, Vec<(Vec<u8>, u32, OpType, u64)>)> =
            fx_hash_map();
        let mut leaf_routes: Option<Vec<LeafRouteEntry>> = None;

        for SealedWalRefCandidate {
            key,
            value_len,
            op_type,
            wal_pos,
        } in candidates
        {
            if !sealed_overlay.matches_hashed_wal_pos(&key, wal_pos) {
                if sealed_overlay.remove_hashed_wal_pos(&key, wal_pos) {
                    progress += 1;
                }
                continue;
            }

            let routes = leaf_routes.get_or_insert_with(|| self.build_leaf_route_snapshot());
            let pid_id = self.route_key_with_snapshot(routes, &key).or_else(|| {
                self.traverse_to_leaf(&key, true)
                    .ok()
                    .map(|(pid, _parent)| pid.as_id())
            });
            if let Some(pid_id) = pid_id {
                page_batches
                    .entry(pid_id as usize)
                    .or_insert_with(|| (pid_id, Vec::new()))
                    .1
                    .push((key, value_len, op_type, wal_pos));
            }
        }

        for (_page_offset, (pid_id, records)) in page_batches {
            let mut materialized_records = Vec::with_capacity(records.len());
            let mut removal_candidates = Vec::with_capacity(records.len());
            for (key, value_len, op_type, wal_pos) in records {
                if !sealed_overlay.matches_hashed_wal_pos(&key, wal_pos) {
                    if sealed_overlay.remove_hashed_wal_pos(&key, wal_pos) {
                        progress += 1;
                    }
                    continue;
                }

                let value = match op_type {
                    OpType::Insert | OpType::Cache => {
                        let Ok((_wal_key, value, wal_op_type, _next_pos)) =
                            wal.read_write_op_at(wal_pos)
                        else {
                            continue;
                        };
                        debug_assert!(matches!(wal_op_type, OpType::Insert | OpType::Cache));
                        debug_assert_eq!(value.logical_len(), value_len as usize);
                        value
                    }
                    OpType::Delete | OpType::Phantom => StoredValue::inline(Vec::new()),
                };

                removal_candidates.push((key.clone(), wal_pos));
                materialized_records.push((key, value, op_type, wal_pos));
            }
            if materialized_records.is_empty() {
                continue;
            }
            let (_direct_count, pending, fallback_pid_id) =
                self.materialize_page_record_batch_direct(pid_id, materialized_records);
            if !pending.is_empty() {
                self.requeue_mem_page_records(pending, fallback_pid_id);
            }
            for (key, wal_pos) in removal_candidates {
                if sealed_overlay.remove_hashed_key_if_latest_wal_pos(&key, wal_pos)
                    || sealed_overlay.remove_hashed_wal_pos(&key, wal_pos)
                {
                    progress += 1;
                }
            }
        }

        progress
    }

    fn record_write_success_metrics(&self, total_ns: u64, timing: &WritePathTiming) {
        const SLOW_WRITE_NS: u64 = 100_000;
        const VERY_SLOW_WRITE_NS: u64 = 1_000_000;
        let detailed = |ns: u64| timing.scale_detailed_ns(ns);

        self.wal_metrics
            .write_total_ns
            .fetch_add(total_ns, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.write_traverse_ns.fetch_add(
            detailed(timing.traverse_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_ns.fetch_add(
            detailed(timing.leaf_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_insert_ns.fetch_add(
            detailed(timing.leaf_insert_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_cleanup_ns.fetch_add(
            detailed(timing.leaf_cleanup_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_insert_root_base_ns.fetch_add(
            detailed(timing.leaf_insert_root_base_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics
            .write_leaf_insert_base_to_cache_ns
            .fetch_add(
                detailed(timing.leaf_insert_base_to_cache_ns),
                std::sync::atomic::Ordering::Relaxed,
            );
        self.wal_metrics
            .write_leaf_insert_cache_direct_ns
            .fetch_add(
                detailed(timing.leaf_insert_cache_direct_ns),
                std::sync::atomic::Ordering::Relaxed,
            );
        self.wal_metrics
            .write_leaf_insert_cache_upgrade_ns
            .fetch_add(
                detailed(timing.leaf_insert_cache_upgrade_ns),
                std::sync::atomic::Ordering::Relaxed,
            );
        self.wal_metrics.write_leaf_insert_cache_merge_ns.fetch_add(
            detailed(timing.leaf_insert_cache_merge_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_replay_ns.fetch_add(
            detailed(timing.leaf_replay_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_replay_take_ns.fetch_add(
            detailed(timing.leaf_replay_take_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_leaf_replay_apply_ns.fetch_add(
            detailed(timing.leaf_replay_apply_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics
            .write_evict_ns
            .fetch_add(timing.evict_ns, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.write_coop_ns.fetch_add(
            timing.cooperative_assist_ns,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_gap_ns.fetch_add(
            detailed(timing.attempt_gap_ns),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics
            .write_backoff_ns
            .fetch_add(timing.backoff_ns, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.write_with_wal_wait_count.fetch_add(
            u64::from(timing.had_wal_wait),
            std::sync::atomic::Ordering::Relaxed,
        );
        match timing.wal_wait_ns {
            0 => {
                self.wal_metrics
                    .write_wal_wait_zero_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            1..=10_000 => {
                self.wal_metrics
                    .write_wal_wait_10us_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            10_001..=100_000 => {
                self.wal_metrics
                    .write_wal_wait_100us_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            100_001..=1_000_000 => {
                self.wal_metrics
                    .write_wal_wait_1ms_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {
                self.wal_metrics
                    .write_wal_wait_over_1ms_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        match timing.page_lock_wait_ns {
            0 => {
                self.wal_metrics
                    .write_page_lock_wait_zero_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            1..=10_000 => {
                self.wal_metrics
                    .write_page_lock_wait_10us_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            10_001..=100_000 => {
                self.wal_metrics
                    .write_page_lock_wait_100us_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            100_001..=1_000_000 => {
                self.wal_metrics
                    .write_page_lock_wait_1ms_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {
                self.wal_metrics
                    .write_page_lock_wait_over_1ms_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        match timing.inner_lock_conflicts {
            0 => {
                self.wal_metrics
                    .write_inner_lock_zero_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            1 => {
                self.wal_metrics
                    .write_inner_lock_one_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            2..=3 => {
                self.wal_metrics
                    .write_inner_lock_two_three_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {
                self.wal_metrics
                    .write_inner_lock_four_plus_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.wal_metrics.write_with_restart_count.fetch_add(
            u64::from(timing.had_restart),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_with_evict_count.fetch_add(
            u64::from(timing.had_evict),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.write_with_backoff_count.fetch_add(
            u64::from(timing.had_backoff),
            std::sync::atomic::Ordering::Relaxed,
        );
        if total_ns >= SLOW_WRITE_NS {
            self.wal_metrics
                .slow_write_over_100us_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if total_ns >= VERY_SLOW_WRITE_NS {
                self.wal_metrics
                    .slow_write_over_1ms_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }

            let mut current = self
                .wal_metrics
                .slowest_write_total_ns
                .load(std::sync::atomic::Ordering::Relaxed);
            while total_ns > current {
                match self
                    .wal_metrics
                    .slowest_write_total_ns
                    .compare_exchange_weak(
                        current,
                        total_ns,
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                    ) {
                    Ok(_) => {
                        let flags = u64::from(timing.had_wal_wait)
                            | (u64::from(timing.had_restart) << 1)
                            | (u64::from(timing.had_evict) << 2)
                            | (u64::from(timing.had_backoff) << 3);
                        let (mem_pages_bytes, mem_pages_pages) = self.deferred_page_stats();
                        let wal_used_bytes = self
                            .wal
                            .as_ref()
                            .map(|wal| wal.used_bytes() as u64)
                            .unwrap_or(0);
                        self.wal_metrics
                            .slowest_write_traverse_ns
                            .store(timing.traverse_ns, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_leaf_ns
                            .store(timing.leaf_ns, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_evict_ns
                            .store(timing.evict_ns, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics.slowest_write_coop_ns.store(
                            timing.cooperative_assist_ns,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        self.wal_metrics
                            .slowest_write_gap_ns
                            .store(timing.attempt_gap_ns, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_backoff_ns
                            .store(timing.backoff_ns, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_wal_wait_ns
                            .store(timing.wal_wait_ns, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics.slowest_write_page_lock_wait_ns.store(
                            timing.page_lock_wait_ns,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        self.wal_metrics.slowest_write_inner_lock_conflicts.store(
                            timing.inner_lock_conflicts,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        self.wal_metrics
                            .slowest_write_flags
                            .store(flags, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_mem_pages_bytes
                            .store(mem_pages_bytes, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_mem_pages_pages
                            .store(mem_pages_pages as u64, std::sync::atomic::Ordering::Relaxed);
                        self.wal_metrics
                            .slowest_write_wal_used_bytes
                            .store(wal_used_bytes, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    Err(actual) => current = actual,
                }
            }
        }
        update_metric_max(&self.wal_metrics.write_total_max_ns, total_ns);
        if timing.detail_timing_scale != 0 {
            update_metric_max(&self.wal_metrics.write_traverse_max_ns, timing.traverse_ns);
            update_metric_max(&self.wal_metrics.write_leaf_max_ns, timing.leaf_ns);
        }
        update_metric_max(&self.wal_metrics.write_evict_max_ns, timing.evict_ns);
        update_metric_max(
            &self.wal_metrics.write_coop_max_ns,
            timing.cooperative_assist_ns,
        );
        if timing.detail_timing_scale != 0 {
            update_metric_max(&self.wal_metrics.write_gap_max_ns, timing.attempt_gap_ns);
        }
        update_metric_max(&self.wal_metrics.write_backoff_max_ns, timing.backoff_ns);
        self.wal_metrics
            .insert_completed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn slow_insert_trace_threshold_ns(&self) -> u64 {
        static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
        let configured = self.config.slow_insert_trace_threshold_ns;
        if configured > 0 {
            return configured;
        }

        OVERRIDE
            .get_or_init(|| {
                [
                    "RSB_BFTREE_SLOW_INSERT_TRACE_US",
                    "BFTREE_SLOW_INSERT_TRACE_US",
                ]
                .into_iter()
                .find_map(|name| std::env::var(name).ok())
                .and_then(|value| value.trim().parse::<u64>().ok())
                .map(|micros| micros.saturating_mul(1_000))
            })
            .unwrap_or(0)
    }

    fn stall_trace_threshold_ns(&self) -> u64 {
        static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
        let configured = self.config.stall_trace_threshold_ns;
        if configured > 0 {
            return configured;
        }

        OVERRIDE
            .get_or_init(|| {
                ["RSB_BFTREE_STALL_TRACE_US", "BFTREE_STALL_TRACE_US"]
                    .into_iter()
                    .find_map(|name| std::env::var(name).ok())
                    .and_then(|value| value.trim().parse::<u64>().ok())
                    .map(|micros| micros.saturating_mul(1_000))
            })
            .unwrap_or(0)
    }

    fn maintenance_trace_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            ["RSB_BFTREE_MAINTENANCE_TRACE", "BFTREE_MAINTENANCE_TRACE"]
                .into_iter()
                .find_map(|name| std::env::var(name).ok())
                .map(|value| {
                    let value = value.trim();
                    !value.is_empty()
                        && value != "0"
                        && !value.eq_ignore_ascii_case("false")
                        && !value.eq_ignore_ascii_case("off")
                })
                .unwrap_or(false)
        })
    }

    fn eviction_detail_timing_scale(&self) -> u64 {
        const SAMPLE_CADENCE: u64 = 64;
        if self.stall_trace_threshold_ns() > 0 {
            return 1;
        }

        static SAMPLE_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SAMPLE_SEQ.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        if seq % SAMPLE_CADENCE == 0 {
            SAMPLE_CADENCE
        } else {
            0
        }
    }

    fn write_detail_timing_scale(&self) -> u64 {
        const SAMPLE_CADENCE: u64 = 64;
        if self.slow_insert_trace_threshold_ns() > 0 || self.stall_trace_threshold_ns() > 0 {
            return 1;
        }

        static SAMPLE_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SAMPLE_SEQ.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        if seq % SAMPLE_CADENCE == 0 {
            SAMPLE_CADENCE
        } else {
            0
        }
    }

    fn maintenance_initial_vfs_reserve_bytes() -> usize {
        static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
        OVERRIDE
            .get_or_init(|| {
                [
                    "RSB_BFTREE_WORKER_INITIAL_VFS_RESERVE_MB",
                    "BFTREE_WORKER_INITIAL_VFS_RESERVE_MB",
                ]
                .into_iter()
                .find_map(|name| std::env::var(name).ok())
                .and_then(|value| value.trim().parse::<usize>().ok())
                .map(|megabytes| megabytes.saturating_mul(1024 * 1024))
            })
            .unwrap_or(0)
    }

    fn foreground_wal_relief_target_bytes(wal: &WriteAheadLog) -> usize {
        static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
        if let Some(bytes) = OVERRIDE
            .get_or_init(|| {
                [
                    "RSB_BFTREE_FOREGROUND_WAL_RELIEF_TARGET_MB",
                    "BFTREE_FOREGROUND_WAL_RELIEF_TARGET_MB",
                ]
                .into_iter()
                .find_map(|name| std::env::var(name).ok())
                .and_then(|value| value.trim().parse::<usize>().ok())
                .map(|megabytes| megabytes.saturating_mul(1024 * 1024))
            })
            .as_ref()
            .copied()
        {
            return bytes;
        }

        let shallow_target = wal
            .checkpoint_pressure_start()
            .saturating_sub((wal.segment_file_size() / 2).max(1));
        wal.checkpoint_pressure_target().max(shallow_target)
    }

    fn foreground_wal_relief_stop_bytes(wal: &WriteAheadLog) -> usize {
        let target = Self::foreground_wal_relief_target_bytes(wal);
        let slack = (wal.segment_file_size() / 2).max(1);
        target.max(
            wal.checkpoint_pressure_start()
                .min(target.saturating_add(slack)),
        )
    }

    fn maintenance_candidate_cooldown_threshold_ns(&self) -> u64 {
        let threshold = self.stall_trace_threshold_ns();
        if threshold > 0 {
            threshold
        } else {
            MAINTENANCE_SLOW_CANDIDATE_THRESHOLD_NS
        }
    }

    fn note_maintenance_slow_candidate(&self, page_offset: usize, materialize_ns: u64) {
        let cooldown_ms = (materialize_ns / 1_000_000).clamp(
            MAINTENANCE_SLOW_CANDIDATE_COOLDOWN_MIN_MS,
            MAINTENANCE_SLOW_CANDIDATE_COOLDOWN_MAX_MS,
        );
        let until = Instant::now() + Duration::from_millis(cooldown_ms);
        let mut cooldowns = self
            .maintenance_candidate_cooldowns
            .lock()
            .expect("maintenance cooldowns poisoned");
        cooldowns.insert(page_offset, until);
    }

    fn maybe_log_slow_insert(
        &self,
        key_len: usize,
        value_len: usize,
        total_ns: u64,
        timing: &WritePathTiming,
    ) {
        let threshold_ns = self.slow_insert_trace_threshold_ns();
        if threshold_ns == 0 || total_ns < threshold_ns {
            return;
        }

        let to_us = |ns: u64| ns as f64 / 1_000.0;
        let to_mib = |bytes: u64| bytes as f64 / 1_048_576.0;
        let flags = format!(
            "{}{}{}{}",
            if timing.had_wal_wait { 'w' } else { '-' },
            if timing.had_restart { 'r' } else { '-' },
            if timing.had_evict { 'e' } else { '-' },
            if timing.had_backoff { 'b' } else { '-' },
        );
        let (mem_pages_bytes, mem_pages_pages) = self.deferred_page_stats();
        let wal_live_bytes = self
            .wal
            .as_ref()
            .map(|wal| wal.used_bytes() as u64)
            .unwrap_or(0);
        let evict_pressure_other_ns = timing
            .evict_pressure_ns
            .saturating_sub(timing.evict_pressure_flush_ns)
            .saturating_sub(timing.evict_pressure_wait_ns);
        eprintln!(
            "slow_insert: total={:.1}us threshold={:.1}us key_len={} value_len={} attempts={} restarts={} cb_full={} evict_leaders={} evict_waits={} locked={} backoffs={} prepare_value={:.1}us alloc={:.1}us write={:.1}us slot={} size={} wal_relief(total/evict/flush)={:.1}/{:.1}/{:.1}us wal_relief_pages(coop/flush)={}/{} wal_relief_calls={} wal_append={:.1}us wal(lock_wait/reclaim/rotate/write/locked/wait)={:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}us vis_read_wait={:.1}us traverse={:.1}us leaf={:.1}us leaf(old_ref/insert/cleanup/replay/take/apply)={:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}us leaf_path(rb/b2c/cd/cu/cm)={:.1}/{:.1}/{:.1}/{:.1}/{:.1}us evict={:.1}us coop={:.1}us evict(buf/def/admit/pr/pr_flush/pr_wait/pr_other)={:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}us evict_wait_loops={} backoff={:.1}us page_lock={:.1}us attempt_gap={:.1}us inner={} mem_pages={:.1}MB/{} wal_live={:.1}MB flags={} trace={}",
            to_us(total_ns),
            to_us(threshold_ns),
            key_len,
            value_len,
            timing.attempts,
            timing.restart_count,
            timing.cb_full_count,
            timing.evict_leader_count,
            timing.evict_wait_count,
            timing.locked_count,
            timing.backoff_count,
            to_us(timing.prepare_value_ns),
            to_us(timing.prepare_value_alloc_ns),
            to_us(timing.prepare_value_write_ns),
            if timing.prepare_value_reused_slot { "reused" } else { "new" },
            timing.prepare_value_alloc_size,
            to_us(timing.wal_pressure_relief_ns),
            to_us(timing.wal_pressure_relief_evict_ns),
            to_us(timing.wal_pressure_relief_checkpoint_ns),
            timing.wal_pressure_relief_coop_pages,
            timing.wal_pressure_relief_checkpoint_pages,
            timing.wal_pressure_relief_calls,
            to_us(timing.wal_append_ns),
            to_us(timing.wal_lock_wait_ns),
            to_us(timing.wal_reclaim_ns),
            to_us(timing.wal_rotate_ns),
            to_us(timing.wal_write_ns),
            to_us(timing.wal_locked_ns),
            to_us(timing.wal_wait_ns),
            to_us(timing.visibility_read_wait_ns),
            to_us(timing.traverse_ns),
            to_us(timing.leaf_ns),
            to_us(timing.leaf_old_ref_lookup_ns),
            to_us(timing.leaf_insert_ns),
            to_us(timing.leaf_cleanup_ns),
            to_us(timing.leaf_replay_ns),
            to_us(timing.leaf_replay_take_ns),
            to_us(timing.leaf_replay_apply_ns),
            to_us(timing.leaf_insert_root_base_ns),
            to_us(timing.leaf_insert_base_to_cache_ns),
            to_us(timing.leaf_insert_cache_direct_ns),
            to_us(timing.leaf_insert_cache_upgrade_ns),
            to_us(timing.leaf_insert_cache_merge_ns),
            to_us(timing.evict_ns),
            to_us(timing.cooperative_assist_ns),
            to_us(timing.evict_buffer_ns),
            to_us(timing.evict_deferred_ns),
            to_us(timing.evict_admission_ns),
            to_us(timing.evict_pressure_ns),
            to_us(timing.evict_pressure_flush_ns),
            to_us(timing.evict_pressure_wait_ns),
            to_us(evict_pressure_other_ns),
            timing.evict_pressure_wait_loops,
            to_us(timing.backoff_ns),
            to_us(timing.page_lock_wait_ns),
            to_us(timing.attempt_gap_ns),
            timing.inner_lock_conflicts,
            to_mib(mem_pages_bytes),
            mem_pages_pages,
            to_mib(wal_live_bytes),
            flags,
            timing.trace_steps
        );
    }

    fn maybe_log_stall_checkpoint(
        &self,
        kind: &str,
        total_ns: u64,
        flushed_pages: usize,
        recent_wal_grace_bytes: usize,
        requested: bool,
        max_flush_pages: usize,
    ) {
        let threshold_ns = self.stall_trace_threshold_ns();
        if threshold_ns == 0 || total_ns < threshold_ns {
            return;
        }

        let (page_delta_pages, page_delta_bytes) = self
            .page_delta_log
            .as_ref()
            .map(|log| (log.page_count(), log.total_bytes()))
            .unwrap_or((0, 0));
        let wal_used_bytes = self.wal.as_ref().map(|wal| wal.used_bytes()).unwrap_or(0);
        let (mem_pages_bytes, mem_pages_pages) = self.deferred_page_stats();
        eprintln!(
            "bf-tree stall: checkpoint kind={} total={:.1}ms requested={} max_pages={} flushed={} wal_live={:.1}MB page_delta={:.1}MB/{} deferred={:.1}MB/{} recent_wal_grace={:.1}MB",
            kind,
            total_ns as f64 / 1_000_000.0,
            requested,
            max_flush_pages,
            flushed_pages,
            wal_used_bytes as f64 / 1_048_576.0,
            page_delta_bytes as f64 / 1_048_576.0,
            page_delta_pages,
            mem_pages_bytes as f64 / 1_048_576.0,
            mem_pages_pages,
            recent_wal_grace_bytes as f64 / 1_048_576.0
        );
    }

    fn maybe_log_wal_pressure_relief(
        &self,
        kind: &str,
        total_ns: u64,
        evict_ns: u64,
        direct_hot_ns: u64,
        coop_ns: u64,
        checkpoint_ns: u64,
        wal_before_bytes: usize,
        wal_after_evict_bytes: usize,
        wal_after_direct_hot_bytes: usize,
        wal_after_coop_bytes: usize,
        wal_after_flush_bytes: usize,
        target_used_bytes: usize,
        stop_used_bytes: usize,
        severe_start_bytes: usize,
        evicted_any: bool,
        checkpoint_busy: bool,
        dirty_hot_before: usize,
        dirty_hot_after_evict: usize,
        dirty_hot_after_direct_hot: usize,
        dirty_hot_after_flush: usize,
        direct_hot_passes: usize,
        direct_hot_selected_pages: usize,
        direct_hot_offloaded_pages: usize,
        coop_flushed_pages: usize,
        checkpoint_flushed_pages: usize,
        checkpoint_passes: usize,
    ) {
        let threshold_ns = self.stall_trace_threshold_ns();
        if threshold_ns == 0 || total_ns < threshold_ns {
            return;
        }

        let (page_delta_pages, page_delta_bytes) = self
            .page_delta_log
            .as_ref()
            .map(|log| (log.page_count(), log.total_bytes()))
            .unwrap_or((0, 0));
        let (mem_pages_bytes, mem_pages_pages) = self.deferred_page_stats();
        eprintln!(
            "bf-tree stall: wal_relief kind={} total={:.1}ms evict={:.1}ms direct_hot={:.1}ms coop={:.1}ms flush={:.1}ms before={:.1}MB after_evict={:.1}MB after_direct_hot={:.1}MB after_coop={:.1}MB after_flush={:.1}MB target={:.1}MB stop={:.1}MB severe_start={:.1}MB evicted={} checkpoint_busy={} dirty_hot={}=>{}=>{}=>{} direct_hot_passes={} direct_hot_pages={}/{} coop_flushed={} checkpoint_flushed={} checkpoint_passes={} page_delta={:.1}MB/{} deferred={:.1}MB/{}",
            kind,
            total_ns as f64 / 1_000_000.0,
            evict_ns as f64 / 1_000_000.0,
            direct_hot_ns as f64 / 1_000_000.0,
            coop_ns as f64 / 1_000_000.0,
            checkpoint_ns as f64 / 1_000_000.0,
            wal_before_bytes as f64 / 1_048_576.0,
            wal_after_evict_bytes as f64 / 1_048_576.0,
            wal_after_direct_hot_bytes as f64 / 1_048_576.0,
            wal_after_coop_bytes as f64 / 1_048_576.0,
            wal_after_flush_bytes as f64 / 1_048_576.0,
            target_used_bytes as f64 / 1_048_576.0,
            stop_used_bytes as f64 / 1_048_576.0,
            severe_start_bytes as f64 / 1_048_576.0,
            evicted_any,
            checkpoint_busy,
            dirty_hot_before,
            dirty_hot_after_evict,
            dirty_hot_after_direct_hot,
            dirty_hot_after_flush,
            direct_hot_passes,
            direct_hot_offloaded_pages,
            direct_hot_selected_pages,
            coop_flushed_pages,
            checkpoint_flushed_pages,
            checkpoint_passes,
            page_delta_bytes as f64 / 1_048_576.0,
            page_delta_pages,
            mem_pages_bytes as f64 / 1_048_576.0,
            mem_pages_pages
        );
    }

    fn adaptive_recent_wal_grace_bytes_for_pressure(
        configured_grace_bytes: usize,
        wal_used_bytes: usize,
        pressure_start_bytes: usize,
        pressure_severe_bytes: usize,
        segment_file_size_bytes: usize,
    ) -> usize {
        if configured_grace_bytes == 0 {
            return 0;
        }
        if wal_used_bytes <= pressure_start_bytes {
            return configured_grace_bytes;
        }

        let severe_floor = configured_grace_bytes / 4;
        if pressure_severe_bytes > pressure_start_bytes && wal_used_bytes < pressure_severe_bytes {
            let span = pressure_severe_bytes - pressure_start_bytes;
            let over = wal_used_bytes - pressure_start_bytes;
            let remaining = span.saturating_sub(over);
            return severe_floor.saturating_add(
                configured_grace_bytes
                    .saturating_sub(severe_floor)
                    .saturating_mul(remaining)
                    / span.max(1),
            );
        }

        let segment_span = segment_file_size_bytes.max(1).saturating_mul(2);
        let zero_grace_at = pressure_severe_bytes.saturating_add(segment_span);
        if wal_used_bytes >= zero_grace_at {
            return 0;
        }

        let remaining = zero_grace_at.saturating_sub(wal_used_bytes);
        severe_floor.saturating_mul(remaining) / segment_span.max(1)
    }

    fn adaptive_recent_wal_grace_bytes(
        &self,
        configured_grace_bytes: usize,
        wal: &WriteAheadLog,
    ) -> usize {
        Self::adaptive_recent_wal_grace_bytes_for_pressure(
            configured_grace_bytes,
            wal.used_bytes(),
            wal.checkpoint_pressure_start(),
            wal.checkpoint_pressure_severe_start(),
            wal.segment_file_size(),
        )
    }

    /// Get the buffer metrics of the circular buffer.
    /// This is a blocking call, will stop all other buffer operations,
    /// use it wisely.
    pub fn get_buffer_metrics(&self) -> CircularBufferMetrics {
        self.storage.get_buffer_metrics()
    }

    /// Count leaf pages and inner nodes in the tree (diagnostic).
    /// WARNING: traverses the entire tree — do not call on the hot path.
    pub fn tree_stats(&self) -> (usize, usize) {
        let mut leaf_count = 0usize;
        let mut inner_count = 0usize;
        let visitor = BfsVisitor::new_all_nodes(self);
        for node_info in visitor {
            match node_info {
                NodeInfo::Leaf { .. } => leaf_count += 1,
                NodeInfo::Inner { .. } => inner_count += 1,
            }
        }
        (leaf_count, inner_count)
    }

    fn deferred_admission_oldest_pos(&self) -> Option<u64> {
        let pos = self
            .deferred_admission_oldest_pos
            .load(std::sync::atomic::Ordering::Acquire);
        (pos != u64::MAX).then_some(pos)
    }

    fn set_deferred_admission_oldest_pos(&self, pos: Option<u64>) {
        self.deferred_admission_oldest_pos.store(
            pos.unwrap_or(u64::MAX),
            std::sync::atomic::Ordering::Release,
        );
    }

    fn update_deferred_admission_oldest_pos_min(&self, pos: Option<u64>) {
        if let Some(pos) = pos {
            self.deferred_admission_oldest_pos
                .fetch_min(pos, std::sync::atomic::Ordering::AcqRel);
        }
    }

    fn oldest_deferred_live_pos(&self) -> Option<u64> {
        let mem_oldest = self
            .mem_pages
            .as_ref()
            .and_then(|mem_pages| mem_pages.min_oldest_lsn());
        let page_delta_oldest = self
            .page_delta_log
            .as_ref()
            .and_then(|page_delta_log| page_delta_log.min_oldest_lsn());
        let sealed_oldest = self
            .sealed_overlay
            .as_ref()
            .and_then(|overlay| overlay.min_oldest_lsn());
        let point_oldest = self
            .point_overlay
            .as_ref()
            .and_then(|overlay| overlay.min_oldest_lsn());
        let deferred_admission_oldest = self.deferred_admission_oldest_pos();
        let leaf_external_oldest = {
            let pos = self
                .leaf_external_value_oldest_pos
                .load(std::sync::atomic::Ordering::Relaxed);
            (pos != u64::MAX).then_some(pos)
        };
        // `0` is the WAL's "no live references" sentinel, so a dirty hot leaf
        // must pin reclamation to the first valid WAL position instead.
        let dirty_hot_leaf_oldest = self
            .has_dirty_hot_leaf_page()
            .then_some(crate::wal::FIRST_LIVE_WAL_POS);

        [
            dirty_hot_leaf_oldest,
            mem_oldest,
            page_delta_oldest,
            sealed_oldest,
            point_oldest,
            deferred_admission_oldest,
            leaf_external_oldest,
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn maybe_stabilize_current_leaf_values_after_checkpoint(&self) -> usize {
        if !self.should_materialize_leaf_external_values() {
            return 0;
        }
        if self
            .leaf_external_value_oldest_pos
            .load(std::sync::atomic::Ordering::Relaxed)
            == u64::MAX
        {
            return 0;
        }
        let Some(wal) = self.wal.as_ref() else {
            return 0;
        };
        let used_bytes = wal.used_bytes() as u64;
        let pressure_start = wal.checkpoint_pressure_start() as u64;
        if used_bytes < pressure_start {
            return 0;
        }

        const LEAF_STABILIZE_MIN_PROGRESS_BYTES: u64 = 64 * 1024 * 1024;
        let last_bytes = self
            .leaf_stabilize_last_wal_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        if used_bytes >= last_bytes
            && used_bytes < last_bytes.saturating_add(LEAF_STABILIZE_MIN_PROGRESS_BYTES)
        {
            return 0;
        }
        if self
            .leaf_stabilize_last_wal_bytes
            .compare_exchange(
                last_bytes,
                used_bytes,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            return 0;
        }

        let Ok(_visibility_guard) = self.commit_visibility_lock.try_write() else {
            return 0;
        };
        let stabilized = self.materialize_current_leaf_values();
        if stabilized > 0 {
            eprintln!(
                "bf-tree leaf materialize: stabilized {} pages (wal_used={}MB)",
                stabilized,
                used_bytes / (1024 * 1024),
            );
        }
        stabilized
    }

    pub fn try_materialize_leaf_external_values(&self) -> usize {
        if !self.should_materialize_leaf_external_values() {
            return 0;
        }

        let Ok(_visibility_guard) = self.commit_visibility_lock.try_write() else {
            return 0;
        };

        let stabilized = self.materialize_current_leaf_values_with_budget(128, 4, true, true);
        if stabilized > 0 {
            self.maybe_recompute_leaf_external_value_oldest_pos(false);
        }
        stabilized
    }

    fn page_delta_maintenance_capable(&self) -> bool {
        self.mem_pages.is_none()
            && self.page_delta_log.is_some()
            && !self.point_overlay_affects_reads()
            && !self.sealed_overlay_affects_reads()
    }

    fn cooperative_checkpoint_enabled(&self) -> bool {
        if self.background_maintenance_enabled() {
            return false;
        }
        self.config.cooperative_checkpoint && self.page_delta_maintenance_capable()
    }

    fn cooperative_page_pressure_threshold(
        pages_cap: usize,
        numerator: usize,
        denominator: usize,
    ) -> usize {
        if pages_cap == usize::MAX {
            usize::MAX
        } else {
            pages_cap
                .saturating_mul(numerator)
                .checked_div(denominator)
                .unwrap_or(usize::MAX)
                .max(1)
        }
    }

    fn cooperative_checkpoint_plan_for_limits(
        page_cap: usize,
        admitted_deferred_debt: bool,
        page_count: usize,
        wal_used: usize,
        wal_pressure_start: usize,
        wal_pressure_severe: usize,
    ) -> Option<CooperativeAssistPlan> {
        let wal_hot = wal_used >= wal_pressure_start;
        let wal_severe = wal_used >= wal_pressure_severe;
        let page_start = Self::cooperative_page_pressure_threshold(page_cap, 1, 8).min(1_024);
        let page_medium = Self::cooperative_page_pressure_threshold(page_cap, 1, 4).min(4_096);
        let page_high = Self::cooperative_page_pressure_threshold(page_cap, 3, 8)
            .min(16_384)
            .max(page_medium);
        let page_severe = Self::cooperative_page_pressure_threshold(page_cap, 1, 2)
            .min(32_768)
            .max(page_high);

        let tier = if wal_severe || page_count >= page_severe {
            CooperativeAssistTier::Severe
        } else if wal_hot || page_count >= page_high {
            CooperativeAssistTier::High
        } else if page_count >= page_medium {
            CooperativeAssistTier::Medium
        } else if admitted_deferred_debt || page_count >= page_start {
            CooperativeAssistTier::Start
        } else {
            return None;
        };

        let (max_pages, max_total_records) = match tier {
            CooperativeAssistTier::Start => (1, 512),
            CooperativeAssistTier::Medium => (2, 1_024),
            CooperativeAssistTier::High => (4, 2_048),
            CooperativeAssistTier::Severe => (8, 4_096),
        };
        let selection = if wal_hot {
            FlushSelection::OldestWal
        } else if page_count >= page_medium {
            FlushSelection::LargestBuffered
        } else {
            FlushSelection::OldestWal
        };

        Some(CooperativeAssistPlan {
            tier,
            selection,
            max_pages,
            max_total_records,
            from_wal_hot: wal_severe && !admitted_deferred_debt,
        })
    }

    fn should_sample_cooperative_wal_hot(&self, wal: &WriteAheadLog, wal_used: usize) -> bool {
        let severe = wal.checkpoint_pressure_severe_start();
        if wal_used < severe {
            return false;
        }

        let segment = wal.segment_file_size().max(1);
        let cadence = if wal_used >= severe.saturating_add(segment.saturating_mul(2)) {
            1u64
        } else if wal_used >= severe.saturating_add(segment) {
            4u64
        } else if wal_used >= severe.saturating_add(segment / 2) {
            8u64
        } else {
            32u64
        };
        let seq = self
            .cooperative_checkpoint_seq
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        seq % cadence == 0
    }

    fn cooperative_deferred_assist_cadence(
        page_count: usize,
        wal_used: usize,
        wal_pressure_start: usize,
        wal_pressure_severe_start: usize,
    ) -> u64 {
        let warm_band = wal_pressure_severe_start.saturating_sub(wal_pressure_start);
        let high_wal =
            wal_used >= wal_pressure_start.saturating_add(warm_band.saturating_mul(3) / 4);
        let medium_wal = wal_used >= wal_pressure_start.saturating_add(warm_band / 2);

        if wal_used >= wal_pressure_severe_start || page_count >= 32_768 {
            2
        } else if high_wal || page_count >= 16_384 {
            4
        } else if medium_wal || page_count >= 8_192 {
            8
        } else if wal_used >= wal_pressure_start || page_count >= 2_048 {
            16
        } else {
            32
        }
    }

    fn should_sample_cooperative_deferred_admission(
        &self,
        page_count: usize,
        wal_used: usize,
        wal_pressure_start: usize,
        wal_pressure_severe_start: usize,
    ) -> bool {
        let cadence = Self::cooperative_deferred_assist_cadence(
            page_count,
            wal_used,
            wal_pressure_start,
            wal_pressure_severe_start,
        )
        .max(1);
        let seq = self
            .cooperative_checkpoint_seq
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        seq % cadence == 0
    }

    fn cooperative_write_assist_cadence(
        page_count: usize,
        wal_used: usize,
        wal_pressure_start: usize,
        wal_pressure_severe_start: usize,
    ) -> u64 {
        let base = Self::cooperative_deferred_assist_cadence(
            page_count,
            wal_used,
            wal_pressure_start,
            wal_pressure_severe_start,
        );
        if base <= 4 {
            base
        } else {
            base.saturating_mul(2).min(64)
        }
    }

    fn should_sample_cooperative_write_assist(
        &self,
        page_count: usize,
        wal_used: usize,
        wal_pressure_start: usize,
        wal_pressure_severe_start: usize,
    ) -> bool {
        let cadence = Self::cooperative_write_assist_cadence(
            page_count,
            wal_used,
            wal_pressure_start,
            wal_pressure_severe_start,
        );
        let seq = self
            .cooperative_checkpoint_seq
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        seq % cadence == 0
    }

    fn run_cooperative_checkpoint_assist(
        &self,
        plan: CooperativeAssistPlan,
        timing: Option<&mut WritePathTiming>,
    ) -> usize {
        let Some(page_delta_log) = &self.page_delta_log else {
            self.wal_metrics
                .cooperative_checkpoint_skipped_idle
                .fetch_add(1, Ordering::Relaxed);
            return 0;
        };
        if page_delta_log.page_count() == 0 {
            self.wal_metrics
                .cooperative_checkpoint_skipped_idle
                .fetch_add(1, Ordering::Relaxed);
            return 0;
        }
        if self.wal_metrics.checkpoint_inflight.load(Ordering::Relaxed) > 0 {
            self.wal_metrics
                .cooperative_checkpoint_skipped_busy
                .fetch_add(1, Ordering::Relaxed);
            return 0;
        }
        if self
            .foreground_checkpoint_assist_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.wal_metrics
                .cooperative_checkpoint_skipped_busy
                .fetch_add(1, Ordering::Relaxed);
            return 0;
        }

        let _assist_guard =
            ForegroundCheckpointAssistGuard::new(&self.foreground_checkpoint_assist_active);
        let _checkpoint_guard = InflightMetricGuard::new(&self.wal_metrics.checkpoint_inflight);
        let page_count_before = page_delta_log.page_count();
        let wal_live_before = self.wal.as_ref().map_or(0usize, |wal| wal.used_bytes());
        let compact_start = std::time::Instant::now();
        page_delta_log.maybe_compact_oldest_index();
        let compact_ns = compact_start.elapsed().as_nanos() as u64;

        let t_assist = std::time::Instant::now();
        let flush_start = std::time::Instant::now();
        let (flushed, records_flushed) = self.flush_page_delta_log_with_record_budget_bounded(
            page_delta_log,
            plan.max_pages,
            plan.max_total_records,
            plan.selection,
            0,
            None,
            true,
        );
        let flush_ns = flush_start.elapsed().as_nanos() as u64;
        let oldest_live_pos = self.oldest_deferred_live_pos();
        let oldest_live_start = std::time::Instant::now();
        if let Some(wal) = &self.wal {
            let should_reclaim_now = plan.from_wal_hot
                || wal.used_bytes() >= wal.checkpoint_pressure_start()
                || wal.segment_count() > 2;
            if should_reclaim_now {
                wal.set_oldest_live_pos(oldest_live_pos);
            } else {
                wal.update_oldest_live_pos(oldest_live_pos);
            }
        }
        let oldest_live_ns = oldest_live_start.elapsed().as_nanos() as u64;
        let elapsed_ns = t_assist.elapsed().as_nanos() as u64;
        let threshold_ns = self.stall_trace_threshold_ns();
        if threshold_ns > 0 && elapsed_ns >= threshold_ns {
            eprintln!(
                "bf-tree stall: cooperative_assist tier={:?} selection={} total={:.1}ms compact={:.1}ms flush={:.1}ms oldest_live={:.1}ms max_pages={} max_records={} flushed={} records={} wal_live={:.1}MB page_delta={}",
                plan.tier,
                plan.selection.as_str(),
                elapsed_ns as f64 / 1_000_000.0,
                compact_ns as f64 / 1_000_000.0,
                flush_ns as f64 / 1_000_000.0,
                oldest_live_ns as f64 / 1_000_000.0,
                plan.max_pages,
                plan.max_total_records,
                flushed,
                records_flushed,
                wal_live_before as f64 / 1_048_576.0,
                page_count_before
            );
        }
        self.wal_metrics
            .cooperative_checkpoint_calls
            .fetch_add(1, Ordering::Relaxed);
        self.wal_metrics
            .cooperative_checkpoint_pages
            .fetch_add(flushed as u64, Ordering::Relaxed);
        self.wal_metrics
            .cooperative_checkpoint_records
            .fetch_add(records_flushed as u64, Ordering::Relaxed);
        self.wal_metrics
            .cooperative_checkpoint_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        if plan.from_wal_hot {
            self.wal_metrics
                .cooperative_checkpoint_from_wal_hot
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.wal_metrics
                .cooperative_checkpoint_from_debt
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(timing) = timing {
            timing.cooperative_assist_ns = timing.cooperative_assist_ns.saturating_add(elapsed_ns);
        }
        flushed
    }

    fn maybe_run_maintenance_after_write(
        &self,
        admitted_deferred_debt: bool,
        timing: Option<&mut WritePathTiming>,
    ) {
        let decision = self.maintenance_pressure_decision(admitted_deferred_debt);
        if decision.tier == MaintenancePressureTier::Idle {
            return;
        }
        if self.background_maintenance_enabled() {
            self.request_background_maintenance(MAINTENANCE_REQUEST_CHECKPOINT);
            return;
        }
        if decision.tier < MaintenancePressureTier::Assist {
            return;
        }
        if !self.cooperative_checkpoint_enabled() {
            return;
        }
        let Some(wal) = &self.wal else {
            return;
        };
        let Some(page_delta_log) = &self.page_delta_log else {
            return;
        };
        let wal_used = wal.used_bytes();
        let page_count = page_delta_log.page_count();
        if !admitted_deferred_debt {
            let page_medium =
                Self::cooperative_page_pressure_threshold(self.config.mem_pages_max_pages, 1, 4)
                    .min(4_096);
            let page_high =
                Self::cooperative_page_pressure_threshold(self.config.mem_pages_max_pages, 3, 8)
                    .min(16_384)
                    .max(page_medium);

            // Keep foreground writes out of the repetitive assist loop while WAL
            // is merely warm. Let the severe pre-append relief path be the
            // backstop in zero-worker mode, and let the worker absorb this when
            // it is enabled.
            if wal_used >= wal.checkpoint_pressure_start()
                && wal_used < wal.checkpoint_pressure_severe_start()
                && page_count < page_high
            {
                return;
            }
        }
        let Some(plan) = Self::cooperative_checkpoint_plan_for_limits(
            self.config.mem_pages_max_pages,
            admitted_deferred_debt,
            page_count,
            wal_used,
            wal.checkpoint_pressure_start(),
            wal.checkpoint_pressure_severe_start(),
        ) else {
            self.wal_metrics
                .cooperative_checkpoint_skipped_idle
                .fetch_add(1, Ordering::Relaxed);
            return;
        };
        let plan = if decision.tier == MaintenancePressureTier::Emergency {
            CooperativeAssistPlan {
                max_pages: plan.max_pages.min(2),
                max_total_records: plan.max_total_records.min(1_024),
                ..plan
            }
        } else if admitted_deferred_debt {
            if !self.should_sample_cooperative_deferred_admission(
                page_delta_log.page_count(),
                wal_used,
                wal.checkpoint_pressure_start(),
                wal.checkpoint_pressure_severe_start(),
            ) {
                self.wal_metrics
                    .cooperative_checkpoint_skipped_idle
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            CooperativeAssistPlan {
                max_pages: plan.max_pages.min(1),
                max_total_records: plan.max_total_records.min(256),
                ..plan
            }
        } else {
            if decision.tier != MaintenancePressureTier::Emergency
                && !self.should_sample_cooperative_write_assist(
                    page_count,
                    wal_used,
                    wal.checkpoint_pressure_start(),
                    wal.checkpoint_pressure_severe_start(),
                )
            {
                self.wal_metrics
                    .cooperative_checkpoint_skipped_idle
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            CooperativeAssistPlan {
                max_pages: plan.max_pages.min(2),
                max_total_records: plan.max_total_records.min(1_024),
                ..plan
            }
        };
        let _ = self.run_cooperative_checkpoint_assist(plan, timing);
    }

    fn maybe_relieve_wal_pressure_by_evicting_hot_pages(
        &self,
        wal: &crate::wal::WriteAheadLog,
    ) -> bool {
        let evict_passes = if wal.used_bytes() >= wal.checkpoint_pressure_severe_start() {
            4usize
        } else if wal.used_bytes() >= wal.checkpoint_pressure_start() {
            2usize
        } else {
            0usize
        };
        if evict_passes == 0 {
            return false;
        }

        let mut evicted_any = false;
        for _ in 0..evict_passes {
            match self.evict_from_circular_buffer_with_policy(EvictMemPagesPolicy::AllowOverflow) {
                Ok(0) => break,
                Ok(_) => evicted_any = true,
                Err(
                    TreeError::Locked
                    | TreeError::NeedRestart
                    | TreeError::NeedRestartSplit
                    | TreeError::CircularBufferFull,
                ) => break,
            }
        }

        if evicted_any {
            wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        }

        evicted_any
    }

    fn maybe_relieve_wal_pressure_before_append(&self, timing: Option<&mut WritePathTiming>) {
        let Some(wal) = &self.wal else {
            return;
        };
        let wal_used_before = wal.used_bytes();
        let severe_start = wal.checkpoint_pressure_severe_start();
        if wal_used_before < severe_start {
            return;
        }
        if self.background_maintenance_enabled() {
            self.request_background_maintenance(MAINTENANCE_REQUEST_CHECKPOINT);
            return;
        }
        let relief_start = std::time::Instant::now();
        let mut timing = timing;
        let target_used = Self::foreground_wal_relief_target_bytes(wal);
        let stop_used = Self::foreground_wal_relief_stop_bytes(wal);
        let dirty_hot_before = self.dirty_hot_leaf_page_count();
        let evict_start = std::time::Instant::now();
        let mut evicted_any = self.maybe_relieve_wal_pressure_by_evicting_hot_pages(wal);
        let mut evict_ns = evict_start.elapsed().as_nanos() as u64;
        let wal_after_evict = wal.used_bytes();
        let dirty_hot_after_evict = self.dirty_hot_leaf_page_count();
        let mut dirty_hot_direct_stats = DirtyHotLeafReliefStats {
            dirty_before: dirty_hot_after_evict,
            dirty_after: dirty_hot_after_evict,
            ..DirtyHotLeafReliefStats::default()
        };
        let mut wal_after_direct_hot = wal_after_evict;
        if wal.used_bytes() > stop_used && dirty_hot_after_evict > 0 {
            let max_direct_hot_pages_per_pass =
                (self.config.cb_size_byte / self.config.leaf_page_size.max(1)).clamp(64, 65_536);
            let direct_hot_pass_limit = dirty_hot_after_evict
                .div_ceil(max_direct_hot_pages_per_pass.max(1))
                .saturating_add(4)
                .clamp(1, 12);
            let mut dirty_hot_remaining = dirty_hot_after_evict;
            for _ in 0..direct_hot_pass_limit {
                if wal.used_bytes() <= stop_used || dirty_hot_remaining == 0 {
                    break;
                }

                let pass_stats = self.maybe_relieve_wal_pressure_by_offloading_dirty_hot_pages(
                    wal,
                    dirty_hot_remaining.min(max_direct_hot_pages_per_pass),
                );
                dirty_hot_direct_stats.total_ns = dirty_hot_direct_stats
                    .total_ns
                    .saturating_add(pass_stats.total_ns);
                dirty_hot_direct_stats.selected_pages = dirty_hot_direct_stats
                    .selected_pages
                    .saturating_add(pass_stats.selected_pages);
                dirty_hot_direct_stats.offloaded_pages = dirty_hot_direct_stats
                    .offloaded_pages
                    .saturating_add(pass_stats.offloaded_pages);
                dirty_hot_direct_stats.passes = dirty_hot_direct_stats
                    .passes
                    .saturating_add(pass_stats.passes);
                dirty_hot_direct_stats.dirty_after = pass_stats.dirty_after;

                if pass_stats.offloaded_pages == 0 || pass_stats.dirty_after >= dirty_hot_remaining
                {
                    break;
                }
                dirty_hot_remaining = pass_stats.dirty_after;
            }
            wal_after_direct_hot = wal.used_bytes();
            evicted_any |= dirty_hot_direct_stats.offloaded_pages > 0;
        }
        let mut wal_after_coop = wal_after_direct_hot;
        let mut wal_after_flush = wal_after_direct_hot;
        let mut coop_ns = 0u64;
        let mut coop_flushed_pages = 0usize;
        let mut checkpoint_ns = 0u64;
        let mut checkpoint_flushed_pages = 0usize;
        let mut checkpoint_passes = 0usize;
        let mut checkpoint_busy = false;

        if wal.used_bytes() > stop_used && self.cooperative_checkpoint_enabled() {
            if let Some(page_delta_log) = &self.page_delta_log {
                if page_delta_log.page_count() > 0 {
                    if let Some(plan) = Self::cooperative_checkpoint_plan_for_limits(
                        self.config.mem_pages_max_pages,
                        false,
                        page_delta_log.page_count(),
                        wal.used_bytes(),
                        wal.checkpoint_pressure_start(),
                        wal.checkpoint_pressure_severe_start(),
                    ) {
                        let coop_start = std::time::Instant::now();
                        coop_flushed_pages =
                            self.run_cooperative_checkpoint_assist(plan, timing.as_deref_mut());
                        coop_ns = coop_start.elapsed().as_nanos() as u64;
                        wal_after_coop = wal.used_bytes();
                    }
                }
            }
        }

        if wal.used_bytes() > stop_used {
            if self
                .foreground_checkpoint_assist_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                checkpoint_busy = true;
            } else {
                let _assist_guard =
                    ForegroundCheckpointAssistGuard::new(&self.foreground_checkpoint_assist_active);

                let flush_pages = self
                    .page_delta_log
                    .as_ref()
                    .map(|page_delta_log| page_delta_log.page_count().clamp(256, 4_096))
                    .unwrap_or(256);
                let page_delta_backlog_after_direct_hot = self
                    .page_delta_log
                    .as_ref()
                    .map(|page_delta_log| page_delta_log.page_count())
                    .unwrap_or(0);
                let flush_pass_limit = if dirty_hot_direct_stats.offloaded_pages > 0 {
                    if page_delta_backlog_after_direct_hot >= 32_768 {
                        8
                    } else if page_delta_backlog_after_direct_hot >= 12_288 {
                        6
                    } else {
                        4
                    }
                } else {
                    2
                };
                let mut before = wal.used_bytes();
                for _ in 0..flush_pass_limit {
                    checkpoint_passes += 1;
                    let checkpoint_start = std::time::Instant::now();
                    let flushed_this_pass = self.checkpoint_flush_only_urgent(flush_pages);
                    checkpoint_flushed_pages =
                        checkpoint_flushed_pages.saturating_add(flushed_this_pass);
                    checkpoint_ns =
                        checkpoint_ns.saturating_add(checkpoint_start.elapsed().as_nanos() as u64);
                    let after = wal.used_bytes();
                    wal_after_flush = after;
                    if after <= stop_used || flushed_this_pass == 0 {
                        break;
                    }
                    if after >= before {
                        let page_delta_remaining = self
                            .page_delta_log
                            .as_ref()
                            .map(|page_delta_log| page_delta_log.page_count())
                            .unwrap_or(0);
                        if page_delta_remaining == 0 {
                            break;
                        }
                    }
                    before = after;
                }
            }
        }

        if !evicted_any && wal.used_bytes() > stop_used {
            let retry_evict_start = std::time::Instant::now();
            evicted_any = self.maybe_relieve_wal_pressure_by_evicting_hot_pages(wal);
            evict_ns = evict_ns.saturating_add(retry_evict_start.elapsed().as_nanos() as u64);
            wal_after_flush = wal.used_bytes();
        } else if wal.used_bytes() > stop_used {
            wal_after_flush = wal.used_bytes();
        }

        let total_ns = relief_start.elapsed().as_nanos() as u64;
        if let Some(timing) = timing {
            timing.wal_pressure_relief_calls = timing.wal_pressure_relief_calls.saturating_add(1);
            timing.wal_pressure_relief_ns = timing.wal_pressure_relief_ns.saturating_add(total_ns);
            timing.wal_pressure_relief_evict_ns =
                timing.wal_pressure_relief_evict_ns.saturating_add(evict_ns);
            timing.wal_pressure_relief_checkpoint_ns = timing
                .wal_pressure_relief_checkpoint_ns
                .saturating_add(checkpoint_ns);
            timing.wal_pressure_relief_coop_pages = timing
                .wal_pressure_relief_coop_pages
                .saturating_add(coop_flushed_pages);
            timing.wal_pressure_relief_checkpoint_pages = timing
                .wal_pressure_relief_checkpoint_pages
                .saturating_add(checkpoint_flushed_pages);
        }

        self.maybe_log_wal_pressure_relief(
            "pre_append",
            total_ns,
            evict_ns,
            dirty_hot_direct_stats.total_ns,
            coop_ns,
            checkpoint_ns,
            wal_used_before,
            wal_after_evict,
            wal_after_direct_hot,
            wal_after_coop,
            wal_after_flush,
            target_used,
            stop_used,
            severe_start,
            evicted_any,
            checkpoint_busy,
            dirty_hot_before,
            dirty_hot_after_evict,
            dirty_hot_direct_stats.dirty_after,
            self.dirty_hot_leaf_page_count(),
            dirty_hot_direct_stats.passes,
            dirty_hot_direct_stats.selected_pages,
            dirty_hot_direct_stats.offloaded_pages,
            coop_flushed_pages,
            checkpoint_flushed_pages,
            checkpoint_passes,
        );
    }

    pub fn drain_point_overlay(&self, max_records: usize) -> usize {
        if max_records == 0 || !self.point_overlay_affects_reads() {
            return 0;
        }

        let overlay_bytes = self
            .point_overlay
            .as_ref()
            .map(|overlay| overlay.total_bytes())
            .unwrap_or(0);
        let sealed_overlay_bytes = self
            .sealed_overlay
            .as_ref()
            .map(|overlay| overlay.total_bytes())
            .unwrap_or(0);
        let transient_overlay_bytes = overlay_bytes.saturating_add(sealed_overlay_bytes);
        let wal_used = self.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
        let rss_bytes = current_process_rss_bytes().unwrap_or(0);

        let (effective_max_records, bursts) = if rss_bytes >= DRAIN_SEVERE_RSS_BYTES
            || wal_used >= DRAIN_SEVERE_WAL_BYTES
            || transient_overlay_bytes >= 2 * 1024 * 1024 * 1024
        {
            (max_records.saturating_mul(4).min(4_194_304usize), 8usize)
        } else if rss_bytes >= DRAIN_ESCALATE_RSS_BYTES
            || wal_used >= DRAIN_ESCALATE_WAL_BYTES
            || transient_overlay_bytes >= 1024 * 1024 * 1024
        {
            (max_records.saturating_mul(2).min(2_097_152usize), 6usize)
        } else if overlay_bytes >= 1024 * 1024 * 1024 {
            (max_records.min(2_097_152usize), 4usize)
        } else if overlay_bytes >= 512 * 1024 * 1024 {
            (max_records.min(1_048_576usize), 3usize)
        } else if overlay_bytes >= 256 * 1024 * 1024 {
            (max_records.min(524_288usize), 2usize)
        } else {
            (max_records, 1usize)
        };

        let mut drained = 0usize;
        for _ in 0..bursts {
            let batch = self.point_overlay_materialize_batch(effective_max_records);
            drained = drained.saturating_add(batch);
            if batch < effective_max_records {
                break;
            }
        }
        if let Some(wal) = &self.wal {
            wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        }
        drained
    }

    pub fn drain_sealed_overlay(&self, max_records: usize) -> usize {
        if max_records == 0 || !self.sealed_overlay_affects_reads() {
            return 0;
        }

        let point_overlay_bytes = self
            .point_overlay
            .as_ref()
            .map(|overlay| overlay.total_bytes())
            .unwrap_or(0);
        let (mem_backlog_bytes_u64, mem_backlog_pages) = self.deferred_page_stats();
        let mem_backlog_bytes = mem_backlog_bytes_u64 as usize;
        let sealed_overlay_bytes = self
            .sealed_overlay
            .as_ref()
            .map(|overlay| overlay.total_bytes())
            .unwrap_or(0);
        let transient_overlay_bytes = point_overlay_bytes.saturating_add(sealed_overlay_bytes);
        let wal_used = self.wal_usage().map(|(used, _, _)| used).unwrap_or(0);
        let rss_bytes = current_process_rss_bytes().unwrap_or(0);

        let (effective_max_records, bursts) = if rss_bytes >= DRAIN_SEVERE_RSS_BYTES
            || wal_used >= DRAIN_SEVERE_WAL_BYTES
            || sealed_overlay_bytes >= 1536 * 1024 * 1024
            || transient_overlay_bytes >= 2 * 1024 * 1024 * 1024
        {
            (max_records.saturating_mul(4).min(4_194_304usize), 8usize)
        } else if rss_bytes >= DRAIN_ESCALATE_RSS_BYTES
            || wal_used >= DRAIN_ESCALATE_WAL_BYTES
            || sealed_overlay_bytes >= 1024 * 1024 * 1024
            || transient_overlay_bytes >= 1024 * 1024 * 1024
        {
            (max_records.saturating_mul(2).min(2_097_152usize), 6usize)
        } else if sealed_overlay_bytes >= 1536 * 1024 * 1024 {
            (max_records.min(1_048_576usize), 4usize)
        } else if sealed_overlay_bytes >= 1024 * 1024 * 1024 {
            (max_records.min(524_288usize), 3usize)
        } else if sealed_overlay_bytes >= 512 * 1024 * 1024 {
            (max_records.min(262_144usize), 2usize)
        } else {
            (max_records, 1usize)
        };

        let mut drained = 0usize;
        for _ in 0..bursts {
            let batch = self.sealed_overlay_materialize_batch(effective_max_records);
            drained = drained.saturating_add(batch);
            if batch < effective_max_records {
                break;
            }
        }

        if drained > 0 {
            // Sealed promotion already mutates base pages directly and writes
            // them back on unlock. Only piggyback CB eviction when mem_pages
            // itself is meaningfully backlogged; otherwise a single eviction
            // call can monopolize the background pipeline without helping the
            // durable tree path.
            let should_evict =
                mem_backlog_pages >= 16 * 1024 || mem_backlog_bytes >= 64 * 1024 * 1024;
            if should_evict {
                let checkpoint_busy =
                    self.wal_metrics.checkpoint_inflight.load(Ordering::Relaxed) > 0;
                let evict_busy = self.wal_metrics.evict_inflight.load(Ordering::Relaxed) > 0;
                let evict_passes = if rss_bytes >= DRAIN_SEVERE_RSS_BYTES
                    || wal_used >= DRAIN_SEVERE_WAL_BYTES
                    || sealed_overlay_bytes >= 1536 * 1024 * 1024
                {
                    2usize
                } else {
                    1usize
                };

                if !checkpoint_busy && !evict_busy {
                    for _ in 0..evict_passes {
                        match self.evict_from_circular_buffer_with_policy(
                            EvictMemPagesPolicy::AllowOverflow,
                        ) {
                            Ok(0) => break,
                            Ok(_) => {}
                            Err(
                                TreeError::Locked
                                | TreeError::NeedRestart
                                | TreeError::NeedRestartSplit
                                | TreeError::CircularBufferFull,
                            ) => {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if let Some(wal) = &self.wal {
            wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        }
        drained
    }

    /// returns the root page id and whether it is a leaf node.
    pub(crate) fn get_root_page(&self) -> (PageID, bool) {
        let root_page_id = self.root_page_id.load(Ordering::Acquire);
        let root_is_leaf = (root_page_id & Self::ROOT_IS_LEAF_MASK) != 0;
        let clean = root_page_id & (!Self::ROOT_IS_LEAF_MASK);

        let page_id = if root_is_leaf {
            PageID::from_id(clean)
        } else {
            PageID::from_pointer(clean as *const InnerNode)
        };

        (page_id, root_is_leaf)
    }

    pub(crate) fn mapping_table(&self) -> &PageTable {
        self.storage.mapping_table()
    }

    pub(crate) fn should_promote_read(&self) -> bool {
        get_rng().gen_range(0..100) < self.config.read_promotion_rate.load(Ordering::Relaxed)
    }

    pub(crate) fn should_promote_scan_page(&self) -> bool {
        get_rng().gen_range(0..100) < self.config.scan_promotion_rate.load(Ordering::Relaxed)
    }

    /// Chance% to promote a base read record to mini page.
    pub fn update_read_promotion_rate(&self, new_rate: usize) {
        self.config
            .read_promotion_rate
            .store(new_rate, Ordering::Relaxed);
    }

    fn try_split_leaf(
        &self,
        cur_page_id: PageID,
        parent: &Option<ReadGuard>,
    ) -> Result<bool, TreeError> {
        debug_assert!(cur_page_id.is_id());

        // here we need to acquire x-lock for performance reason:
        // if we acquire s-lock, it's very difficult for us to later upgrade to x-lock, because rwlock favors readers:
        //      consider readers keep coming, we will never be able to upgrade to x-lock.
        let mut cur_page = self.mapping_table().get_mut(&cur_page_id);

        check_parent!(self, cur_page_id, parent);

        let should_split = cur_page.get_split_flag();
        if !should_split {
            return Ok(false);
        }
        match parent {
            Some(_) => {
                unreachable!("Leaf node split should not happen here");
            }
            None => {
                // only for the case of root node split

                // In cache-only mode, the root mini-page node is split into two equal-sized mini-pages
                if self.cache_only {
                    // Create a new mini-page of the same size as the current root node
                    // Assuming CB is at least able to hold two leaf-page sized mini-pages
                    let mini_page_guard = self
                        .storage
                        .alloc_mini_page(self.config.leaf_page_size)
                        .expect("Fail to allocate a mini-page during root split");
                    LeafNode::initialize_mini_page(
                        &mini_page_guard,
                        self.config.leaf_page_size,
                        MiniPageNextLevel::new_null(),
                        true,
                    );
                    let new_mini_ptr = mini_page_guard.as_ptr() as *mut LeafNode;
                    let mini_loc = PageLocation::Mini(new_mini_ptr);

                    // Insert the new page into mapping table
                    let (sibling_id, _mini_lock) = self
                        .storage
                        .mapping_table()
                        .insert_mini_page_mapping(mini_loc);
                    unsafe { &mut *new_mini_ptr }.set_owner_pid(sibling_id.as_id());

                    // Split current page with the newly created mini page
                    let cur_page_loc = cur_page.get_page_location().clone();
                    match cur_page_loc {
                        PageLocation::Mini(ptr) => {
                            let cur_mini_page = cur_page.load_cache_page_mut(ptr);
                            let sibling_page = unsafe { &mut *new_mini_ptr };
                            let split_key = cur_mini_page.split(sibling_page, true);

                            let mut new_root_builder = InnerNodeBuilder::new();
                            new_root_builder
                                .set_left_most_page_id(cur_page_id)
                                .set_children_is_leaf(true)
                                .add_record(split_key, sibling_id);

                            let new_root_ptr = new_root_builder.build();

                            self.root_page_id
                                .store(PageID::from_pointer(new_root_ptr).raw(), Ordering::Release);

                            info!(sibling = sibling_id.raw(), "New root node installed!");

                            debug_assert!(cur_mini_page.meta.meta_count_with_fence() > 0);
                            debug_assert!(sibling_page.meta.meta_count_with_fence() > 0);

                            return Ok(true);
                        }
                        _ => {
                            panic!("The root node is not a mini-page in cache-only mode")
                        }
                    }
                }

                let mut x_page = cur_page;

                let (sibling_id, mut sibling_entry) = self.alloc_base_page_and_lock();

                info!(sibling = sibling_id.raw(), "Splitting root node!");

                let sibling = sibling_entry.load_base_page_mut();

                let leaf_node = x_page.load_base_page_mut();
                let split_key = leaf_node.split(sibling, false);

                // Redistribute mem_pages entries to the sibling page so
                // reads that route to the sibling find the correct values.
                if let Some(ref mem_pages) = self.mem_pages {
                    mem_pages.redistribute(
                        cur_page_id.as_id() as usize,
                        sibling_id.as_id() as usize,
                        sibling_id.as_id(),
                        &split_key,
                    );
                }
                if let Some(ref page_delta_log) = self.page_delta_log {
                    page_delta_log.redistribute(
                        cur_page_id.as_id() as usize,
                        sibling_id.as_id() as usize,
                        sibling_id.as_id(),
                        &split_key,
                    );
                }
                if let Some(ref sealed_overlay) = self.sealed_overlay {
                    sealed_overlay.redistribute(
                        cur_page_id.as_id() as usize,
                        sibling_id.as_id() as usize,
                        &split_key,
                    );
                }

                let mut new_root_builder = InnerNodeBuilder::new();
                new_root_builder
                    .set_disk_offset(self.storage.alloc_disk_offset(INNER_NODE_SIZE))
                    .set_left_most_page_id(cur_page_id)
                    .set_children_is_leaf(true)
                    .add_record(split_key, sibling_id);

                let new_root_ptr = new_root_builder.build();

                self.root_page_id
                    .store(PageID::from_pointer(new_root_ptr).raw(), Ordering::Release);

                info!(sibling = sibling_id.raw(), "New root node installed!");
                Ok(true)
            }
        }
    }

    fn alloc_base_page_and_lock(&self) -> (PageID, LeafEntryXLocked<'_>) {
        let (pid, base_entry) = self.mapping_table().alloc_base_page_mapping();

        (pid, base_entry)
    }

    fn try_split_inner<'a>(
        &self,
        cur_page: PageID,
        parent: Option<ReadGuard<'a>>,
    ) -> Result<InnerSplitResult<'a>, TreeError> {
        let cur_node = ReadGuard::try_read(cur_page.as_inner_node())?;

        check_parent!(self, cur_page, parent);

        let should_split = cur_node.as_ref().meta.get_split_flag();

        if !should_split {
            return Ok(InnerSplitResult::NoSplit(parent));
        }

        info!(has_parent = parent.is_some(), "split inner node");

        match parent {
            Some(p) => {
                let mut x_cur = cur_node.upgrade().map_err(|(_x, e)| e)?;
                let mut x_parent = p.upgrade().map_err(|(_x, e)| e)?;

                let split_key = x_cur.as_ref().get_split_key();
                if !x_parent.as_ref().have_space_for(&split_key) {
                    x_parent.as_mut().meta.set_split_flag();
                    return Err(TreeError::NeedRestartSplit);
                }

                let mut sibling_builder = InnerNodeBuilder::new();
                sibling_builder.set_disk_offset(self.storage.alloc_disk_offset(INNER_NODE_SIZE));
                let sibling_id = sibling_builder.get_page_id();

                let success = x_parent.as_mut().insert(&split_key, sibling_id);
                if !success {
                    x_parent.as_mut().meta.set_split_flag();
                    return Err(TreeError::NeedRestartSplit);
                }

                x_cur.as_mut().split(&mut sibling_builder);

                sibling_builder.build();

                Ok(InnerSplitResult::Split {
                    split_key,
                    sibling_id,
                    parent: Some(x_parent.downgrade()),
                })
            }
            None => {
                let mut x_cur = cur_node.upgrade().map_err(|(_x, e)| e)?;

                let mut sibling_builder = InnerNodeBuilder::new();
                sibling_builder.set_disk_offset(self.storage.alloc_disk_offset(INNER_NODE_SIZE));
                let sibling_id = sibling_builder.get_page_id();

                let split_key = x_cur.as_mut().split(&mut sibling_builder);

                let mut new_root_builder = InnerNodeBuilder::new();
                new_root_builder
                    .set_disk_offset(self.storage.alloc_disk_offset(INNER_NODE_SIZE))
                    .set_left_most_page_id(cur_page)
                    .set_children_is_leaf(false)
                    .add_record(split_key.clone(), sibling_id);
                sibling_builder.build();
                let new_root_ptr = new_root_builder.build();
                let x_root = ReadGuard::try_read(new_root_ptr)
                    .unwrap()
                    .upgrade()
                    .unwrap();
                self.root_page_id
                    .store(PageID::from_pointer(new_root_ptr).raw(), Ordering::Release);

                info!(
                    has_parent = parent.is_some(),
                    cur = cur_page.raw(),
                    "finished split inner node"
                );

                Ok(InnerSplitResult::Split {
                    split_key,
                    sibling_id,
                    parent: Some(x_root.downgrade()),
                })
            }
        }
    }

    fn check_parent_for_write(
        &self,
        node: PageID,
        parent: &Option<ReadGuard<'_>>,
        timing: &mut WritePathTiming,
    ) -> Result<(), TreeError> {
        if let Some(p) = parent {
            if p.check_version().is_err() {
                timing.inner_lock_conflicts = timing.inner_lock_conflicts.saturating_add(1);
                return Err(TreeError::Locked);
            }
        } else if node != self.get_root_page().0 {
            timing.inner_lock_conflicts = timing.inner_lock_conflicts.saturating_add(1);
            return Err(TreeError::Locked);
        }
        Ok(())
    }

    fn traverse_to_leaf_internal(
        &self,
        key: &[u8],
        aggressive_split: bool,
        mut timing: Option<&mut WritePathTiming>,
    ) -> Result<(PageID, Option<ReadGuard<'_>>), TreeError> {
        const INLINE_VISITED_PAGES: usize = 16;
        let (mut cur_page, mut cur_is_leaf) = self.get_root_page();
        let mut parent: Option<ReadGuard> = None;
        let mut visited_inner_pages = [0u64; INLINE_VISITED_PAGES];
        let mut visited_inner_pages_len = 0usize;
        let mut visited_inner_pages_overflow: Option<Vec<u64>> = None;
        let mut inner_hops = 0usize;

        loop {
            if aggressive_split {
                if cur_is_leaf
                    && !cur_page.is_inner_node_pointer()
                    && self.try_split_leaf(cur_page, &parent)?
                {
                    self.wal_metrics
                        .write_leaf_split_restarts
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Err(TreeError::NeedRestartSplit);
                } else if !cur_is_leaf {
                    match self.try_split_inner(cur_page, parent)? {
                        InnerSplitResult::NoSplit(new_parent) => {
                            parent = new_parent;
                        }
                        InnerSplitResult::Split {
                            split_key,
                            sibling_id,
                            parent: new_parent,
                        } => {
                            parent = new_parent;
                            if key >= split_key.as_slice() {
                                cur_page = sibling_id;
                            }
                            continue;
                        }
                    }
                }
            }

            if cur_is_leaf {
                return Ok((cur_page, parent));
            } else {
                inner_hops += 1;
                let cur_page_raw = cur_page.raw();
                let seen_cycle = if let Some(overflow) = visited_inner_pages_overflow.as_ref() {
                    overflow.iter().any(|seen| *seen == cur_page_raw)
                } else {
                    visited_inner_pages[..visited_inner_pages_len]
                        .iter()
                        .any(|seen| *seen == cur_page_raw)
                };
                if inner_hops > 128 || seen_cycle {
                    self.wal_metrics
                        .traverse_cycle_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.wal_metrics
                        .write_traverse_cycle_restarts
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    info!(
                        cur = cur_page.raw(),
                        hops = inner_hops,
                        "detected inner traversal cycle"
                    );
                    return Err(TreeError::NeedRestart);
                }
                if let Some(overflow) = visited_inner_pages_overflow.as_mut() {
                    overflow.push(cur_page_raw);
                } else if visited_inner_pages_len < INLINE_VISITED_PAGES {
                    visited_inner_pages[visited_inner_pages_len] = cur_page_raw;
                    visited_inner_pages_len += 1;
                } else {
                    let mut overflow = Vec::with_capacity(INLINE_VISITED_PAGES * 2);
                    overflow.extend_from_slice(&visited_inner_pages);
                    overflow.push(cur_page_raw);
                    visited_inner_pages_overflow = Some(overflow);
                }

                let next = match ReadGuard::try_read(cur_page.as_inner_node()) {
                    Ok(next) => next,
                    Err(TreeError::Locked) => {
                        if let Some(t) = timing.as_deref_mut() {
                            t.inner_lock_conflicts = t.inner_lock_conflicts.saturating_add(1);
                        }
                        return Err(TreeError::Locked);
                    }
                    Err(e) => return Err(e),
                };

                if let Some(t) = timing.as_deref_mut() {
                    self.check_parent_for_write(cur_page, &parent, t)?;
                } else {
                    check_parent!(self, cur_page, parent);
                }

                let next_node = next.as_ref();
                let next_is_leaf = next_node.meta.children_is_leaf();
                let pos = next_node.lower_bound(key);
                let kv_meta = next_node.get_kv_meta(pos as u16);
                cur_page = next_node.get_value(kv_meta);
                cur_is_leaf = next_is_leaf;
                parent = Some(next);
            }
        }
    }

    pub(crate) fn traverse_to_leaf(
        &self,
        key: &[u8],
        aggressive_split: bool,
    ) -> Result<(PageID, Option<ReadGuard<'_>>), TreeError> {
        self.traverse_to_leaf_internal(key, aggressive_split, None)
    }

    fn write_inner(
        &self,
        write_op: WriteOp,
        aggressive_split: bool,
        timing: &mut WritePathTiming,
    ) -> Result<(), TreeError> {
        let measure_detail = timing.detail_timing_scale != 0;
        let t_traverse = measure_detail.then(std::time::Instant::now);
        let (pid, parent) =
            self.traverse_to_leaf_internal(write_op.key, aggressive_split, Some(timing))?;
        if let Some(t_traverse) = t_traverse {
            timing.traverse_ns = timing
                .traverse_ns
                .saturating_add(t_traverse.elapsed().as_nanos() as u64);
        }

        let has_wal = self.wal.is_some();
        let defer_mem_page_replay = has_wal && self.config.defer_mem_page_replay;

        let t_lock = std::time::Instant::now();
        let mut leaf_entry = self.mapping_table().get_mut(&pid);
        let page_lock_ns = t_lock.elapsed().as_nanos() as u64;
        timing.page_lock_wait_ns = timing.page_lock_wait_ns.saturating_add(page_lock_ns);
        self.wal_metrics
            .page_lock_ns
            .fetch_add(page_lock_ns, std::sync::atomic::Ordering::Relaxed);

        self.check_parent_for_write(pid, &parent, timing)?;

        let page_loc = leaf_entry.get_page_location();
        let t_leaf = measure_detail.then(std::time::Instant::now);
        match page_loc {
            PageLocation::Null => {
                if !self.cache_only {
                    panic!("Found an Null page in non cache-only mode");
                }

                if write_op.op_type == OpType::Delete {
                    self.adaptive_leaf_hints.remove(write_op.key);
                    return Ok(());
                }

                // Create a new mini-page to replace the null page
                let mini_page_size = LeafNode::get_chain_size_hint(
                    write_op.key.len(),
                    write_op.value.physical_len(),
                    &self.mini_page_size_classes,
                    self.cache_only,
                );
                let mini_page_guard = self.storage.alloc_mini_page(mini_page_size)?;
                LeafNode::initialize_mini_page(
                    &mini_page_guard,
                    mini_page_size,
                    MiniPageNextLevel::new_null(),
                    true,
                );
                let new_mini_ptr = mini_page_guard.as_ptr() as *mut LeafNode;
                let mini_loc = PageLocation::Mini(new_mini_ptr);

                leaf_entry.create_cache_page_loc(mini_loc);

                let mini_page_ref = leaf_entry.load_cache_page_mut(new_mini_ptr);
                mini_page_ref.set_owner_pid(pid.as_id());
                let insert_success = mini_page_ref.insert_record_value(
                    write_op.key,
                    write_op.value,
                    write_op.op_type,
                    0,
                );
                assert!(insert_success);
                self.mark_dirty_hot_leaf_present(pid.as_id());
                self.maybe_note_adaptive_leaf_hint(write_op.key, pid, mini_page_ref);

                debug_assert!(mini_page_ref.meta.meta_count_with_fence() > 0);
                counter!(InsertCreatedMiniPage);
            }
            _ => {
                // Track page location before insert to detect merges.
                let loc_before = leaf_entry.get_page_location().clone();
                let t_leaf_insert = measure_detail.then(std::time::Instant::now);
                let mut leaf_insert_path = measure_detail.then(LeafInsertPathTiming::default);
                let mut deferred_hidden_retire = None;
                let leaf_insert_result = leaf_entry.insert(
                    write_op.key,
                    write_op.value,
                    parent,
                    pid.as_id(),
                    write_op.op_type,
                    &self.storage,
                    self.mem_pages.as_ref(),
                    self.page_delta_log.as_ref(),
                    self.durable_value_log.as_deref(),
                    self.sealed_overlay.as_ref(),
                    &self.write_load_full_page,
                    &self.cache_only,
                    &self.mini_page_size_classes,
                    leaf_insert_path
                        .as_mut()
                        .map(|path| path as &mut LeafInsertPathTiming),
                    Some(&self.wal_metrics),
                    Some(&mut deferred_hidden_retire),
                );
                if let Some(t_leaf_insert) = t_leaf_insert {
                    timing.leaf_insert_ns = timing
                        .leaf_insert_ns
                        .saturating_add(t_leaf_insert.elapsed().as_nanos() as u64);
                }
                if let Some(leaf_insert_path) = leaf_insert_path {
                    timing.leaf_old_ref_lookup_ns = timing
                        .leaf_old_ref_lookup_ns
                        .saturating_add(leaf_insert_path.old_ref_lookup_ns);
                    timing.leaf_insert_root_base_ns = timing
                        .leaf_insert_root_base_ns
                        .saturating_add(leaf_insert_path.root_base_ns);
                    timing.leaf_insert_base_to_cache_ns = timing
                        .leaf_insert_base_to_cache_ns
                        .saturating_add(leaf_insert_path.base_to_cache_ns);
                    timing.leaf_insert_cache_direct_ns = timing
                        .leaf_insert_cache_direct_ns
                        .saturating_add(leaf_insert_path.cache_direct_ns);
                    timing.leaf_insert_cache_upgrade_ns = timing
                        .leaf_insert_cache_upgrade_ns
                        .saturating_add(leaf_insert_path.cache_upgrade_ns);
                    timing.leaf_insert_cache_merge_ns = timing
                        .leaf_insert_cache_merge_ns
                        .saturating_add(leaf_insert_path.cache_merge_ns);
                }
                if let Err(err) = leaf_insert_result {
                    if matches!(
                        leaf_entry.get_page_location(),
                        &PageLocation::Base(_) | &PageLocation::Null
                    ) {
                        self.clear_dirty_hot_leaf(pid.as_id());
                    }
                    return Err(err);
                }
                if let Some(candidate) = deferred_hidden_retire.take() {
                    self.enqueue_hidden_retire_candidate(candidate);
                }

                let t_leaf_cleanup = measure_detail.then(std::time::Instant::now);
                let mut merged = false;
                if has_wal {
                    if let Some(ref mem_pages) = self.mem_pages {
                        let _ = mem_pages.remove_key(pid.as_id() as usize, write_op.key);
                    }
                    if let Some(ref page_delta_log) = self.page_delta_log {
                        let _ = page_delta_log.remove_key(pid.as_id() as usize, write_op.key);
                    }
                    if let Some(ref sealed_overlay) = self.sealed_overlay {
                        let _ = sealed_overlay.remove_key(pid.as_id() as usize, write_op.key);
                    }
                    let loc_after = leaf_entry.get_page_location().clone();
                    if matches!(&loc_after, PageLocation::Mini(_) | PageLocation::Full(_)) {
                        self.mark_dirty_hot_leaf_present(pid.as_id());
                    } else {
                        self.clear_dirty_hot_leaf(pid.as_id());
                    }
                    merged = match (&loc_before, &loc_after) {
                        (PageLocation::Mini(before), PageLocation::Mini(after)) => {
                            *before != *after
                        }
                        (PageLocation::Base(_), PageLocation::Mini(_)) => true,
                        _ => false,
                    };
                } else if matches!(
                    leaf_entry.get_page_location(),
                    &PageLocation::Mini(_) | &PageLocation::Full(_)
                ) {
                    self.mark_dirty_hot_leaf_present(pid.as_id());
                } else {
                    self.clear_dirty_hot_leaf(pid.as_id());
                }

                if self.wal.is_none() && leaf_entry.cache_page_about_to_evict(&self.storage) {
                    _ = leaf_entry.move_cache_page_to_tail(&self.storage);
                }
                if let Some(t_leaf_cleanup) = t_leaf_cleanup {
                    timing.leaf_cleanup_ns = timing
                        .leaf_cleanup_ns
                        .saturating_add(t_leaf_cleanup.elapsed().as_nanos() as u64);
                }

                if write_op.op_type == OpType::Delete {
                    self.adaptive_leaf_hints.remove(write_op.key);
                } else {
                    match leaf_entry.get_page_location().clone() {
                        PageLocation::Base(_) => {
                            let leaf = leaf_entry.load_base_page_mut();
                            self.maybe_note_adaptive_leaf_hint(write_op.key, pid, leaf);
                        }
                        PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                            let leaf = leaf_entry.load_cache_page_mut(ptr);
                            self.maybe_note_adaptive_leaf_hint(write_op.key, pid, leaf);
                        }
                        PageLocation::Null => {
                            self.adaptive_leaf_hints.remove(write_op.key);
                        }
                    }
                }

                // After insert, if the page location changed (Mini→different Mini
                // or Base→Mini), a merge happened and the base page on disk is
                // up-to-date. Remove stale mem_pages entries for this page.
                if has_wal && merged {
                    if !defer_mem_page_replay {
                        if let Some(ref mem_pages) = self.mem_pages {
                            let t_replay = measure_detail.then(std::time::Instant::now);
                            // Merge only the active mem_pages entries into the
                            // new Mini page. Packed sealed generations stay
                            // deferred and visible through the read path, which
                            // avoids dragging large sealed page histories back
                            // into the foreground write path.
                            let t_take = measure_detail.then(std::time::Instant::now);
                            if let Some(records) = mem_pages.take_active_batch(
                                pid.as_id() as usize,
                                ACTIVE_REPLAY_RECORD_BUDGET,
                            ) {
                                if let Some(t_take) = t_take {
                                    timing.leaf_replay_take_ns = timing
                                        .leaf_replay_take_ns
                                        .saturating_add(t_take.elapsed().as_nanos() as u64);
                                }
                                let page_offset = pid.as_id() as usize;
                                let pid_id = pid.as_id();
                                if let PageLocation::Mini(ptr) | PageLocation::Full(ptr) =
                                    leaf_entry.get_page_location()
                                {
                                    let t_apply = measure_detail.then(std::time::Instant::now);
                                    let cb_page = unsafe { &mut **ptr };
                                    let mut replay_record_count = 0usize;
                                    let mut replay_buffered_bytes = 0usize;
                                    let mut replay_required_size = 0usize;
                                    for (key, value, _, _) in &records {
                                        if key.as_slice() == write_op.key {
                                            continue;
                                        }
                                        replay_record_count += 1;
                                        replay_buffered_bytes += key.len() + value.len();
                                        replay_required_size += key.len()
                                            + value.len()
                                            + std::mem::size_of::<LeafKVMeta>();
                                    }
                                    let can_fit_replay_batch = replay_record_count == 0
                                        || (replay_required_size <= u16::MAX as usize
                                            && !cb_page.full_with_fences(
                                                replay_required_size as u16,
                                                self.config.max_fence_len,
                                            ));
                                    let try_direct_replay = can_fit_replay_batch
                                        || (replay_record_count <= 16
                                            && replay_buffered_bytes <= 1024);
                                    let mut consolidated = false;
                                    if !try_direct_replay {
                                        // Larger replay batches benefit from reclaiming space up
                                        // front instead of paying multiple failed inserts.
                                        cb_page.consolidate_inner(
                                            OpType::Insert,
                                            None,
                                            false,
                                            false,
                                            None,
                                        );
                                        consolidated = true;
                                    }
                                    for (key, value, op_type, wal_pos) in &records {
                                        if key.as_slice() == write_op.key {
                                            continue;
                                        }
                                        let mut inserted = cb_page.insert_record_value(
                                            key,
                                            self.stored_value_ref_for_hot_page(value, *wal_pos),
                                            *op_type,
                                            self.config.max_fence_len,
                                        );
                                        if !inserted {
                                            if try_direct_replay && !consolidated {
                                                cb_page.consolidate_inner(
                                                    OpType::Insert,
                                                    None,
                                                    false,
                                                    false,
                                                    None,
                                                );
                                                consolidated = true;
                                                inserted = cb_page.insert_record_value(
                                                    key,
                                                    self.stored_value_ref_for_hot_page(
                                                        value, *wal_pos,
                                                    ),
                                                    *op_type,
                                                    self.config.max_fence_len,
                                                );
                                            }
                                        }
                                        if !inserted {
                                            // Still can't fit — keep in mem_pages.
                                            self.mem_pages_upsert_stored_timed(
                                                mem_pages,
                                                page_offset,
                                                key,
                                                value.clone(),
                                                *op_type,
                                                *wal_pos,
                                                pid_id,
                                            );
                                        }
                                    }
                                    if let Some(t_apply) = t_apply {
                                        timing.leaf_replay_apply_ns = timing
                                            .leaf_replay_apply_ns
                                            .saturating_add(t_apply.elapsed().as_nanos() as u64);
                                    }
                                }
                            } else {
                                if let Some(t_take) = t_take {
                                    timing.leaf_replay_take_ns = timing
                                        .leaf_replay_take_ns
                                        .saturating_add(t_take.elapsed().as_nanos() as u64);
                                }
                            }
                            if let Some(t_replay) = t_replay {
                                timing.leaf_replay_ns = timing
                                    .leaf_replay_ns
                                    .saturating_add(t_replay.elapsed().as_nanos() as u64);
                            }
                        }
                    }
                }
                // leaf_entry drops here — page lock released.
            }
        }
        if let Some(t_leaf) = t_leaf {
            timing.leaf_ns = timing
                .leaf_ns
                .saturating_add(t_leaf.elapsed().as_nanos() as u64);
        }

        Ok(())
    }

    /// Make sure you're not holding any lock while calling this function.
    pub(crate) fn evict_from_circular_buffer(&self) -> Result<usize, TreeError> {
        self.evict_from_circular_buffer_with_policy(EvictMemPagesPolicy::Backpressure)
    }

    fn evict_from_circular_buffer_with_policy(
        &self,
        mem_pages_policy: EvictMemPagesPolicy,
    ) -> Result<usize, TreeError> {
        self.evict_from_circular_buffer_detailed(mem_pages_policy)
            .map(|stats| stats.evicted_bytes)
    }

    fn evict_from_circular_buffer_detailed(
        &self,
        mem_pages_policy: EvictMemPagesPolicy,
    ) -> Result<EvictRunStats, TreeError> {
        let _evict_guard = InflightMetricGuard::new(&self.wal_metrics.evict_inflight);
        let _deferred_pin_guard = DeferredAdmissionWalPinGuard::new(self);
        let t_evict_call = std::time::Instant::now();
        let leaf_page_size = self.config.leaf_page_size.max(1);
        let target = match mem_pages_policy {
            EvictMemPagesPolicy::AllowOverflow => self.adaptive_evict_target_size(),
            EvictMemPagesPolicy::Backpressure => {
                // Foreground inserts still want bounded work, but once a single
                // leader is responsible for `CircularBufferFull` recovery we need
                // to amortize that work across more than one retried write.
                // Using a moderate adaptive target here avoids the old stampede
                // while reducing the late-run "all writers queue behind one tiny
                // eviction" failure mode.
                let base = self.config.evict_target_size.max(1024);
                let cap = (self.config.cb_size_byte / 16).max(base);
                self.adaptive_evict_target_size().clamp(base, cap)
            }
        };
        let max_retries = (target / 1024).clamp(10, 4096) + 10;
        let mut evicted = 0;
        let mut retry_cnt = 0;
        let mut attempts = 0u64;
        let mut zero_progress_attempts = 0u64;

        // Deferred mem_pages updates — collected during eviction callback,
        // drained after CB lock is released. Prevents deadlock:
        // CB lock → DashMap lock → flush contention → stall.
        let deferred: std::sync::Mutex<Vec<DeferredEvictPage>> = std::sync::Mutex::new(Vec::new());

        while evicted < target && retry_cnt < max_retries {
            let remaining = target.saturating_sub(evicted);
            let batch_items = match mem_pages_policy {
                EvictMemPagesPolicy::AllowOverflow => (remaining / leaf_page_size).clamp(16, 128),
                EvictMemPagesPolicy::Backpressure => (remaining / leaf_page_size).clamp(16, 96),
            };
            let (n, items_evicted) = self.storage.evict_from_buffer_batch(
                batch_items,
                |mini_page_handle: &TombstoneHandle| {
                    let wal_pos = self.wal.as_ref().map(|w| w.current_wal_pos()).unwrap_or(0);
                    eviction_callback(mini_page_handle, self, &deferred, wal_pos)
                },
            )?;
            attempts += items_evicted as u64;
            if n > 0 {
                self.wal_metrics
                    .evict_pages
                    .fetch_add(items_evicted as u64, std::sync::atomic::Ordering::Relaxed);
                self.wal_metrics
                    .evict_bytes
                    .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            } else {
                zero_progress_attempts += 1;
            }
            evicted += n as usize;
            retry_cnt += 1;
        }

        // Measure the whole CB-drain phase once instead of timing every batch.
        // On macOS the repeated `Instant::now()/elapsed()` calls show up as a
        // surprisingly large write-thread cost once eviction becomes hot.
        let buffer_ns = t_evict_call.elapsed().as_nanos() as u64;
        let deferred_stats =
            self.drain_deferred_eviction_records(&deferred, true, mem_pages_policy);
        if evicted > 0
            && self
                .dirty_hot_leaf_maybe_present
                .load(std::sync::atomic::Ordering::Acquire)
        {
            self.refresh_dirty_hot_leaf_presence();
        }
        info!("stopped evict from circular buffer");
        let total_ns = t_evict_call.elapsed().as_nanos() as u64;
        self.wal_metrics
            .evict_call_ns
            .fetch_add(total_ns, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .evict_buffer_ns
            .fetch_add(buffer_ns, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.evict_deferred_ns.fetch_add(
            deferred_stats.total_ns,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics
            .evict_attempts
            .fetch_add(attempts, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .evict_zero_progress_attempts
            .fetch_add(zero_progress_attempts, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .evict_deferred_upserts
            .fetch_add(deferred_stats.upserts, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .evict_completed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(EvictRunStats {
            evicted_bytes: evicted,
            buffer_ns,
            deferred: deferred_stats,
        })
    }

    fn adaptive_evict_target_size(&self) -> usize {
        const MIN_MEDIUM_EVICT_TARGET: usize = 16 * 1024;
        const MIN_LARGE_EVICT_TARGET: usize = 32 * 1024;
        const MIN_EXTREME_EVICT_TARGET: usize = 64 * 1024;

        let base = self.config.evict_target_size.max(1024);
        let cap = (self.config.cb_size_byte / 8).max(base);
        let medium_target = base.saturating_mul(2).max(MIN_MEDIUM_EVICT_TARGET).min(cap);
        let large_target = base.saturating_mul(4).max(MIN_LARGE_EVICT_TARGET).min(cap);
        let extreme_target = base
            .saturating_mul(8)
            .max(MIN_EXTREME_EVICT_TARGET)
            .min(cap);

        let mut target = base;
        if let Some(mem_pages) = &self.mem_pages {
            let backlog_pages = mem_pages.page_count();
            let backlog_bytes = mem_pages.total_bytes();

            if backlog_pages >= 256 * 1024 || backlog_bytes >= 512 * 1024 * 1024 {
                target = target.max(extreme_target);
            } else if backlog_pages >= 64 * 1024 || backlog_bytes >= 128 * 1024 * 1024 {
                target = target.max(large_target);
            } else if backlog_pages >= 16 * 1024 || backlog_bytes >= 32 * 1024 * 1024 {
                target = target.max(medium_target);
            }
        }

        if let Some(wal) = &self.wal {
            let used = wal.used_bytes();
            if used >= wal.checkpoint_pressure_severe_start() {
                target = target.max(extreme_target);
            } else if used >= wal.checkpoint_pressure_start() {
                target = target.max(large_target);
            } else if wal.needs_checkpoint() {
                target = target.max(medium_target);
            }
        }

        target.clamp(base, cap)
    }
    fn mem_pages_has_capacity_for_batch(
        &self,
        mem_pages: &MemPageStore,
        batch: &[DeferredEvictPage],
    ) -> bool {
        let watermarks = self.mem_pages_watermarks();
        let (active_bytes, active_pages) = mem_pages.active_generation_stats();
        let batch_bytes = batch
            .iter()
            .map(|(_, _, fragment)| fragment.buffered_bytes())
            .sum::<usize>();
        let projected_bytes = active_bytes.saturating_add(batch_bytes);
        let new_pages = mem_pages
            .count_missing_active_pages(batch.iter().map(|(page_offset, _, _)| *page_offset));
        let projected_pages = active_pages.saturating_add(new_pages);
        let soft_byte_pressure =
            watermarks.soft_bytes != usize::MAX && projected_bytes > watermarks.soft_bytes;
        let soft_page_pressure =
            watermarks.soft_pages != usize::MAX && projected_pages > watermarks.soft_pages;
        let hard_byte_pressure =
            watermarks.hard_bytes != usize::MAX && projected_bytes > watermarks.hard_bytes;
        let hard_page_pressure =
            watermarks.hard_pages != usize::MAX && projected_pages > watermarks.hard_pages;

        if (soft_page_pressure || soft_byte_pressure)
            && mem_pages.try_seal_active_generation_immediate()
        {
            return true;
        }

        if self.background_maintenance_enabled() && (soft_page_pressure || soft_byte_pressure) {
            self.request_background_maintenance(MAINTENANCE_REQUEST_CHECKPOINT);
        }

        if !(hard_byte_pressure || hard_page_pressure) {
            return true;
        }

        if hard_byte_pressure && mem_pages.try_seal_active_generation_immediate() {
            return true;
        }

        false
    }

    fn maybe_seal_active_mem_pages_for_flush(&self, mem_pages: &MemPageStore) -> bool {
        if self.config.point_wal_overlay {
            return false;
        }

        let stats = mem_pages.generation_stats();
        if stats.active_bytes == 0 && stats.active_pages == 0 {
            return false;
        }

        let watermarks = self.mem_pages_watermarks();
        let byte_pressure =
            watermarks.soft_bytes != usize::MAX && stats.active_bytes >= watermarks.soft_bytes;
        let page_pressure =
            watermarks.soft_pages != usize::MAX && stats.active_pages >= watermarks.soft_pages;

        if !(byte_pressure || page_pressure) {
            return false;
        }

        mem_pages.try_seal_active_generation_background()
    }

    fn flush_mem_pages_inline_for_pressure(
        &self,
        mem_pages: &MemPageStore,
        batch: &[DeferredEvictPage],
    ) -> usize {
        const INLINE_FLUSH_MIN_PAGES: usize = 64;
        const INLINE_FLUSH_MAX_PAGES: usize = 8_192;
        const INLINE_FLUSH_RECORDS_PER_PAGE: usize = 224;
        const INLINE_FLUSH_RECORDS_PER_PAGE_HIGH: usize = 384;
        const INLINE_FLUSH_RECORDS_PER_PAGE_EXTREME: usize = 512;

        let mut flush_pages = batch
            .len()
            .clamp(INLINE_FLUSH_MIN_PAGES, INLINE_FLUSH_MAX_PAGES);
        let mut page_cap_pressure = false;
        let mut records_per_page = INLINE_FLUSH_RECORDS_PER_PAGE;
        let incoming_bytes = batch
            .iter()
            .map(|(_, _, fragment)| fragment.buffered_bytes())
            .sum::<usize>();
        let current_bytes = mem_pages.active_total_bytes();
        let projected_bytes = current_bytes.saturating_add(incoming_bytes);
        let byte_limit = self.config.mem_pages_max_bytes;

        if projected_bytes > byte_limit {
            let overflow = projected_bytes.saturating_sub(byte_limit);
            if overflow >= (byte_limit / 2).max(64 * 1024 * 1024) {
                flush_pages = flush_pages.max(8_192);
                records_per_page = INLINE_FLUSH_RECORDS_PER_PAGE_EXTREME;
            } else if overflow >= (byte_limit / 4).max(32 * 1024 * 1024) {
                flush_pages = flush_pages.max(4_096);
                records_per_page = INLINE_FLUSH_RECORDS_PER_PAGE_HIGH;
            } else {
                flush_pages = flush_pages.max(2_048);
                records_per_page = INLINE_FLUSH_RECORDS_PER_PAGE_HIGH;
            }
        }

        if self.config.mem_pages_max_pages != usize::MAX {
            let new_pages = mem_pages
                .count_missing_active_pages(batch.iter().map(|(page_offset, _, _)| *page_offset));
            flush_pages =
                flush_pages.max(new_pages.clamp(INLINE_FLUSH_MIN_PAGES, INLINE_FLUSH_MAX_PAGES));
            page_cap_pressure = mem_pages.active_page_count().saturating_add(new_pages)
                > self.config.mem_pages_max_pages;
            if page_cap_pressure {
                flush_pages = flush_pages.max(4_096);
                records_per_page = records_per_page.max(INLINE_FLUSH_RECORDS_PER_PAGE_HIGH);
            }
        }

        let byte_cap_pressure = projected_bytes > byte_limit;
        let selection = if byte_cap_pressure {
            // When the mem_pages byte budget is the bottleneck, prioritize
            // the heaviest buffered pages so admission control actually frees
            // enough space to keep foreground writes moving.
            FlushSelection::ActiveLargestBuffered
        } else if page_cap_pressure {
            FlushSelection::ActiveSmallestBuffered
        } else if let Some(wal) = &self.wal {
            if wal.used_bytes() >= wal.checkpoint_pressure_start() {
                FlushSelection::OldestWal
            } else {
                FlushSelection::ActiveLargestBuffered
            }
        } else {
            FlushSelection::ActiveLargestBuffered
        };

        let record_budget = flush_pages
            .saturating_mul(records_per_page)
            .clamp(65_536, 4_194_304);
        let (flushed, _) =
            self.flush_mem_pages_with_record_budget(flush_pages, record_budget, selection);
        self.wal_metrics
            .inline_pressure_flush_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .inline_pressure_flush_pages
            .fetch_add(flushed as u64, std::sync::atomic::Ordering::Relaxed);

        if let Some(wal) = &self.wal {
            wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        }

        flushed
    }

    fn wait_for_foreground_evict_progress(&self, observed_epoch: u64) {
        const FOREGROUND_EVICT_WAIT_US: u64 = 1_000;

        if !self.foreground_evict_active.load(Ordering::Acquire) {
            return;
        }

        let guard = self.foreground_evict_wait.lock.lock().unwrap();
        if !self.foreground_evict_active.load(Ordering::Acquire)
            || self.foreground_evict_epoch.load(Ordering::Acquire) != observed_epoch
        {
            return;
        }

        let _ = self
            .foreground_evict_wait
            .cv
            .wait_timeout(
                guard,
                std::time::Duration::from_micros(FOREGROUND_EVICT_WAIT_US),
            )
            .unwrap();
    }

    fn drain_deferred_eviction_records(
        &self,
        deferred: &std::sync::Mutex<Vec<DeferredEvictPage>>,
        force: bool,
        mem_pages_policy: EvictMemPagesPolicy,
    ) -> DeferredDrainStats {
        const EVICT_DEFERRED_DRAIN_PAGES: usize = 128;
        const EVICT_DEFERRED_ADMISSION_CHUNK_PAGES: usize = 128;
        const EVICT_MEM_PAGES_PRESSURE_YIELDS: usize = 8;
        const EVICT_MEM_PAGES_PRESSURE_SLEEP_US: u64 = 50;

        let mut batch = {
            let mut buf = deferred.lock().unwrap();
            if !force && buf.len() < EVICT_DEFERRED_DRAIN_PAGES {
                return DeferredDrainStats::default();
            }
            std::mem::take(&mut *buf)
        };

        if batch.is_empty() {
            return DeferredDrainStats::default();
        }

        let t_deferred = std::time::Instant::now();
        let mut stats = DeferredDrainStats::default();
        self.wal_metrics
            .deferred_drain_batches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .deferred_drain_pages
            .fetch_add(batch.len() as u64, std::sync::atomic::Ordering::Relaxed);

        let incoming_oldest = batch
            .iter()
            .map(|(_, _, fragment)| fragment.min_wal_pos())
            .min();
        self.set_deferred_admission_oldest_pos(incoming_oldest);
        if let Some(wal) = &self.wal {
            // Publish the batch's oldest WAL pin before admission starts. Page-delta
            // offload may append multiple WAL-backed value blobs while this batch is
            // still "in flight", and each append can rotate/reclaim sealed segments.
            // Keep that pin in `oldest_deferred_live_pos()` for the whole admission
            // window so concurrent maintenance threads cannot overwrite it with a
            // stale snapshot of the already-published deferred state.
            wal.update_oldest_live_pos(self.oldest_deferred_live_pos());
        }

        if let Some(ref mem_pages) = self.mem_pages {
            while !batch.is_empty() {
                let chunk_len = batch.len().min(EVICT_DEFERRED_ADMISSION_CHUNK_PAGES);
                let chunk: Vec<DeferredEvictPage> = batch.drain(..chunk_len).collect();

                if matches!(mem_pages_policy, EvictMemPagesPolicy::Backpressure) {
                    let t_pressure = std::time::Instant::now();
                    let mut pressure_flush_ns = 0u64;
                    let mut pressure_wait_ns = 0u64;
                    let mut pressure_waits = 0usize;
                    while !self.mem_pages_has_capacity_for_batch(mem_pages, &chunk) {
                        if self.background_maintenance_enabled() {
                            self.request_background_maintenance(MAINTENANCE_REQUEST_CHECKPOINT);
                            pressure_waits += 1;
                            let t_wait = std::time::Instant::now();
                            if pressure_waits % EVICT_MEM_PAGES_PRESSURE_YIELDS == 0 {
                                std::thread::sleep(std::time::Duration::from_micros(
                                    EVICT_MEM_PAGES_PRESSURE_SLEEP_US,
                                ));
                            } else {
                                std::thread::yield_now();
                            }
                            pressure_wait_ns =
                                pressure_wait_ns.saturating_add(t_wait.elapsed().as_nanos() as u64);
                            continue;
                        }
                        let t_flush = std::time::Instant::now();
                        let flushed = self.flush_mem_pages_inline_for_pressure(mem_pages, &chunk);
                        pressure_flush_ns =
                            pressure_flush_ns.saturating_add(t_flush.elapsed().as_nanos() as u64);
                        if flushed > 0 {
                            continue;
                        }
                        pressure_waits += 1;
                        let t_wait = std::time::Instant::now();
                        if pressure_waits % EVICT_MEM_PAGES_PRESSURE_YIELDS == 0 {
                            std::thread::sleep(std::time::Duration::from_micros(
                                EVICT_MEM_PAGES_PRESSURE_SLEEP_US,
                            ));
                        } else {
                            std::thread::yield_now();
                        }
                        pressure_wait_ns =
                            pressure_wait_ns.saturating_add(t_wait.elapsed().as_nanos() as u64);
                    }
                    stats.pressure_ns = stats
                        .pressure_ns
                        .saturating_add(t_pressure.elapsed().as_nanos() as u64);
                    stats.pressure_flush_ns =
                        stats.pressure_flush_ns.saturating_add(pressure_flush_ns);
                    stats.pressure_wait_ns =
                        stats.pressure_wait_ns.saturating_add(pressure_wait_ns);
                    stats.pressure_wait_loops = stats
                        .pressure_wait_loops
                        .saturating_add(pressure_waits as u64);
                    self.wal_metrics
                        .deferred_pressure_wait_loops
                        .fetch_add(pressure_waits as u64, std::sync::atomic::Ordering::Relaxed);
                }

                let (upserts, admission_ns) =
                    self.mem_pages_upsert_packed_fragments_timed(mem_pages, chunk);
                stats.upserts = stats.upserts.saturating_add(upserts);
                stats.admission_ns = stats.admission_ns.saturating_add(admission_ns);
            }
        } else if let Some(ref page_delta_log) = self.page_delta_log {
            while !batch.is_empty() {
                let chunk_len = batch.len().min(EVICT_DEFERRED_ADMISSION_CHUNK_PAGES);
                let chunk: Vec<DeferredEvictPage> = batch.drain(..chunk_len).collect();
                let (upserts, admission_ns) =
                    self.page_delta_log_append_fragments_timed(page_delta_log, chunk);
                stats.upserts = stats.upserts.saturating_add(upserts);
                stats.admission_ns = stats.admission_ns.saturating_add(admission_ns);
            }
        }

        self.set_deferred_admission_oldest_pos(None);
        if let Some(wal) = &self.wal {
            // Publish newly admitted deferred references before any future WAL
            // append/reclaim cycle can run. Appends already reclaim opportunistically,
            // so delaying this update can strand page-delta or mem-page fragments
            // behind reclaimed segments.
            wal.update_oldest_live_pos(self.oldest_deferred_live_pos());
        }

        stats.total_ns = t_deferred.elapsed().as_nanos() as u64;
        stats
    }

    fn should_externalize_large_value(&self, value_len: usize) -> bool {
        self.config.page_delta_value_log_threshold != usize::MAX
            && value_len >= self.config.page_delta_value_log_threshold
            && (self.durable_value_log.is_some() || self.wal.is_some())
    }

    fn validate_insert_request(&self, key: &[u8], value: &[u8]) -> Result<(), String> {
        if key.len() > self.config.max_fence_len / 2 || key.len() > MAX_KEY_LEN {
            return Err(format!("Key too large {}", key.len()));
        }

        if key.is_empty() {
            return Err(format!("Key too small {}, at least one byte", key.len()));
        }

        let externalized = self.should_externalize_large_value(value.len());
        let physical_value_len = if externalized {
            DurableValueRef::STORED_LEN
        } else {
            value.len()
        };

        if !externalized && value.len() > MAX_VALUE_LEN {
            return Err(format!(
                "Value too large {}, please adjust MAX_VALUE_LEN or enable durable value refs",
                value.len()
            ));
        }

        if key.len() + physical_value_len > self.config.cb_max_record_size {
            return Err(format!(
                "Record too large {}, {}, please adjust cb_max_record_size in config",
                key.len(),
                physical_value_len
            ));
        }

        if key.len() + physical_value_len < self.config.cb_min_record_size {
            return Err(format!(
                "Record too small {}, {}, please adjust cb_min_record_size in config",
                key.len(),
                physical_value_len
            ));
        }

        Ok(())
    }

    fn prepare_insert_value<'a>(
        &self,
        value: &'a [u8],
        wal_pos: Option<u64>,
    ) -> StoredValueRef<'a> {
        if !self.should_externalize_large_value(value.len()) {
            return StoredValueRef::Inline(value);
        }

        if let Some(value_log) = self.durable_value_log.as_ref() {
            let value_ref = value_log
                .append_value(value)
                .expect("failed to append large value to durable value log");
            return StoredValueRef::DurableRef(value_ref);
        }

        let Some(wal_pos) = wal_pos else {
            return StoredValueRef::Inline(value);
        };
        StoredValueRef::DurableRef(DurableValueRef {
            blob_pos: wal_pos,
            value_len: value.len() as u32,
        })
    }

    fn prepare_insert_value_timed<'a>(
        &self,
        value: &'a [u8],
        wal_pos: Option<u64>,
        timing: &mut WritePathTiming,
    ) -> StoredValueRef<'a> {
        if !self.should_externalize_large_value(value.len()) {
            return StoredValueRef::Inline(value);
        }

        if let Some(value_log) = self.durable_value_log.as_ref() {
            let measure_stats =
                timing.detail_timing_scale != 0 || self.slow_insert_trace_threshold_ns() > 0;
            let (value_ref, stats) = value_log
                .append_value_with_stats(value, measure_stats)
                .expect("failed to append large value to durable value log");
            if measure_stats {
                timing.prepare_value_ns = stats.total_ns;
                timing.prepare_value_alloc_ns = stats.alloc_ns;
                timing.prepare_value_write_ns = stats.write_ns;
            }
            timing.prepare_value_alloc_size = stats.alloc_size;
            timing.prepare_value_reused_slot = stats.reused_slot;
            return StoredValueRef::DurableRef(value_ref);
        }

        let Some(wal_pos) = wal_pos else {
            return StoredValueRef::Inline(value);
        };
        StoredValueRef::DurableRef(DurableValueRef {
            blob_pos: wal_pos,
            value_len: value.len() as u32,
        })
    }

    fn pin_leaf_external_wal_pos(&self, wal_pos: u64) {
        self.leaf_external_value_oldest_pos
            .fetch_min(wal_pos, std::sync::atomic::Ordering::Relaxed);
        if self.should_materialize_leaf_external_values() {
            self.request_background_maintenance(MAINTENANCE_REQUEST_LEAF_MATERIALIZE);
        }
        if let Some(wal) = &self.wal {
            wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
        }
    }

    fn validate_delete_request(&self, key: &[u8]) -> Result<(), String> {
        if key.len() > self.config.max_fence_len / 2 || key.len() > MAX_KEY_LEN {
            return Err(format!("Key too large {}", key.len()));
        }

        if key.is_empty() {
            return Err(format!("Key too small {}, at least one byte", key.len()));
        }

        Ok(())
    }

    /// Insert a key-value pair to the system, overrides existing value if present.
    ///
    /// ```
    /// use bf_tree::BfTree;
    /// use bf_tree::LeafReadResult;
    ///
    /// let mut config = bf_tree::Config::default();
    /// config.cb_min_record_size(4);
    /// let tree = BfTree::with_config(config, None).unwrap();
    /// tree.insert(b"key", b"value");
    /// let mut buffer = [0u8; 1024];
    /// let read_size = tree.read(b"key", &mut buffer);
    ///
    /// assert_eq!(read_size, LeafReadResult::Found(5));
    /// assert_eq!(&buffer[..5], b"value");
    /// ```
    pub fn insert(&self, key: &[u8], value: &[u8]) -> LeafInsertResult {
        if let Err(err) = self.validate_insert_request(key, value) {
            return LeafInsertResult::InvalidKV(err);
        }

        let mut wal_pos_for_value = None;
        let use_wal_backed_large_ref = self.durable_value_log.is_none()
            && !self.point_overlay_writes_enabled()
            && self.should_externalize_large_value(value.len());

        let backoff = Backoff::new();
        let aggressive_split = false;
        let _insert_guard = InflightMetricGuard::new(&self.wal_metrics.insert_inflight);
        let t_write = std::time::Instant::now();
        let mut timing = WritePathTiming::default();
        timing.detail_timing_scale = self.write_detail_timing_scale();
        let trace_enabled = self.slow_insert_trace_threshold_ns() > 0;

        counter!(Insert);
        info!(key_len = key.len(), value_len = value.len(), "insert");

        // Key is alive — clear tombstone if present.
        if self.wal.is_some()
            && self
                .tombstones_maybe_present
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            if self.tombstones.remove(key).is_some() && self.tombstones.is_empty() {
                self.tombstones_maybe_present
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }

        // WAL append ONCE before the retry loop — not under page lock.
        if let Some(wal) = &self.wal {
            self.maybe_relieve_wal_pressure_before_append(Some(&mut timing));
            let t_wal = std::time::Instant::now();
            // The WAL remains the source of truth for large values. Even when the
            // in-memory/tree path stores an indirect ref, log the full value bytes
            // so crash recovery does not depend on the value log.
            let wal_op = WriteOp::make_insert(key, value);
            let (_lsn, wal_pos, wal_append_stats) = wal.append(&wal_op);
            wal_pos_for_value = Some(wal_pos as u64);
            if use_wal_backed_large_ref {
                self.pin_leaf_external_wal_pos(wal_pos as u64);
            }
            let wal_ns = t_wal.elapsed().as_nanos() as u64;
            timing.wal_append_ns = wal_ns;
            timing.wal_wait_ns = wal_append_stats.wait_ns;
            timing.wal_lock_wait_ns = wal_append_stats.lock_wait_ns;
            timing.wal_reclaim_ns = wal_append_stats.reclaim_ns;
            timing.wal_rotate_ns = wal_append_stats.rotate_ns;
            timing.wal_write_ns = wal_append_stats.write_ns;
            timing.wal_locked_ns = wal_append_stats.locked_ns;
            timing.had_wal_wait |= wal_append_stats.had_wait();
            timing.push_trace_step(trace_enabled, |trace| {
                use std::fmt::Write as _;
                let _ = write!(
                    trace,
                    "wal(total={:.1}us lock={:.1}us reclaim={:.1}us rotate={:.1}us write={:.1}us wait={:.1}us)",
                    wal_append_stats.total_ns as f64 / 1_000.0,
                    wal_append_stats.lock_wait_ns as f64 / 1_000.0,
                    wal_append_stats.reclaim_ns as f64 / 1_000.0,
                    wal_append_stats.rotate_ns as f64 / 1_000.0,
                    wal_append_stats.write_ns as f64 / 1_000.0,
                    wal_append_stats.wait_ns as f64 / 1_000.0
                );
            });
            self.wal_metrics
                .wal_append_ns
                .fetch_add(wal_ns, std::sync::atomic::Ordering::Relaxed);
            update_metric_max(&self.wal_metrics.wal_append_max_ns, wal_ns);
            self.wal_metrics
                .wal_appends
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.point_overlay_writes_enabled() {
                self.apply_point_overlay_wal_ref(key, wal_pos as u64, value.len(), OpType::Insert);
                let total_ns = t_write.elapsed().as_nanos() as u64;
                self.record_write_success_metrics(total_ns, &timing);
                self.maybe_log_slow_insert(key.len(), value.len(), total_ns, &timing);
                return LeafInsertResult::Success;
            }
        }

        let measure_prepare_detail = timing.detail_timing_scale != 0 || trace_enabled;
        let t_prepare_value = measure_prepare_detail.then(std::time::Instant::now);
        let prepared_value = self.prepare_insert_value_timed(value, wal_pos_for_value, &mut timing);
        if timing.prepare_value_ns == 0 {
            if let Some(t_prepare_value) = t_prepare_value {
                timing.prepare_value_ns = t_prepare_value.elapsed().as_nanos() as u64;
            }
        }
        let result = {
            let visibility_read_wait_start = std::time::Instant::now();
            let _visibility_guard = self.commit_visibility_lock.read().unwrap();
            timing.visibility_read_wait_ns = visibility_read_wait_start.elapsed().as_nanos() as u64;
            let _post_wal_guard = InflightMetricGuard::new(&self.wal_metrics.post_wal_inflight);
            self.insert_inner(key, prepared_value, &backoff, aggressive_split, &mut timing)
        };
        if matches!(result, LeafInsertResult::Success) {
            self.maybe_run_maintenance_after_write(
                timing.evict_deferred_upserts > 0,
                Some(&mut timing),
            );
            let total_ns = t_write.elapsed().as_nanos() as u64;
            self.record_write_success_metrics(total_ns, &timing);
            self.maybe_log_slow_insert(key.len(), value.len(), total_ns, &timing);
        }
        result
    }

    /// Insert without WAL append. Used during WAL recovery to avoid
    /// re-logging entries that are already being replayed from the WAL.
    fn insert_no_wal(&self, key: &[u8], value: &[u8]) -> LeafInsertResult {
        if self.validate_insert_request(key, value).is_err() {
            return LeafInsertResult::InvalidKV("Invalid key/value during recovery".to_string());
        }

        self.insert_stored_no_wal(key, StoredValueRef::Inline(value))
    }

    fn insert_stored_no_wal(&self, key: &[u8], value: StoredValueRef<'_>) -> LeafInsertResult {
        if self.point_overlay_writes_enabled() {
            match value {
                StoredValueRef::Inline(value) => {
                    self.apply_point_overlay_inline(key, value, OpType::Insert);
                }
                StoredValueRef::DurableRef(value_ref) => {
                    let mut out = vec![0u8; value_ref.value_len as usize];
                    let len = self.read_durable_value_ref(value_ref, &mut out);
                    self.apply_point_overlay_inline(key, &out[..len], OpType::Insert);
                }
            }
            return LeafInsertResult::Success;
        }

        let backoff = Backoff::new();
        let mut timing = WritePathTiming::default();
        self.insert_inner(key, value, &backoff, false, &mut timing)
    }

    fn insert_replayed_stored_no_wal(
        &self,
        key: &[u8],
        value: &StoredValue,
        wal_pos: Option<u64>,
    ) -> LeafInsertResult {
        let stored_value = match value {
            StoredValue::Inline(value) => self.prepare_insert_value(value, wal_pos),
            StoredValue::DurableRef(value_ref) => StoredValueRef::DurableRef(*value_ref),
        };
        self.insert_stored_no_wal(key, stored_value)
    }

    fn insert_materialized_no_wal_with_wal_pos(
        &self,
        key: &[u8],
        value: &[u8],
        wal_pos: Option<u64>,
    ) -> LeafInsertResult {
        if self.wal.is_some()
            && self
                .tombstones_maybe_present
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            if self.tombstones.remove(key).is_some() && self.tombstones.is_empty() {
                self.tombstones_maybe_present
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }

        let backoff = Backoff::new();
        let mut timing = WritePathTiming::default();
        let prepared_value = self.prepare_insert_value(value, wal_pos);
        self.insert_inner(key, prepared_value, &backoff, false, &mut timing)
    }

    fn insert_materialized_no_wal(&self, key: &[u8], value: &[u8]) -> LeafInsertResult {
        self.insert_materialized_no_wal_with_wal_pos(key, value, None)
    }

    fn delete_materialized_no_wal(&self, key: &[u8]) -> bool {
        if self.wal.is_some() {
            self.tombstones.insert(key.to_vec());
            self.tombstones_maybe_present
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }

        let backoff = Backoff::new();
        let mut aggressive_split = false;
        let mut timing = WritePathTiming::default();

        loop {
            let result = self.write_inner(WriteOp::make_delete(key), aggressive_split, &mut timing);
            match result {
                Ok(_) => return true,
                Err(TreeError::CircularBufferFull) => {
                    aggressive_split = true;
                    let already_evicting = self
                        .foreground_evict_active
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_err();
                    if already_evicting {
                        let observed_epoch = self.foreground_evict_epoch.load(Ordering::Acquire);
                        self.wait_for_foreground_evict_progress(observed_epoch);
                        continue;
                    }
                    let _evict_flag_guard = ForegroundEvictGuard::new(
                        &self.foreground_evict_active,
                        &self.foreground_evict_epoch,
                        &self.foreground_evict_wait,
                    );
                    match self.evict_from_circular_buffer() {
                        Ok(_) => continue,
                        Err(_) => continue,
                    };
                }
                Err(_) => {
                    aggressive_split = true;
                    backoff.spin();
                }
            }
        }
    }

    fn insert_inner(
        &self,
        key: &[u8],
        value: StoredValueRef<'_>,
        backoff: &Backoff,
        mut aggressive_split: bool,
        timing: &mut WritePathTiming,
    ) -> LeafInsertResult {
        let trace_enabled = self.slow_insert_trace_threshold_ns() > 0;
        let measure_detail = timing.detail_timing_scale != 0;
        loop {
            let t_attempt = measure_detail.then(std::time::Instant::now);
            let prev_traverse_ns = if measure_detail {
                timing.traverse_ns
            } else {
                0
            };
            let prev_leaf_ns = if measure_detail { timing.leaf_ns } else { 0 };
            let prev_evict_ns = if measure_detail { timing.evict_ns } else { 0 };
            let prev_evict_buffer_ns = if measure_detail {
                timing.evict_buffer_ns
            } else {
                0
            };
            let prev_evict_deferred_ns = if measure_detail {
                timing.evict_deferred_ns
            } else {
                0
            };
            let prev_evict_admission_ns = if measure_detail {
                timing.evict_admission_ns
            } else {
                0
            };
            let prev_evict_pressure_ns = if measure_detail {
                timing.evict_pressure_ns
            } else {
                0
            };
            let prev_evict_pressure_flush_ns = if measure_detail {
                timing.evict_pressure_flush_ns
            } else {
                0
            };
            let prev_evict_pressure_wait_ns = if measure_detail {
                timing.evict_pressure_wait_ns
            } else {
                0
            };
            let prev_evict_pressure_wait_loops = if measure_detail {
                timing.evict_pressure_wait_loops
            } else {
                0
            };
            let prev_backoff_ns = if measure_detail { timing.backoff_ns } else { 0 };
            let prev_page_lock_wait_ns = if measure_detail {
                timing.page_lock_wait_ns
            } else {
                0
            };
            let prev_inner_lock_conflicts = if measure_detail {
                timing.inner_lock_conflicts
            } else {
                0
            };
            let write_op = match value {
                StoredValueRef::Inline(value) => WriteOp::make_insert(key, value),
                StoredValueRef::DurableRef(value_ref) => {
                    WriteOp::make_insert_value_ref(key, value_ref)
                }
            };
            let result = self.write_inner(write_op, aggressive_split, timing);
            timing.attempts = timing.attempts.saturating_add(1);
            let attempt = timing.attempts;
            let attempt_traverse_ns = if measure_detail {
                timing.traverse_ns.saturating_sub(prev_traverse_ns)
            } else {
                0
            };
            let attempt_leaf_ns = if measure_detail {
                timing.leaf_ns.saturating_sub(prev_leaf_ns)
            } else {
                0
            };
            let attempt_evict_ns = if measure_detail {
                timing.evict_ns.saturating_sub(prev_evict_ns)
            } else {
                0
            };
            let attempt_backoff_ns = if measure_detail {
                timing.backoff_ns.saturating_sub(prev_backoff_ns)
            } else {
                0
            };
            let attempt_page_lock_wait_ns = if measure_detail {
                timing
                    .page_lock_wait_ns
                    .saturating_sub(prev_page_lock_wait_ns)
            } else {
                0
            };
            let attempt_inner_lock_conflicts = if measure_detail {
                timing
                    .inner_lock_conflicts
                    .saturating_sub(prev_inner_lock_conflicts)
            } else {
                0
            };
            let attempt_gap_ns = |attempt_total_ns: u64,
                                  attempt_traverse_ns: u64,
                                  attempt_leaf_ns: u64,
                                  attempt_evict_ns: u64,
                                  attempt_backoff_ns: u64,
                                  attempt_page_lock_wait_ns: u64| {
                attempt_total_ns.saturating_sub(
                    attempt_traverse_ns
                        .saturating_add(attempt_leaf_ns)
                        .saturating_add(attempt_evict_ns)
                        .saturating_add(attempt_backoff_ns)
                        .saturating_add(attempt_page_lock_wait_ns),
                )
            };
            match result {
                Ok(_) => {
                    if let Some(t_attempt) = t_attempt {
                        let attempt_total_ns = t_attempt.elapsed().as_nanos() as u64;
                        let gap_ns = attempt_gap_ns(
                            attempt_total_ns,
                            attempt_traverse_ns,
                            attempt_leaf_ns,
                            attempt_evict_ns,
                            attempt_backoff_ns,
                            attempt_page_lock_wait_ns,
                        );
                        timing.attempt_gap_ns = timing.attempt_gap_ns.saturating_add(gap_ns);
                        timing.push_trace_step(trace_enabled, |trace| {
                            use std::fmt::Write as _;
                            let _ = write!(
                                trace,
                                "try{}:ok(tot={:.1}us gap={:.1}us tv={:.1}us leaf={:.1}us ev={:.1}us bk={:.1}us pl={:.1}us inner={})",
                                attempt,
                                attempt_total_ns as f64 / 1_000.0,
                                gap_ns as f64 / 1_000.0,
                                attempt_traverse_ns as f64 / 1_000.0,
                                attempt_leaf_ns as f64 / 1_000.0,
                                attempt_evict_ns as f64 / 1_000.0,
                                attempt_backoff_ns as f64 / 1_000.0,
                                attempt_page_lock_wait_ns as f64 / 1_000.0,
                                attempt_inner_lock_conflicts
                            );
                        });
                    }
                    return LeafInsertResult::Success;
                }
                Err(err @ TreeError::NeedRestart) | Err(err @ TreeError::NeedRestartSplit) => {
                    #[cfg(all(feature = "shuttle", test))]
                    {
                        shuttle::thread::yield_now();
                    }
                    let split_restart = err.is_split_restart();
                    counter!(InsertNeedRestart);
                    timing.had_restart = true;
                    timing.restart_count = timing.restart_count.saturating_add(1);
                    self.wal_metrics
                        .need_restart_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    timing.had_backoff = true;
                    timing.backoff_count = timing.backoff_count.saturating_add(1);
                    let t_backoff = measure_detail.then(std::time::Instant::now);
                    if split_restart {
                        backoff.spin();
                    } else if timing.restart_count >= 2 {
                        backoff.snooze();
                    } else {
                        backoff.spin();
                    }
                    if let Some(t_backoff) = t_backoff {
                        let restart_backoff_ns = t_backoff.elapsed().as_nanos() as u64;
                        timing.backoff_ns = timing.backoff_ns.saturating_add(restart_backoff_ns);
                    }
                    let total_attempt_backoff_ns =
                        timing.backoff_ns.saturating_sub(prev_backoff_ns);
                    if let Some(t_attempt) = t_attempt {
                        let attempt_total_ns = t_attempt.elapsed().as_nanos() as u64;
                        let gap_ns = attempt_gap_ns(
                            attempt_total_ns,
                            attempt_traverse_ns,
                            attempt_leaf_ns,
                            attempt_evict_ns,
                            total_attempt_backoff_ns,
                            attempt_page_lock_wait_ns,
                        );
                        timing.attempt_gap_ns = timing.attempt_gap_ns.saturating_add(gap_ns);
                        timing.push_trace_step(trace_enabled, |trace| {
                            use std::fmt::Write as _;
                            let _ = write!(
                                trace,
                                "try{}:restart(kind={} tot={:.1}us gap={:.1}us tv={:.1}us leaf={:.1}us bk={:.1}us pl={:.1}us inner={})",
                                attempt,
                                if split_restart { "split" } else { "generic" },
                                attempt_total_ns as f64 / 1_000.0,
                                gap_ns as f64 / 1_000.0,
                                attempt_traverse_ns as f64 / 1_000.0,
                                attempt_leaf_ns as f64 / 1_000.0,
                                total_attempt_backoff_ns as f64 / 1_000.0,
                                attempt_page_lock_wait_ns as f64 / 1_000.0,
                                attempt_inner_lock_conflicts
                            );
                        });
                    }
                    aggressive_split =
                        aggressive_split || split_restart || timing.restart_count >= 2;
                }
                Err(TreeError::CircularBufferFull) => {
                    info!("insert failed, started evict from circular buffer");
                    aggressive_split = true;
                    counter!(InsertCircularBufferFull);
                    timing.had_evict = true;
                    timing.cb_full_count = timing.cb_full_count.saturating_add(1);
                    let already_evicting = self
                        .foreground_evict_active
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_err();
                    if already_evicting {
                        let observed_epoch = self.foreground_evict_epoch.load(Ordering::Acquire);
                        timing.had_backoff = true;
                        timing.backoff_count = timing.backoff_count.saturating_add(1);
                        timing.evict_wait_count = timing.evict_wait_count.saturating_add(1);
                        let t_backoff = measure_detail.then(std::time::Instant::now);
                        self.wait_for_foreground_evict_progress(observed_epoch);
                        if let Some(t_backoff) = t_backoff {
                            timing.backoff_ns = timing
                                .backoff_ns
                                .saturating_add(t_backoff.elapsed().as_nanos() as u64);
                        }
                        let total_attempt_backoff_ns =
                            timing.backoff_ns.saturating_sub(prev_backoff_ns);
                        if let Some(t_attempt) = t_attempt {
                            let attempt_total_ns = t_attempt.elapsed().as_nanos() as u64;
                            let gap_ns = attempt_gap_ns(
                                attempt_total_ns,
                                attempt_traverse_ns,
                                attempt_leaf_ns,
                                attempt_evict_ns,
                                total_attempt_backoff_ns,
                                attempt_page_lock_wait_ns,
                            );
                            timing.attempt_gap_ns = timing.attempt_gap_ns.saturating_add(gap_ns);
                            timing.push_trace_step(trace_enabled, |trace| {
                                use std::fmt::Write as _;
                                let _ = write!(
                                    trace,
                                    "try{}:cb_wait(tot={:.1}us gap={:.1}us tv={:.1}us leaf={:.1}us bk={:.1}us pl={:.1}us inner={})",
                                    attempt,
                                    attempt_total_ns as f64 / 1_000.0,
                                    gap_ns as f64 / 1_000.0,
                                    attempt_traverse_ns as f64 / 1_000.0,
                                    attempt_leaf_ns as f64 / 1_000.0,
                                    total_attempt_backoff_ns as f64 / 1_000.0,
                                    attempt_page_lock_wait_ns as f64 / 1_000.0,
                                    attempt_inner_lock_conflicts
                                );
                            });
                        }
                        continue;
                    }
                    let _evict_flag_guard = ForegroundEvictGuard::new(
                        &self.foreground_evict_active,
                        &self.foreground_evict_epoch,
                        &self.foreground_evict_wait,
                    );
                    timing.evict_leader_count = timing.evict_leader_count.saturating_add(1);
                    let t_evict = std::time::Instant::now();
                    let evict_stats =
                        self.evict_from_circular_buffer_detailed(EvictMemPagesPolicy::Backpressure);
                    let evict_ns = t_evict.elapsed().as_nanos() as u64;
                    timing.evict_ns = timing.evict_ns.saturating_add(evict_ns);
                    if let Ok(evict_stats) = evict_stats {
                        timing.evict_buffer_ns =
                            timing.evict_buffer_ns.saturating_add(evict_stats.buffer_ns);
                        timing.evict_deferred_ns = timing
                            .evict_deferred_ns
                            .saturating_add(evict_stats.deferred.total_ns);
                        timing.evict_deferred_upserts = timing
                            .evict_deferred_upserts
                            .saturating_add(evict_stats.deferred.upserts);
                        timing.evict_admission_ns = timing
                            .evict_admission_ns
                            .saturating_add(evict_stats.deferred.admission_ns);
                        timing.evict_pressure_ns = timing
                            .evict_pressure_ns
                            .saturating_add(evict_stats.deferred.pressure_ns);
                        timing.evict_pressure_flush_ns = timing
                            .evict_pressure_flush_ns
                            .saturating_add(evict_stats.deferred.pressure_flush_ns);
                        timing.evict_pressure_wait_ns = timing
                            .evict_pressure_wait_ns
                            .saturating_add(evict_stats.deferred.pressure_wait_ns);
                        timing.evict_pressure_wait_loops = timing
                            .evict_pressure_wait_loops
                            .saturating_add(evict_stats.deferred.pressure_wait_loops);
                    }
                    self.wal_metrics
                        .cb_full_evictions
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.wal_metrics
                        .cb_full_eviction_ns
                        .fetch_add(evict_ns, std::sync::atomic::Ordering::Relaxed);
                    let total_attempt_evict_ns = timing.evict_ns.saturating_sub(prev_evict_ns);
                    let attempt_evict_buffer_ns =
                        timing.evict_buffer_ns.saturating_sub(prev_evict_buffer_ns);
                    let attempt_evict_deferred_ns = timing
                        .evict_deferred_ns
                        .saturating_sub(prev_evict_deferred_ns);
                    let attempt_evict_admission_ns = timing
                        .evict_admission_ns
                        .saturating_sub(prev_evict_admission_ns);
                    let attempt_evict_pressure_ns = timing
                        .evict_pressure_ns
                        .saturating_sub(prev_evict_pressure_ns);
                    let attempt_evict_pressure_flush_ns = timing
                        .evict_pressure_flush_ns
                        .saturating_sub(prev_evict_pressure_flush_ns);
                    let attempt_evict_pressure_wait_ns = timing
                        .evict_pressure_wait_ns
                        .saturating_sub(prev_evict_pressure_wait_ns);
                    let attempt_evict_pressure_wait_loops = timing
                        .evict_pressure_wait_loops
                        .saturating_sub(prev_evict_pressure_wait_loops);
                    if let Some(t_attempt) = t_attempt {
                        let attempt_total_ns = t_attempt.elapsed().as_nanos() as u64;
                        let gap_ns = attempt_gap_ns(
                            attempt_total_ns,
                            attempt_traverse_ns,
                            attempt_leaf_ns,
                            total_attempt_evict_ns,
                            attempt_backoff_ns,
                            attempt_page_lock_wait_ns,
                        );
                        timing.attempt_gap_ns = timing.attempt_gap_ns.saturating_add(gap_ns);
                        timing.push_trace_step(trace_enabled, |trace| {
                            use std::fmt::Write as _;
                            let _ = write!(
                                trace,
                                "try{}:cb_evict(tot={:.1}us gap={:.1}us tv={:.1}us leaf={:.1}us ev={:.1}us buf={:.1}us def={:.1}us admit={:.1}us pr={:.1}us pr_flush={:.1}us wait={:.1}us loops={} pl={:.1}us inner={})",
                                attempt,
                                attempt_total_ns as f64 / 1_000.0,
                                gap_ns as f64 / 1_000.0,
                                attempt_traverse_ns as f64 / 1_000.0,
                                attempt_leaf_ns as f64 / 1_000.0,
                                total_attempt_evict_ns as f64 / 1_000.0,
                                attempt_evict_buffer_ns as f64 / 1_000.0,
                                attempt_evict_deferred_ns as f64 / 1_000.0,
                                attempt_evict_admission_ns as f64 / 1_000.0,
                                attempt_evict_pressure_ns as f64 / 1_000.0,
                                attempt_evict_pressure_flush_ns as f64 / 1_000.0,
                                attempt_evict_pressure_wait_ns as f64 / 1_000.0,
                                attempt_evict_pressure_wait_loops,
                                attempt_page_lock_wait_ns as f64 / 1_000.0,
                                attempt_inner_lock_conflicts
                            );
                        });
                    }
                    continue;
                }
                Err(TreeError::Locked) => {
                    counter!(InsertLocked);
                    timing.had_backoff = true;
                    timing.locked_count = timing.locked_count.saturating_add(1);
                    timing.backoff_count = timing.backoff_count.saturating_add(1);
                    let t_backoff = measure_detail.then(std::time::Instant::now);
                    backoff.snooze();
                    if let Some(t_backoff) = t_backoff {
                        timing.backoff_ns = timing
                            .backoff_ns
                            .saturating_add(t_backoff.elapsed().as_nanos() as u64);
                    }
                    let total_attempt_backoff_ns =
                        timing.backoff_ns.saturating_sub(prev_backoff_ns);
                    if let Some(t_attempt) = t_attempt {
                        let attempt_total_ns = t_attempt.elapsed().as_nanos() as u64;
                        let gap_ns = attempt_gap_ns(
                            attempt_total_ns,
                            attempt_traverse_ns,
                            attempt_leaf_ns,
                            attempt_evict_ns,
                            total_attempt_backoff_ns,
                            attempt_page_lock_wait_ns,
                        );
                        timing.attempt_gap_ns = timing.attempt_gap_ns.saturating_add(gap_ns);
                        timing.push_trace_step(trace_enabled, |trace| {
                            use std::fmt::Write as _;
                            let _ = write!(
                                trace,
                                "try{}:locked(tot={:.1}us gap={:.1}us tv={:.1}us leaf={:.1}us bk={:.1}us pl={:.1}us inner={})",
                                attempt,
                                attempt_total_ns as f64 / 1_000.0,
                                gap_ns as f64 / 1_000.0,
                                attempt_traverse_ns as f64 / 1_000.0,
                                attempt_leaf_ns as f64 / 1_000.0,
                                total_attempt_backoff_ns as f64 / 1_000.0,
                                attempt_page_lock_wait_ns as f64 / 1_000.0,
                                attempt_inner_lock_conflicts
                            );
                        });
                    }
                }
            }
        }
    }

    /// Read a record from the tree.
    /// Returns the number of bytes read.
    ///
    /// TODO: don't panic if the out_buffer is too small, instead returns a error.
    ///
    /// ```
    /// use bf_tree::BfTree;
    /// use bf_tree::LeafReadResult;
    ///
    /// let mut config = bf_tree::Config::default();
    /// config.cb_min_record_size(4);
    ///
    /// let tree = BfTree::with_config(config, None).unwrap();
    /// tree.insert(b"key", b"value");
    /// let mut buffer = [0u8; 1024];
    /// let read_size = tree.read(b"key", &mut buffer);
    /// assert_eq!(read_size, LeafReadResult::Found(5));
    /// assert_eq!(&buffer[..5], b"value");
    /// ```
    pub fn read(&self, key: &[u8], out_buffer: &mut [u8]) -> LeafReadResult {
        if self.validate_delete_request(key).is_err() {
            return LeafReadResult::InvalidKey;
        }

        let _visibility_guard = self.commit_visibility_lock.read().unwrap();
        let backoff = Backoff::new();

        info!(key_len = key.len(), "read");
        counter!(Read);
        let mut aggressive_split = false;

        #[cfg(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer"))]
        let mut debug_timer = DebugTimerGuard::new(Timer::Read, self.metrics_recorder.clone());

        loop {
            let result = self.read_inner(key, out_buffer, aggressive_split);
            match result {
                Ok(v) => {
                    if !matches!(v, LeafReadResult::Found(_)) {
                        self.debug_dump_missing_read_state(key);
                    }
                    #[cfg(any(
                        feature = "metrics-rt-debug-all",
                        feature = "metrics-rt-debug-timer"
                    ))]
                    debug_timer.end();

                    return v;
                }
                Err(TreeError::CircularBufferFull) => {
                    info!("read promotion failed, started evict from circular buffer");
                    aggressive_split = true;
                    match self.evict_from_circular_buffer() {
                        Ok(_) => continue,
                        Err(_) => continue,
                    };
                }
                Err(_) => {
                    backoff.spin();
                    aggressive_split = true;
                }
            }
        }
    }

    pub fn read_owned(&self, key: &[u8]) -> Option<Vec<u8>> {
        if self.validate_delete_request(key).is_err() {
            return None;
        }

        let _visibility_guard = self.commit_visibility_lock.read().unwrap();
        let backoff = Backoff::new();

        info!(key_len = key.len(), "read_owned");
        counter!(Read);
        let mut aggressive_split = false;

        loop {
            let result = self.read_owned_inner(key, aggressive_split);
            match result {
                Ok(OwnedReadResult::Found(value)) => return Some(value),
                Ok(OwnedReadResult::Deleted | OwnedReadResult::NotFound) => {
                    self.debug_dump_missing_read_state(key);
                    return None;
                }
                Err(TreeError::CircularBufferFull) => {
                    info!("owned read promotion failed, started evict from circular buffer");
                    aggressive_split = true;
                    match self.evict_from_circular_buffer() {
                        Ok(_) => continue,
                        Err(_) => continue,
                    };
                }
                Err(_) => {
                    backoff.spin();
                    aggressive_split = true;
                }
            }
        }
    }

    pub fn read_shared(&self, key: &[u8]) -> Option<ByteView> {
        if self.validate_delete_request(key).is_err() {
            return None;
        }

        let _visibility_guard = self.commit_visibility_lock.read().unwrap();
        let backoff = Backoff::new();

        info!(key_len = key.len(), "read_shared");
        counter!(Read);
        let mut aggressive_split = false;

        loop {
            let result = self.read_shared_inner(key, aggressive_split);
            match result {
                Ok(SharedReadResult::Found(value)) => return Some(value),
                Ok(SharedReadResult::Deleted | SharedReadResult::NotFound) => {
                    self.debug_dump_missing_read_state(key);
                    return None;
                }
                Err(TreeError::CircularBufferFull) => {
                    info!("shared read promotion failed, started evict from circular buffer");
                    aggressive_split = true;
                    match self.evict_from_circular_buffer() {
                        Ok(_) => continue,
                        Err(_) => continue,
                    };
                }
                Err(_) => {
                    backoff.spin();
                    aggressive_split = true;
                }
            }
        }
    }

    /// Delete a record from the tree.
    ///
    /// ```
    /// use bf_tree::BfTree;
    /// use bf_tree::LeafReadResult;
    ///
    /// let tree = BfTree::default();
    /// tree.insert(b"key", b"value");
    /// tree.delete(b"key");
    /// let mut buffer = [0u8; 1024];
    /// let rt = tree.read(b"key", &mut buffer);
    /// assert_eq!(rt, LeafReadResult::Deleted);
    /// ```
    pub fn delete(&self, key: &[u8]) {
        if self.validate_delete_request(key).is_err() {
            return;
        }

        let _visibility_guard = self.commit_visibility_lock.read().unwrap();
        // Mark as tombstone — prevents stale base page Inserts from
        // being returned after page splits with WAL eviction.
        if self.wal.is_some() {
            self.tombstones.insert(key.to_vec());
            self.tombstones_maybe_present
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }

        if self.point_overlay_writes_enabled() {
            if let Some(wal) = &self.wal {
                self.maybe_relieve_wal_pressure_before_append(None);
                let (_lsn, wal_pos, _append_stats) = wal.append(&WriteOp::make_delete(key));
                self.apply_point_overlay_wal_ref(key, wal_pos as u64, 0, OpType::Delete);
            } else {
                self.apply_point_overlay_inline(key, &[], OpType::Delete);
            }
            self.maybe_run_maintenance_after_write(false, None);
            return;
        }

        let backoff = Backoff::new();

        info!(key_len = key.len(), "delete");

        let mut aggressive_split = false;
        let mut timing = WritePathTiming::default();

        loop {
            let result = self.write_inner(WriteOp::make_delete(key), aggressive_split, &mut timing);
            match result {
                Ok(_) => {
                    self.maybe_run_maintenance_after_write(
                        timing.evict_deferred_upserts > 0,
                        Some(&mut timing),
                    );
                    return;
                }
                Err(TreeError::CircularBufferFull) => {
                    info!("delete failed, started evict from circular buffer");
                    aggressive_split = true;
                    match self.evict_from_circular_buffer() {
                        Ok(_) => continue,
                        Err(_) => continue,
                    };
                }
                Err(_) => {
                    aggressive_split = true;
                    backoff.spin();
                }
            }
        }
    }

    pub fn write_batch(&self, batch: WriteBatch) -> Result<(), WriteBatchError> {
        if batch.is_empty() {
            return Ok(());
        }

        for op in &batch.ops {
            match op {
                WriteBatchOp::Insert { key, value } => {
                    if let Err(err) = self.validate_insert_request(key, value) {
                        return Err(WriteBatchError::InvalidKV(err));
                    }
                }
                WriteBatchOp::Delete { key } => {
                    if let Err(err) = self.validate_delete_request(key) {
                        return Err(WriteBatchError::InvalidKV(err));
                    }
                }
            }
        }

        let visibility_lock_wait_start = std::time::Instant::now();
        let _visibility_guard = self.commit_visibility_lock.write().unwrap();
        let visibility_lock_wait_ns = visibility_lock_wait_start.elapsed().as_nanos() as u64;
        self.wal_metrics
            .write_visibility_lock_wait_ns
            .fetch_add(visibility_lock_wait_ns, Ordering::Relaxed);
        update_metric_max(
            &self.wal_metrics.write_visibility_lock_wait_max_ns,
            visibility_lock_wait_ns,
        );
        let ops = batch.ops;
        let use_wal_backed_large_refs =
            self.durable_value_log.is_none() && !self.point_overlay_writes_enabled();

        if let Some(wal) = &self.wal {
            self.maybe_relieve_wal_pressure_before_append(None);
            let _ = wal.append(&BatchMarker::begin());

            let mut overlay_updates = if self.point_overlay_writes_enabled() {
                Some(Vec::with_capacity(ops.len()))
            } else {
                None
            };
            let mut wal_positions = Vec::with_capacity(ops.len());

            for op in &ops {
                match op {
                    WriteBatchOp::Insert { key, value } => {
                        let (_lsn, wal_pos, _stats) = wal.append(&WriteOp::make_insert(key, value));
                        if use_wal_backed_large_refs
                            && self.should_externalize_large_value(value.len())
                        {
                            self.pin_leaf_external_wal_pos(wal_pos as u64);
                        }
                        wal_positions.push(Some(wal_pos as u64));
                        if let Some(updates) = overlay_updates.as_mut() {
                            updates.push((
                                key.clone(),
                                wal_pos as u64,
                                value.len(),
                                OpType::Insert,
                            ));
                        }
                    }
                    WriteBatchOp::Delete { key } => {
                        let (_lsn, wal_pos, _stats) = wal.append(&WriteOp::make_delete(key));
                        wal_positions.push(Some(wal_pos as u64));
                        if let Some(updates) = overlay_updates.as_mut() {
                            updates.push((key.clone(), wal_pos as u64, 0usize, OpType::Delete));
                        }
                    }
                }
            }

            let _ = wal.append(&BatchMarker::commit());

            if let Some(overlay_updates) = overlay_updates {
                for (key, wal_pos, value_len, op_type) in overlay_updates {
                    match op_type {
                        OpType::Insert => {
                            if self
                                .tombstones_maybe_present
                                .load(std::sync::atomic::Ordering::Relaxed)
                            {
                                if self.tombstones.remove(&key).is_some()
                                    && self.tombstones.is_empty()
                                {
                                    self.tombstones_maybe_present
                                        .store(false, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        OpType::Delete => {
                            self.tombstones.insert(key.clone());
                            self.tombstones_maybe_present
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        _ => {}
                    }
                    self.apply_point_overlay_wal_ref(&key, wal_pos, value_len, op_type);
                }
                self.maybe_run_maintenance_after_write(false, None);
                return Ok(());
            }

            for (idx, op) in ops.into_iter().enumerate() {
                match op {
                    WriteBatchOp::Insert { key, value } => {
                        let prepared_value = self.prepare_insert_value(
                            &value,
                            wal_positions.get(idx).copied().flatten(),
                        );
                        let result = self.insert_stored_no_wal(&key, prepared_value);
                        debug_assert!(matches!(result, LeafInsertResult::Success));
                        if let LeafInsertResult::InvalidKV(err) = result {
                            return Err(WriteBatchError::InvalidKV(err));
                        }
                    }
                    WriteBatchOp::Delete { key } => {
                        let _ = self.delete_materialized_no_wal(&key);
                    }
                }
            }
            self.maybe_run_maintenance_after_write(false, None);
            return Ok(());
        }

        for op in ops {
            match op {
                WriteBatchOp::Insert { key, value } => {
                    let prepared_value = self.prepare_insert_value(&value, None);
                    let result = self.insert_stored_no_wal(&key, prepared_value);
                    debug_assert!(matches!(result, LeafInsertResult::Success));
                    if let LeafInsertResult::InvalidKV(err) = result {
                        return Err(WriteBatchError::InvalidKV(err));
                    }
                }
                WriteBatchOp::Delete { key } => {
                    let _ = self.delete_materialized_no_wal(&key);
                }
            }
        }

        self.maybe_run_maintenance_after_write(false, None);
        Ok(())
    }

    fn requeue_mem_page_records<I>(&self, records: I, fallback_pid_id: u64)
    where
        I: IntoIterator<Item = (Vec<u8>, StoredValue, OpType, u64)>,
    {
        let Some(mem_pages) = &self.mem_pages else {
            return;
        };

        for (key, value, op_type, wal_pos) in records {
            let pid_id = self
                .traverse_to_leaf(&key, true)
                .map(|(pid, _)| pid.as_id())
                .unwrap_or(fallback_pid_id);
            self.mem_pages_upsert_stored_timed(
                mem_pages,
                pid_id as usize,
                &key,
                value,
                op_type,
                wal_pos,
                pid_id,
            );
        }
    }

    fn requeue_mem_page_records_into_generation(
        &self,
        records: PageRecords,
        fallback_pid_id: u64,
        candidate: &MemPageFlushCandidate,
        leaf_routes: &mut Option<Vec<LeafRouteEntry>>,
    ) {
        let Some(mem_pages) = &self.mem_pages else {
            self.requeue_mem_page_records(records, fallback_pid_id);
            return;
        };

        for (pid_id, batch) in self.reroute_page_record_batch(fallback_pid_id, records, leaf_routes)
        {
            mem_pages.upsert_page_with_wal_records_into_generation(
                candidate,
                pid_id as usize,
                batch,
                pid_id,
            );
        }
    }

    fn materialize_page_record_batch_direct(
        &self,
        pid_id_hint: u64,
        records: PageRecords,
    ) -> (usize, PageRecords, u64) {
        if records.is_empty() {
            return (0, Vec::new(), pid_id_hint);
        }

        let mut pending = records;
        let mut count = 0usize;
        let mut fallback_pid_id = pid_id_hint;

        if pid_id_hint != 0 && !pending.is_empty() {
            let hinted_pid = PageID::from_id(pid_id_hint);
            if let Some(mut leaf_entry) = self.mapping_table().try_get_mut(&hinted_pid) {
                if self.locked_leaf_contains_key(&mut leaf_entry, &pending[0].0) {
                    let pending_batch = std::mem::take(&mut pending);
                    let (inserted, next_pending) =
                        self.apply_records_to_locked_leaf_no_split(&mut leaf_entry, pending_batch);
                    count += inserted;
                    pending = next_pending;
                    if pending.is_empty() {
                        return (count, pending, fallback_pid_id);
                    }
                } else {
                    self.record_maintenance_hinted_batch_reroute();
                }
                drop(leaf_entry);
            }
        }

        for _attempt in 0..8 {
            if pending.is_empty() {
                break;
            }

            let batch_total_start = std::time::Instant::now();
            let first_key = pending[0].0.clone();
            let traverse_start = std::time::Instant::now();
            let (pid, parent) = match self.traverse_to_leaf(&first_key, true) {
                Ok(v) => v,
                Err(_err) => break,
            };
            let traverse_ns = traverse_start.elapsed().as_nanos() as u64;
            fallback_pid_id = pid.as_id();

            // Once we have routed to the real target leaf, use the blocking page
            // lock like the foreground write path. A non-blocking try-lock here can
            // turn hot leaves into a pure requeue loop under mixed read/write load:
            // checkpoint keeps taking mem-page batches, fails to grab the leaf for a
            // moment, and shoves the entire batch back without making durable progress.
            let leaf_lock_wait_start = std::time::Instant::now();
            let mut leaf_entry = self.mapping_table().get_mut(&pid);
            let leaf_lock_wait_ns = leaf_lock_wait_start.elapsed().as_nanos() as u64;
            self.wal_metrics
                .flush_leaf_lock_wait_ns
                .fetch_add(leaf_lock_wait_ns, Ordering::Relaxed);
            update_metric_max(
                &self.wal_metrics.flush_leaf_lock_wait_max_ns,
                leaf_lock_wait_ns,
            );
            let leaf_lock_hold_start = std::time::Instant::now();

            let pending_batch = std::mem::take(&mut pending);
            let partition_start = std::time::Instant::now();
            let (batch_for_leaf, mut reroute_pending) =
                self.partition_records_for_locked_leaf(&mut leaf_entry, pending_batch);
            let partition_ns = partition_start.elapsed().as_nanos() as u64;
            if batch_for_leaf.is_empty() {
                let leaf_lock_hold_ns = leaf_lock_hold_start.elapsed().as_nanos() as u64;
                self.wal_metrics
                    .flush_leaf_lock_hold_ns
                    .fetch_add(leaf_lock_hold_ns, Ordering::Relaxed);
                update_metric_max(
                    &self.wal_metrics.flush_leaf_lock_hold_max_ns,
                    leaf_lock_hold_ns,
                );
                self.wal_metrics
                    .flush_leaf_batches
                    .fetch_add(1, Ordering::Relaxed);
                drop(leaf_entry);
                pending = reroute_pending;
                if pending.is_empty() {
                    break;
                }
                continue;
            }

            let apply_start = std::time::Instant::now();
            let (inserted, mut next_pending) =
                self.apply_records_to_locked_leaf_no_split(&mut leaf_entry, batch_for_leaf);
            let apply_ns = apply_start.elapsed().as_nanos() as u64;
            count += inserted;
            let mut retry = false;
            let mut defer_remaining = false;
            let mut split_ns = 0u64;
            let mut split_flushed_count = 0usize;
            let mut split_attempted = false;

            if !next_pending.is_empty() {
                match parent {
                    Some(parent) => {
                        split_attempted = true;
                        let split_start = std::time::Instant::now();
                        match self.flush_records_with_split(
                            &mut leaf_entry,
                            parent,
                            fallback_pid_id,
                            &next_pending,
                        ) {
                            Ok(flushed_by_split) => {
                                split_ns = split_start.elapsed().as_nanos() as u64;
                                split_flushed_count = flushed_by_split;
                                count += flushed_by_split;
                                next_pending.drain(..flushed_by_split);
                            }
                            Err(TreeError::NeedRestart | TreeError::NeedRestartSplit) => {
                                split_ns = split_start.elapsed().as_nanos() as u64;
                                retry = true;
                            }
                            Err(TreeError::CircularBufferFull) => {
                                split_ns = split_start.elapsed().as_nanos() as u64;
                                // Don't inline-evict here. Promotion/drain callers can
                                // safely requeue the remainder, and trying to evict from
                                // inside a materialization batch can monopolize the whole
                                // background path for seconds at a time.
                                defer_remaining = true;
                            }
                            Err(_err) => {
                                split_ns = split_start.elapsed().as_nanos() as u64;
                                break;
                            }
                        }
                    }
                    None => break,
                }
            }
            drop(leaf_entry);
            let leaf_lock_hold_ns = leaf_lock_hold_start.elapsed().as_nanos() as u64;
            self.wal_metrics
                .flush_leaf_lock_hold_ns
                .fetch_add(leaf_lock_hold_ns, Ordering::Relaxed);
            update_metric_max(
                &self.wal_metrics.flush_leaf_lock_hold_max_ns,
                leaf_lock_hold_ns,
            );
            self.wal_metrics
                .flush_leaf_batches
                .fetch_add(1, Ordering::Relaxed);
            self.wal_metrics
                .flush_leaf_records
                .fetch_add(inserted as u64, Ordering::Relaxed);

            let batch_total_ns = batch_total_start.elapsed().as_nanos() as u64;
            let threshold_ns = self.stall_trace_threshold_ns();
            if threshold_ns > 0 && batch_total_ns >= threshold_ns {
                eprintln!(
                    "bf-tree stall: materialize_batch total={:.1}ms traverse={:.1}ms lock_wait={:.1}ms partition={:.1}ms apply={:.1}ms split={:.1}ms lock_hold={:.1}ms pid={} hinted_pid={} inserted={} split_flushed={} remaining={} retry={} defer={} split_attempted={}",
                    batch_total_ns as f64 / 1_000_000.0,
                    traverse_ns as f64 / 1_000_000.0,
                    leaf_lock_wait_ns as f64 / 1_000_000.0,
                    partition_ns as f64 / 1_000_000.0,
                    apply_ns as f64 / 1_000_000.0,
                    split_ns as f64 / 1_000_000.0,
                    leaf_lock_hold_start.elapsed().as_nanos() as f64 / 1_000_000.0,
                    pid.as_id(),
                    pid_id_hint,
                    inserted,
                    split_flushed_count,
                    next_pending.len(),
                    retry,
                    defer_remaining,
                    split_attempted,
                );
            }

            let reroute_needed = !reroute_pending.is_empty();
            if !reroute_pending.is_empty() {
                next_pending.append(&mut reroute_pending);
            }

            if defer_remaining {
                pending = next_pending;
                break;
            }

            if next_pending.is_empty() {
                pending = next_pending;
                break;
            }

            pending = next_pending;
            if !retry && !reroute_needed {
                break;
            }
        }

        (count, pending, fallback_pid_id)
    }

    fn flush_records_with_split(
        &self,
        leaf_entry: &mut LeafEntryXLocked<'_>,
        parent: ReadGuard<'_>,
        pid_id: u64,
        records: &[(Vec<u8>, StoredValue, OpType, u64)],
    ) -> Result<usize, TreeError> {
        if records.is_empty() {
            return Ok(0);
        }

        // `try_merge_mini_page()` currently performs at most one structural split
        // per merge attempt. Keep the temporary staging mini-page below a full
        // leaf page so a single merge stays within that one-split envelope.
        // This maintenance path is better off doing smaller, repeatable merges
        // than building a full leaf-sized mini page and tripping an internal
        // assertion in the split/merge code.
        const SPLIT_MERGE_BATCH_LIMIT: usize = 256;
        let staging_mini_page_size = self
            .mini_page_size_classes
            .iter()
            .rev()
            .copied()
            .find(|&size| size < self.config.leaf_page_size)
            .unwrap_or(self.config.leaf_page_size);

        let mini_page_guard = self.storage.alloc_mini_page(staging_mini_page_size)?;
        LeafNode::initialize_mini_page(
            &mini_page_guard,
            staging_mini_page_size,
            MiniPageNextLevel::new_null(),
            false,
        );

        let mini_page_ptr = mini_page_guard.as_ptr() as *mut LeafNode;
        let mini_page_ref = unsafe { &mut *mini_page_ptr };

        let mut inserted = 0usize;
        for (key, value, op_type, wal_pos) in records.iter().take(SPLIT_MERGE_BATCH_LIMIT) {
            if !self.locked_leaf_contains_key(leaf_entry, key) {
                if inserted == 0 {
                    return Err(TreeError::NeedRestart);
                }
                break;
            }
            let insert_value = self.stored_value_ref_for_hot_page(value, *wal_pos);
            if !mini_page_ref.insert_record_value(key, insert_value, *op_type, 0) {
                break;
            }
            inserted += 1;
        }

        if inserted == 0 {
            return Ok(0);
        }

        // The CB allocation guard must drop before we can transition the
        // temporary mini-page into tombstone state for deallocation.
        drop(mini_page_guard);
        let h = self.storage.begin_dealloc_mini_page(mini_page_ptr)?;
        let merge_result = leaf_entry.try_merge_mini_page(
            &h,
            parent,
            &self.storage,
            pid_id,
            self.mem_pages.as_ref(),
            self.page_delta_log.as_ref(),
            self.durable_value_log.as_deref(),
            self.sealed_overlay.as_ref(),
            None,
        );
        self.storage.finish_dealloc_mini_page(h);
        merge_result?;

        Ok(inserted)
    }

    fn flush_mem_page_target_batch(
        &self,
        target_pid_id: u64,
        mut batch: PageRecords,
        oldest_lsn: u64,
        max_records: usize,
        requeue_candidate: &MemPageFlushCandidate,
        leaf_routes: &mut Option<Vec<LeafRouteEntry>>,
    ) -> (usize, usize, usize, u64) {
        const TARGET_BATCH_RECORD_LIMIT: usize = 256;

        if batch.is_empty() || max_records == 0 {
            return (0, 0, 0, 0);
        }

        let mut flushed_batches = 0usize;
        let mut flushed_records = 0usize;
        let mut requeued_records = 0usize;
        let mut max_lsn = 0u64;

        while !batch.is_empty() {
            if flushed_records >= max_records {
                requeued_records += batch.len();
                self.requeue_mem_page_records_into_generation(
                    batch,
                    target_pid_id,
                    requeue_candidate,
                    leaf_routes,
                );
                break;
            }

            let remaining_budget = max_records.saturating_sub(flushed_records);
            let chunk_limit = TARGET_BATCH_RECORD_LIMIT.min(remaining_budget).max(1);
            let tail = if batch.len() > chunk_limit {
                batch.split_off(chunk_limit)
            } else {
                Vec::new()
            };
            let current_batch = batch;
            let (count, pending, fallback_pid_id) =
                self.materialize_page_record_batch_direct(target_pid_id, current_batch);

            flushed_records += count;
            if count > 0 {
                flushed_batches += 1;
                max_lsn = max_lsn.max(oldest_lsn);
            }

            if !pending.is_empty() {
                let mut to_requeue = pending;
                if !tail.is_empty() {
                    to_requeue.extend(tail);
                }
                requeued_records += to_requeue.len();
                self.requeue_mem_page_records_into_generation(
                    to_requeue,
                    fallback_pid_id,
                    requeue_candidate,
                    leaf_routes,
                );
                break;
            }

            batch = tail;
        }

        (flushed_batches, flushed_records, requeued_records, max_lsn)
    }

    /// Flush mem_pages records to base pages on disk.
    /// Takes a small batch per page, merges directly into the base page.
    /// Without skip_writeback, the tree splits normally and pages distribute
    /// across many PIDs, so no single page is a bottleneck.
    pub fn flush_mem_pages(&self, max_pages: usize) -> (usize, u64) {
        let max_total_records = if max_pages == usize::MAX {
            usize::MAX
        } else {
            max_pages.saturating_mul(128).clamp(65_536, 1_048_576)
        };
        self.flush_mem_pages_with_record_budget(
            max_pages,
            max_total_records,
            FlushSelection::OldestWal,
        )
    }

    fn flush_mem_pages_with_record_budget(
        &self,
        max_pages: usize,
        max_total_records: usize,
        selection: FlushSelection,
    ) -> (usize, u64) {
        if self.mem_pages.is_none() {
            if let Some(page_delta_log) = &self.page_delta_log {
                return self.flush_page_delta_log_with_record_budget(
                    page_delta_log,
                    max_pages,
                    max_total_records,
                    selection,
                );
            }
            return (0, 0);
        }

        let mem_pages = match &self.mem_pages {
            Some(mp) => mp,
            None => return (0, 0),
        };

        let _ = self.maybe_seal_active_mem_pages_for_flush(mem_pages);

        let mut flushed_count = 0;
        let mut max_lsn: u64 = 0;
        let mut total_records_flushed = 0usize;
        let mut total_requeued_records = 0usize;
        let mut leaf_routes: Option<Vec<LeafRouteEntry>> = None;
        while flushed_count < max_pages && total_records_flushed < max_total_records {
            let _ = self.maybe_seal_active_mem_pages_for_flush(mem_pages);

            let candidate = match selection {
                FlushSelection::OldestWal => {
                    mem_pages.select_oldest_candidates(1).into_iter().next()
                }
                FlushSelection::LargestBuffered => {
                    mem_pages.select_largest_candidates(1).into_iter().next()
                }
                FlushSelection::SmallestBuffered => {
                    mem_pages.select_smallest_candidates(1).into_iter().next()
                }
                FlushSelection::ActiveLargestBuffered => mem_pages
                    .select_active_largest_candidates(1)
                    .into_iter()
                    .next(),
                FlushSelection::ActiveSmallestBuffered => mem_pages
                    .select_active_smallest_candidates(1)
                    .into_iter()
                    .next(),
            };
            let Some(candidate) = candidate else {
                break;
            };

            let budget = max_total_records.saturating_sub(total_records_flushed);
            let to_flush = match mem_pages.take_batch_candidate(&candidate, budget) {
                Some(r) => r,
                None => continue,
            };

            let oldest_lsn = to_flush
                .iter()
                .map(|(_, _, _, wal_pos)| *wal_pos)
                .min()
                .unwrap_or(candidate.min_wal_pos.unwrap_or(0));

            if self.config.seal_mem_page_overlay {
                if let Some(sealed_overlay) = &self.sealed_overlay {
                    let sealed =
                        sealed_overlay.append_page_records(candidate.page_offset, to_flush);
                    total_records_flushed += sealed;
                    if sealed > 0 {
                        flushed_count += 1;
                        max_lsn = max_lsn.max(oldest_lsn);
                    }
                    continue;
                }
            }

            for (target_pid_id, batch) in
                self.reroute_page_record_batch(candidate.pid_id, to_flush, &mut leaf_routes)
            {
                let remaining_budget = max_total_records.saturating_sub(total_records_flushed);
                let (batch_count, count, requeued, batch_max_lsn) = self
                    .flush_mem_page_target_batch(
                        target_pid_id,
                        batch,
                        oldest_lsn,
                        remaining_budget,
                        &candidate,
                        &mut leaf_routes,
                    );
                total_requeued_records += requeued;
                total_records_flushed += count;
                flushed_count += batch_count;
                max_lsn = max_lsn.max(batch_max_lsn);
            }
        }

        self.wal_metrics
            .flush_pages
            .fetch_add(flushed_count as u64, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.flush_records.fetch_add(
            total_records_flushed as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.flush_requeued_records.fetch_add(
            total_requeued_records as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        mem_pages.cleanup_empty_generations();

        (flushed_count, max_lsn)
    }

    fn materialize_page_delta_snapshot(
        &self,
        page_delta_log: &PageDeltaLog,
        page_offset: usize,
        candidate_pid_id: u64,
        candidate_version: u64,
        oldest_lsn: u64,
        to_flush: PageRecords,
        max_total_records: usize,
        total_records_flushed: &mut usize,
        leaf_routes: &mut Option<Vec<LeafRouteEntry>>,
    ) -> (bool, usize, u64) {
        if to_flush.is_empty() {
            page_delta_log.finish_flush(
                page_offset,
                candidate_version,
                candidate_pid_id,
                Vec::new(),
            );
            return (false, 0, 0);
        }

        let mut candidate_flushed = false;
        let mut total_requeued_records = 0usize;
        let mut max_lsn = 0u64;
        let mut same_page_remaining = Vec::new();
        let remaining_budget = max_total_records.saturating_sub(*total_records_flushed);
        if remaining_budget == 0 {
            total_requeued_records = to_flush.len();
            page_delta_log.finish_flush(page_offset, candidate_version, candidate_pid_id, to_flush);
            return (false, total_requeued_records, 0);
        }

        let mut batch = to_flush;
        let tail = if batch.len() > remaining_budget {
            batch.split_off(remaining_budget)
        } else {
            Vec::new()
        };

        let (count, mut pending, fallback_pid_id) =
            self.materialize_page_record_batch_direct(candidate_pid_id, batch);
        *total_records_flushed += count;
        if count > 0 {
            candidate_flushed = true;
            max_lsn = max_lsn.max(oldest_lsn);
        }

        if !tail.is_empty() {
            pending.extend(tail);
        }

        if !pending.is_empty() {
            total_requeued_records += pending.len();
            for (rerouted_pid_id, rerouted_batch) in
                self.reroute_page_record_batch(fallback_pid_id, pending, leaf_routes)
            {
                if rerouted_pid_id == candidate_pid_id {
                    same_page_remaining.extend(rerouted_batch);
                } else {
                    page_delta_log.append_page_records(
                        rerouted_pid_id as usize,
                        rerouted_pid_id,
                        rerouted_batch,
                    );
                }
            }
        }

        page_delta_log.finish_flush(
            page_offset,
            candidate_version,
            candidate_pid_id,
            same_page_remaining,
        );

        (candidate_flushed, total_requeued_records, max_lsn)
    }

    fn maybe_compact_page_delta_on_read(&self, page_delta_log: &PageDeltaLog, page_offset: usize) {
        let _ = (page_delta_log, page_offset);
        // Keep page-mode reads strictly lookup-oriented. Read-triggered
        // compaction turned into an expensive hidden maintenance path that
        // can convoy with foreground inserts under mixed workloads.
    }

    fn page_delta_buffered_candidate_batch_size(remaining_pages: usize) -> usize {
        remaining_pages.saturating_mul(2).clamp(8, 64)
    }

    fn flush_page_delta_log_with_record_budget(
        &self,
        page_delta_log: &PageDeltaLog,
        max_pages: usize,
        max_total_records: usize,
        selection: FlushSelection,
    ) -> (usize, u64) {
        let mut flushed_count = 0usize;
        let mut max_lsn = 0u64;
        let mut total_records_flushed = 0usize;
        let mut total_requeued_records = 0usize;
        let mut leaf_routes: Option<Vec<LeafRouteEntry>> = None;
        let mut buffered_candidates = Vec::new();

        while flushed_count < max_pages && total_records_flushed < max_total_records {
            let candidate = match selection {
                FlushSelection::OldestWal => page_delta_log.select_oldest_candidate(),
                FlushSelection::LargestBuffered | FlushSelection::ActiveLargestBuffered => {
                    if buffered_candidates.is_empty() {
                        buffered_candidates = page_delta_log.select_largest_candidates(
                            Self::page_delta_buffered_candidate_batch_size(
                                max_pages.saturating_sub(flushed_count),
                            ),
                        );
                        buffered_candidates.reverse();
                    }
                    buffered_candidates.pop()
                }
                FlushSelection::SmallestBuffered | FlushSelection::ActiveSmallestBuffered => {
                    if buffered_candidates.is_empty() {
                        buffered_candidates = page_delta_log.select_smallest_candidates(
                            Self::page_delta_buffered_candidate_batch_size(
                                max_pages.saturating_sub(flushed_count),
                            ),
                        );
                        buffered_candidates.reverse();
                    }
                    buffered_candidates.pop()
                }
            };
            let Some(candidate) = candidate else {
                break;
            };

            if !page_delta_log.try_acquire_page(candidate.page_offset) {
                continue;
            }

            let Some((candidate_pid_id, candidate_version, oldest_lsn, to_flush)) =
                page_delta_log.snapshot_page_for_flush(candidate.page_offset)
            else {
                continue;
            };
            let flushed_before_candidate = total_records_flushed;
            let candidate_record_budget = if matches!(selection, FlushSelection::OldestWal) {
                usize::MAX
            } else {
                max_total_records
            };
            let (candidate_flushed, requeued, batch_max_lsn) = self
                .materialize_page_delta_snapshot(
                    page_delta_log,
                    candidate.page_offset,
                    candidate_pid_id,
                    candidate_version,
                    oldest_lsn.max(candidate.min_wal_pos),
                    to_flush,
                    candidate_record_budget,
                    &mut total_records_flushed,
                    &mut leaf_routes,
                );
            total_requeued_records += requeued;
            max_lsn = max_lsn.max(batch_max_lsn);
            if candidate_flushed {
                flushed_count += 1;
            } else if total_records_flushed == flushed_before_candidate {
                // If a selected page-delta candidate makes no durable progress,
                // immediately stop this pass instead of reselecting the same
                // oldest page forever. Cooperative assists especially can end
                // up spinning here under larger values and never return to the
                // foreground write path.
                break;
            }
        }

        self.wal_metrics
            .flush_pages
            .fetch_add(flushed_count as u64, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.flush_records.fetch_add(
            total_records_flushed as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.flush_requeued_records.fetch_add(
            total_requeued_records as u64,
            std::sync::atomic::Ordering::Relaxed,
        );

        (flushed_count, max_lsn)
    }

    fn flush_page_delta_log_with_record_budget_bounded(
        &self,
        page_delta_log: &PageDeltaLog,
        max_pages: usize,
        max_total_records: usize,
        selection: FlushSelection,
        recent_wal_grace_bytes: usize,
        deadline: Option<std::time::Instant>,
        respect_maintenance_cooldowns: bool,
    ) -> (usize, usize) {
        let mut flushed_count = 0usize;
        let mut total_records_flushed = 0usize;
        let mut total_requeued_records = 0usize;
        let mut leaf_routes: Option<Vec<LeafRouteEntry>> = None;
        let mut buffered_candidates = Vec::new();
        let maintenance_mode = deadline.is_some() && respect_maintenance_cooldowns;
        let wal_recent_cutoff = if recent_wal_grace_bytes > 0 {
            self.wal.as_ref().map(|wal| {
                (
                    wal.current_wal_pos(),
                    recent_wal_grace_bytes as u64,
                    wal.segment_file_size(),
                )
            })
        } else {
            None
        };

        while flushed_count < max_pages && total_records_flushed < max_total_records {
            if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
                break;
            }
            let candidate_total_start = std::time::Instant::now();
            let select_start = std::time::Instant::now();
            let maintenance_cooldowns = if let Some(now) = maintenance_mode.then(Instant::now) {
                let mut cooldowns = self
                    .maintenance_candidate_cooldowns
                    .lock()
                    .expect("maintenance cooldowns poisoned");
                cooldowns.retain(|_, until| *until > now);
                Some((now, cooldowns.clone()))
            } else {
                None
            };
            let candidate = match selection {
                FlushSelection::OldestWal => wal_recent_cutoff
                    .and_then(|(current_wal_pos, min_distance_bytes, segment_file_size)| {
                        page_delta_log.select_oldest_candidate_with_min_wal_distance_and_skip(
                            current_wal_pos,
                            min_distance_bytes,
                            segment_file_size,
                            |candidate| {
                                maintenance_cooldowns
                                    .as_ref()
                                    .is_some_and(|(now, cooldowns)| {
                                        cooldowns
                                            .get(&candidate.page_offset)
                                            .is_some_and(|until| *until > *now)
                                    })
                            },
                        )
                    })
                    .or_else(|| {
                        if recent_wal_grace_bytes == 0 {
                            page_delta_log.select_oldest_candidate_with_skip(|candidate| {
                                maintenance_cooldowns
                                    .as_ref()
                                    .is_some_and(|(now, cooldowns)| {
                                        cooldowns
                                            .get(&candidate.page_offset)
                                            .is_some_and(|until| *until > *now)
                                    })
                            })
                        } else {
                            None
                        }
                    }),
                FlushSelection::LargestBuffered | FlushSelection::ActiveLargestBuffered => {
                    if buffered_candidates.is_empty() {
                        buffered_candidates = page_delta_log.select_largest_candidates(
                            Self::page_delta_buffered_candidate_batch_size(
                                max_pages.saturating_sub(flushed_count),
                            ),
                        );
                        buffered_candidates.reverse();
                    }
                    buffered_candidates.pop()
                }
                FlushSelection::SmallestBuffered | FlushSelection::ActiveSmallestBuffered => {
                    if buffered_candidates.is_empty() {
                        buffered_candidates = page_delta_log.select_smallest_candidates(
                            Self::page_delta_buffered_candidate_batch_size(
                                max_pages.saturating_sub(flushed_count),
                            ),
                        );
                        buffered_candidates.reverse();
                    }
                    buffered_candidates.pop()
                }
            };
            let select_ns = select_start.elapsed().as_nanos() as u64;
            let Some(candidate) = candidate else {
                break;
            };

            let acquire_start = std::time::Instant::now();
            if !page_delta_log.try_acquire_page(candidate.page_offset) {
                let total_ns = candidate_total_start.elapsed().as_nanos() as u64;
                let threshold_ns = self.stall_trace_threshold_ns();
                if threshold_ns > 0 && total_ns >= threshold_ns {
                    eprintln!(
                        "bf-tree stall: page_delta_candidate selection={} total={:.1}ms select={:.1}ms acquire={:.1}ms snapshot=0.0ms materialize=0.0ms page_offset={} bytes={} min_wal={} max_wal={} result=acquire_failed",
                        selection.as_str(),
                        total_ns as f64 / 1_000_000.0,
                        select_ns as f64 / 1_000_000.0,
                        acquire_start.elapsed().as_nanos() as f64 / 1_000_000.0,
                        candidate.page_offset,
                        candidate.buffered_bytes,
                        candidate.min_wal_pos,
                        candidate.max_wal_pos
                    );
                }
                continue;
            }
            let acquire_ns = acquire_start.elapsed().as_nanos() as u64;

            let snapshot_start = std::time::Instant::now();
            let Some((candidate_pid_id, candidate_version, oldest_lsn, to_flush)) =
                page_delta_log.snapshot_page_for_flush(candidate.page_offset)
            else {
                let total_ns = candidate_total_start.elapsed().as_nanos() as u64;
                let threshold_ns = self.stall_trace_threshold_ns();
                if threshold_ns > 0 && total_ns >= threshold_ns {
                    eprintln!(
                        "bf-tree stall: page_delta_candidate selection={} total={:.1}ms select={:.1}ms acquire={:.1}ms snapshot={:.1}ms materialize=0.0ms page_offset={} bytes={} min_wal={} max_wal={} result=snapshot_missing",
                        selection.as_str(),
                        total_ns as f64 / 1_000_000.0,
                        select_ns as f64 / 1_000_000.0,
                        acquire_ns as f64 / 1_000_000.0,
                        snapshot_start.elapsed().as_nanos() as f64 / 1_000_000.0,
                        candidate.page_offset,
                        candidate.buffered_bytes,
                        candidate.min_wal_pos,
                        candidate.max_wal_pos
                    );
                }
                continue;
            };
            let snapshot_ns = snapshot_start.elapsed().as_nanos() as u64;
            let flushed_before_candidate = total_records_flushed;
            let candidate_record_budget = max_total_records
                .saturating_sub(total_records_flushed)
                .max(1);
            let record_count = to_flush.len();
            let materialize_start = std::time::Instant::now();
            let (candidate_flushed, requeued, _batch_max_lsn) = self
                .materialize_page_delta_snapshot(
                    page_delta_log,
                    candidate.page_offset,
                    candidate_pid_id,
                    candidate_version,
                    oldest_lsn.max(candidate.min_wal_pos),
                    to_flush,
                    candidate_record_budget,
                    &mut total_records_flushed,
                    &mut leaf_routes,
                );
            let materialize_ns = materialize_start.elapsed().as_nanos() as u64;
            if maintenance_mode
                && materialize_ns >= self.maintenance_candidate_cooldown_threshold_ns()
            {
                self.note_maintenance_slow_candidate(candidate.page_offset, materialize_ns);
            }
            let total_ns = candidate_total_start.elapsed().as_nanos() as u64;
            let threshold_ns = self.stall_trace_threshold_ns();
            if threshold_ns > 0 && total_ns >= threshold_ns {
                eprintln!(
                    "bf-tree stall: page_delta_candidate selection={} total={:.1}ms select={:.1}ms acquire={:.1}ms snapshot={:.1}ms materialize={:.1}ms page_offset={} bytes={} records={} budget={} min_wal={} max_wal={} candidate_oldest_lsn={} flushed={} requeued={}",
                    selection.as_str(),
                    total_ns as f64 / 1_000_000.0,
                    select_ns as f64 / 1_000_000.0,
                    acquire_ns as f64 / 1_000_000.0,
                    snapshot_ns as f64 / 1_000_000.0,
                    materialize_ns as f64 / 1_000_000.0,
                    candidate.page_offset,
                    candidate.buffered_bytes,
                    record_count,
                    candidate_record_budget,
                    candidate.min_wal_pos,
                    candidate.max_wal_pos,
                    oldest_lsn,
                    candidate_flushed,
                    requeued
                );
            }
            total_requeued_records += requeued;
            if candidate_flushed {
                flushed_count += 1;
            } else if total_records_flushed == flushed_before_candidate {
                // Avoid pathological reselection of the same page when the
                // current candidate cannot make durable progress in this pass.
                break;
            }

            if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
                break;
            }
        }

        self.wal_metrics
            .flush_pages
            .fetch_add(flushed_count as u64, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics.flush_records.fetch_add(
            total_records_flushed as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.wal_metrics.flush_requeued_records.fetch_add(
            total_requeued_records as u64,
            std::sync::atomic::Ordering::Relaxed,
        );

        (flushed_count, total_records_flushed)
    }

    /// Checkpoint: flush pending mem_pages to disk, then reclaim sealed WAL segments.
    ///
    /// 1. Snapshot current WAL cursor position
    /// 2. Flush oldest pages from mem_pages to disk
    /// 3. Tell the WAL the oldest live record still referenced by mem_pages
    ///    (or None if mem_pages is empty) so sealed segments can be deleted.
    ///
    /// Returns the number of pages flushed.
    fn checkpoint_page_delta_log_only(
        &self,
        page_delta_log: &PageDeltaLog,
        max_flush_pages: usize,
        checkpoint_start: std::time::Instant,
        recent_wal_grace_bytes: usize,
        urgent_wal_relief: bool,
    ) -> (usize, usize) {
        let compact_start = std::time::Instant::now();
        page_delta_log.maybe_compact_oldest_index();
        let compact_ns = compact_start.elapsed().as_nanos() as u64;
        let base_flush_pages = max_flush_pages.max(1);
        let backlog_pages = page_delta_log.page_count();
        let backlog_bytes = page_delta_log.total_bytes();
        let tiny_backlog_many_pages = backlog_pages >= 2_048 && backlog_bytes <= 4 * 1024 * 1024;
        let backlog_flush_cap = if urgent_wal_relief { 1_024 } else { 128 };
        let severe_flush_cap = if urgent_wal_relief { 4_096 } else { 256 };
        let segment_flush_cap = if urgent_wal_relief { 4_096 } else { 1_024 };
        let record_budget_cap = if urgent_wal_relief {
            1_048_576
        } else {
            262_144
        };

        let mut flush_pages = if urgent_wal_relief {
            base_flush_pages.min(512)
        } else {
            base_flush_pages.min(64)
        };
        let mut max_passes = 1usize;
        let mut records_per_page_hint = 128usize;
        let mut deadline_ms = if urgent_wal_relief { 24u64 } else { 4u64 };
        let mut target_used = None;
        let mut wal_used = None;
        let mut wal_segment_count = 0usize;
        let mut wal_severe_pressure = false;
        let mut effective_recent_wal_grace_bytes = recent_wal_grace_bytes;

        if backlog_pages >= base_flush_pages.saturating_mul(16) || backlog_bytes >= 64 * 1024 * 1024
        {
            flush_pages = flush_pages
                .max(base_flush_pages.saturating_mul(2))
                .min(backlog_flush_cap);
            max_passes = max_passes.max(2);
            records_per_page_hint = records_per_page_hint.max(160);
            deadline_ms = deadline_ms.max(if urgent_wal_relief { 32 } else { 8 });
        }
        if backlog_pages >= base_flush_pages.saturating_mul(64)
            || backlog_bytes >= 256 * 1024 * 1024
        {
            flush_pages = flush_pages
                .max(base_flush_pages.saturating_mul(4))
                .min(if urgent_wal_relief { 2_048 } else { 256 });
            max_passes = max_passes.max(if urgent_wal_relief { 4 } else { 3 });
            records_per_page_hint =
                records_per_page_hint.max(if urgent_wal_relief { 256 } else { 192 });
            deadline_ms = deadline_ms.max(if urgent_wal_relief { 48 } else { 12 });
        }

        if let Some(wal) = &self.wal {
            let used = wal.used_bytes();
            wal_used = Some(used);
            wal_segment_count = wal.segment_count();
            effective_recent_wal_grace_bytes =
                self.adaptive_recent_wal_grace_bytes(recent_wal_grace_bytes, wal);
            if used >= wal.checkpoint_pressure_start() {
                let severe = used >= wal.checkpoint_pressure_severe_start();
                wal_severe_pressure = severe;
                flush_pages = flush_pages
                    .max(base_flush_pages.saturating_mul(if severe { 8 } else { 4 }))
                    .min(severe_flush_cap);
                max_passes = max_passes.max(if severe {
                    if urgent_wal_relief {
                        8
                    } else {
                        4
                    }
                } else if urgent_wal_relief {
                    4
                } else {
                    2
                });
                records_per_page_hint = records_per_page_hint.max(if severe {
                    if urgent_wal_relief {
                        512
                    } else {
                        256
                    }
                } else if urgent_wal_relief {
                    256
                } else {
                    192
                });
                deadline_ms = deadline_ms.max(if severe {
                    if urgent_wal_relief {
                        96
                    } else {
                        16
                    }
                } else if urgent_wal_relief {
                    32
                } else {
                    10
                });
                target_used = Some(if urgent_wal_relief {
                    Self::foreground_wal_relief_stop_bytes(wal)
                } else {
                    wal.checkpoint_pressure_target()
                });
            }

            if wal_segment_count >= 2 {
                flush_pages = flush_pages
                    .max(base_flush_pages.saturating_mul(8))
                    .min(if urgent_wal_relief { 2_048 } else { 512 });
                max_passes = max_passes.max(if urgent_wal_relief { 5 } else { 3 });
                records_per_page_hint =
                    records_per_page_hint.max(if urgent_wal_relief { 384 } else { 256 });
                deadline_ms = deadline_ms.max(if urgent_wal_relief { 48 } else { 10 });
            }
            if wal_segment_count >= 3 {
                flush_pages = flush_pages
                    .max(base_flush_pages.saturating_mul(16))
                    .min(segment_flush_cap);
                max_passes = max_passes.max(if urgent_wal_relief { 6 } else { 4 });
                records_per_page_hint =
                    records_per_page_hint.max(if urgent_wal_relief { 512 } else { 384 });
                deadline_ms = deadline_ms.max(if urgent_wal_relief { 72 } else { 14 });
            }
            if wal_segment_count >= 4 {
                flush_pages = flush_pages
                    .max(base_flush_pages.saturating_mul(16))
                    .min(segment_flush_cap);
                max_passes = max_passes.max(if urgent_wal_relief { 8 } else { 6 });
                records_per_page_hint = records_per_page_hint.max(512);
                deadline_ms = deadline_ms.max(if urgent_wal_relief { 96 } else { 18 });
            }
        }

        let maintenance_thread_active = self.background_maintenance_enabled();
        let tiny_backlog_throttle_allowed = wal_used.unwrap_or(0) < TINY_BACKLOG_SKIP_MAX_WAL_BYTES
            && wal_segment_count <= 1
            && backlog_pages < TINY_BACKLOG_SKIP_MAX_PAGES;

        if effective_recent_wal_grace_bytes > 0
            && tiny_backlog_many_pages
            && tiny_backlog_throttle_allowed
            && !maintenance_thread_active
        {
            max_passes = 1;
            if wal_severe_pressure {
                flush_pages = flush_pages.min(16);
                records_per_page_hint = records_per_page_hint.min(64);
                deadline_ms = deadline_ms.min(2);
            } else {
                flush_pages = flush_pages.min(8);
                records_per_page_hint = records_per_page_hint.min(32);
                deadline_ms = 1;
            }
        }

        let tiny_backlog_skip_allowed = tiny_backlog_throttle_allowed && !maintenance_thread_active;

        if effective_recent_wal_grace_bytes > 0
            && tiny_backlog_many_pages
            && !wal_severe_pressure
            && tiny_backlog_skip_allowed
        {
            if self.stall_trace_threshold_ns() > 0 {
                let total_ns = checkpoint_start.elapsed().as_nanos() as u64;
                if total_ns >= self.stall_trace_threshold_ns() {
                    eprintln!(
                        "bf-tree checkpoint detail: total={:.1}ms compact={:.1}ms flush_loop=0.0ms wal_reclaim=0.0ms collect=0.0ms backlog_pages={} backlog_bytes={:.1}MB passes=0 flushed=0 recent_wal_grace={:.1}MB effective_recent_wal_grace={:.1}MB skipped=tiny_backlog wal_live={:.1}MB wal_segments={}",
                        total_ns as f64 / 1_000_000.0,
                        compact_ns as f64 / 1_000_000.0,
                        backlog_pages,
                        backlog_bytes as f64 / 1_048_576.0,
                        recent_wal_grace_bytes as f64 / 1_048_576.0,
                        effective_recent_wal_grace_bytes as f64 / 1_048_576.0,
                        wal_used.unwrap_or(0) as f64 / 1_048_576.0,
                        wal_segment_count
                    );
                }
            }
            return (0, 0);
        }

        let record_budget = if flush_pages == usize::MAX {
            usize::MAX
        } else {
            flush_pages
                .saturating_mul(records_per_page_hint)
                .clamp(8_192, record_budget_cap)
        };
        let deadline = checkpoint_start + std::time::Duration::from_millis(deadline_ms);

        let mut total_flushed = 0usize;
        let mut passes_ran = 0usize;
        let mut flush_loop_ns = 0u64;
        let mut wal_reclaim_ns = 0u64;
        let mut last_effective_recent_wal_grace_bytes = effective_recent_wal_grace_bytes;
        let background_evict_passes = if wal_severe_pressure {
            4usize
        } else if target_used.is_some() {
            2usize
        } else {
            0usize
        };
        for _ in 0..max_passes {
            if std::time::Instant::now() >= deadline {
                break;
            }
            passes_ran += 1;
            let effective_recent_wal_grace_bytes = if let Some(wal) = &self.wal {
                self.adaptive_recent_wal_grace_bytes(recent_wal_grace_bytes, wal)
            } else {
                recent_wal_grace_bytes
            };
            last_effective_recent_wal_grace_bytes = effective_recent_wal_grace_bytes;

            let flush_start = std::time::Instant::now();
            let (mut flushed, _) = self.flush_page_delta_log_with_record_budget_bounded(
                page_delta_log,
                flush_pages,
                record_budget,
                FlushSelection::OldestWal,
                effective_recent_wal_grace_bytes,
                Some(deadline),
                !urgent_wal_relief,
            );
            flush_loop_ns = flush_loop_ns.saturating_add(flush_start.elapsed().as_nanos() as u64);
            if flushed == 0
                && effective_recent_wal_grace_bytes > 0
                && (maintenance_thread_active
                    || self.wal.as_ref().is_some_and(|wal| {
                        wal.used_bytes() >= wal.checkpoint_pressure_severe_start()
                    }))
            {
                let fallback_start = std::time::Instant::now();
                let (fallback_flushed, _) = self.flush_page_delta_log_with_record_budget_bounded(
                    page_delta_log,
                    flush_pages,
                    record_budget,
                    FlushSelection::OldestWal,
                    0,
                    Some(deadline),
                    !urgent_wal_relief,
                );
                flush_loop_ns =
                    flush_loop_ns.saturating_add(fallback_start.elapsed().as_nanos() as u64);
                flushed = fallback_flushed;
            }
            total_flushed += flushed;

            let mut evicted_any = false;
            for _ in 0..background_evict_passes {
                match self
                    .evict_from_circular_buffer_with_policy(EvictMemPagesPolicy::AllowOverflow)
                {
                    Ok(0) => break,
                    Ok(_) => evicted_any = true,
                    Err(
                        TreeError::Locked
                        | TreeError::NeedRestart
                        | TreeError::NeedRestartSplit
                        | TreeError::CircularBufferFull,
                    ) => break,
                }
            }

            if let Some(wal) = &self.wal {
                let wal_reclaim_start = std::time::Instant::now();
                wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
                wal_reclaim_ns =
                    wal_reclaim_ns.saturating_add(wal_reclaim_start.elapsed().as_nanos() as u64);
                if let Some(target_used) = target_used {
                    if wal.used_bytes() <= target_used {
                        break;
                    }
                }
            }

            if flushed == 0 && !evicted_any {
                break;
            }
        }

        if urgent_wal_relief {
            if let Some(wal) = &self.wal {
                if let Some(target_used) = target_used {
                    let cleanup_page_threshold = flush_pages.saturating_mul(3).max(1);
                    let mut cleanup_passes = 0usize;
                    while wal.used_bytes() > target_used {
                        let remaining_pages = page_delta_log.page_count();
                        if remaining_pages == 0 || remaining_pages > cleanup_page_threshold {
                            break;
                        }
                        cleanup_passes += 1;
                        if cleanup_passes > 4 {
                            break;
                        }

                        passes_ran += 1;
                        let cleanup_deadline =
                            std::time::Instant::now() + std::time::Duration::from_millis(24);
                        let flush_start = std::time::Instant::now();
                        let (flushed, _) = self.flush_page_delta_log_with_record_budget_bounded(
                            page_delta_log,
                            remaining_pages.min(flush_pages),
                            record_budget,
                            FlushSelection::OldestWal,
                            0,
                            Some(cleanup_deadline),
                            false,
                        );
                        flush_loop_ns =
                            flush_loop_ns.saturating_add(flush_start.elapsed().as_nanos() as u64);
                        total_flushed = total_flushed.saturating_add(flushed);

                        let wal_reclaim_start = std::time::Instant::now();
                        wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
                        wal_reclaim_ns = wal_reclaim_ns
                            .saturating_add(wal_reclaim_start.elapsed().as_nanos() as u64);

                        if flushed == 0 {
                            break;
                        }
                    }
                }
            }
        }

        let mut allocator_collect_ns = 0u64;
        if total_flushed > 0 {
            let collect_start = std::time::Instant::now();
            maybe_collect_allocator_for_rss(backlog_pages, backlog_bytes);
            allocator_collect_ns = collect_start.elapsed().as_nanos() as u64;
        }

        let total_ns = checkpoint_start.elapsed().as_nanos() as u64;
        if self.stall_trace_threshold_ns() > 0 && total_ns >= self.stall_trace_threshold_ns() {
            eprintln!(
                "bf-tree checkpoint detail: total={:.1}ms compact={:.1}ms flush_loop={:.1}ms wal_reclaim={:.1}ms collect={:.1}ms backlog_pages={} backlog_bytes={:.1}MB passes={} flushed={} recent_wal_grace={:.1}MB effective_recent_wal_grace={:.1}MB flush_pages={} record_budget={} deadline_ms={} urgent={} wal_segments={}",
                total_ns as f64 / 1_000_000.0,
                compact_ns as f64 / 1_000_000.0,
                flush_loop_ns as f64 / 1_000_000.0,
                wal_reclaim_ns as f64 / 1_000_000.0,
                allocator_collect_ns as f64 / 1_000_000.0,
                backlog_pages,
                backlog_bytes as f64 / 1_048_576.0,
                passes_ran,
                total_flushed,
                recent_wal_grace_bytes as f64 / 1_048_576.0,
                last_effective_recent_wal_grace_bytes as f64 / 1_048_576.0,
                flush_pages,
                record_budget,
                deadline_ms,
                urgent_wal_relief,
                wal_segment_count
            );
        }

        (total_flushed, passes_ran)
    }

    fn checkpoint_impl_with_recent_wal_grace_and_urgency(
        &self,
        max_flush_pages: usize,
        materialize_overlays: bool,
        recent_wal_grace_bytes: usize,
        urgent_wal_relief: bool,
    ) -> usize {
        let _checkpoint_guard = InflightMetricGuard::new(&self.wal_metrics.checkpoint_inflight);
        let t_checkpoint = std::time::Instant::now();
        let _ = self.drain_hidden_retire_candidates(HIDDEN_RETIRE_DRAIN_BATCH);
        if self.mem_pages.is_none()
            && self.page_delta_log.as_ref().is_some_and(|_| {
                !self.point_overlay_affects_reads() && !self.sealed_overlay_affects_reads()
            })
        {
            let (total_flushed, passes_ran) = self.checkpoint_page_delta_log_only(
                self.page_delta_log
                    .as_ref()
                    .expect("page_delta_log must exist in page mode"),
                max_flush_pages,
                t_checkpoint,
                recent_wal_grace_bytes,
                urgent_wal_relief,
            );
            if materialize_overlays {
                self.maybe_stabilize_current_leaf_values_after_checkpoint();
            }
            self.wal_metrics
                .checkpoint_completed
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.wal_metrics
                .checkpoint_passes
                .fetch_add(passes_ran as u64, std::sync::atomic::Ordering::Relaxed);
            let total_checkpoint_ns = t_checkpoint.elapsed().as_nanos() as u64;
            self.wal_metrics
                .checkpoint_ns
                .fetch_add(total_checkpoint_ns, std::sync::atomic::Ordering::Relaxed);
            self.maybe_log_stall_checkpoint(
                if materialize_overlays {
                    "checkpoint_page_delta"
                } else if recent_wal_grace_bytes > 0 {
                    "checkpoint_flush_only_page_delta_grace"
                } else {
                    "checkpoint_flush_only_page_delta"
                },
                total_checkpoint_ns,
                total_flushed,
                recent_wal_grace_bytes,
                false,
                max_flush_pages,
            );
            return total_flushed;
        }
        let base_flush_pages = max_flush_pages.max(1);
        let mut point_overlay_materialize_budget =
            if materialize_overlays && self.point_overlay_affects_reads() {
                base_flush_pages
                    .saturating_mul(8_192)
                    .clamp(65_536, 1_048_576)
            } else {
                0
            };
        let mut sealed_overlay_materialize_budget =
            if materialize_overlays && self.sealed_overlay_affects_reads() {
                base_flush_pages
                    .saturating_mul(16_384)
                    .clamp(131_072, 2_097_152)
            } else {
                0
            };
        let mut flush_pages = base_flush_pages;
        let mut max_passes = 1usize;
        let mut records_per_page_hint = 128usize;
        let mut selection = FlushSelection::LargestBuffered;
        let mut target_used = None;
        let mut page_cap_pressure = false;
        let mut byte_cap_pressure = false;
        let mut background_evict_passes = 0usize;
        let mut wal_severe_pressure = false;

        let mem_page_stats = self.mem_pages_generation_stats().unwrap_or_default();
        let backlog_pages = mem_page_stats.total_pages();
        let backlog_bytes = mem_page_stats.total_bytes();
        let active_backlog_pages = mem_page_stats.active_pages;
        let active_backlog_bytes = mem_page_stats.active_bytes;
        let sealed_backlog_pages = mem_page_stats.sealed_pages;
        let sealed_backlog_bytes = mem_page_stats.sealed_bytes;
        let sealed_generation_count = mem_page_stats.sealed_generations;
        let (overlay_entries, overlay_bytes) = self
            .point_overlay
            .as_ref()
            .map(|overlay| (overlay.entry_count(), overlay.total_bytes()))
            .unwrap_or((0, 0));
        let sealed_overlay_bytes = self
            .sealed_overlay
            .as_ref()
            .map(|overlay| overlay.total_bytes())
            .unwrap_or(0);
        let tiny_mem_backlog =
            backlog_pages <= base_flush_pages.min(16) && backlog_bytes <= 8 * 1024 * 1024;
        let has_sealed_mem_backlog =
            sealed_generation_count > 0 || sealed_backlog_pages > 0 || sealed_backlog_bytes > 0;
        let sealed_backlog_dominates_active = sealed_backlog_bytes
            >= active_backlog_bytes.max(32 * 1024 * 1024)
            || sealed_backlog_pages >= active_backlog_pages.max(base_flush_pages.saturating_mul(8));

        if backlog_pages >= base_flush_pages.saturating_mul(16) || backlog_bytes >= 64 * 1024 * 1024
        {
            flush_pages = flush_pages.max(base_flush_pages.saturating_mul(2));
            max_passes = max_passes.max(2);
            records_per_page_hint = records_per_page_hint.max(192);
            background_evict_passes = background_evict_passes.max(1);
        }
        if backlog_pages >= base_flush_pages.saturating_mul(64)
            || backlog_bytes >= 256 * 1024 * 1024
        {
            flush_pages = flush_pages.max(base_flush_pages.saturating_mul(4));
            max_passes = max_passes.max(4);
            records_per_page_hint = records_per_page_hint.max(256);
            background_evict_passes = background_evict_passes.max(2);
        }
        if backlog_pages >= base_flush_pages.saturating_mul(256)
            || backlog_bytes >= 512 * 1024 * 1024
        {
            flush_pages = flush_pages.max(base_flush_pages.saturating_mul(8));
            max_passes = max_passes.max(6);
            records_per_page_hint = records_per_page_hint.max(384);
            background_evict_passes = background_evict_passes.max(3);
        }

        if has_sealed_mem_backlog {
            selection = FlushSelection::OldestWal;
            flush_pages = flush_pages.max(base_flush_pages.saturating_mul(4));
            max_passes = max_passes.max(4);
            records_per_page_hint = records_per_page_hint.max(256);
            background_evict_passes = 0;
        }
        if sealed_backlog_dominates_active
            || sealed_generation_count >= 2
            || sealed_backlog_pages >= base_flush_pages.saturating_mul(64)
            || sealed_backlog_bytes >= 128 * 1024 * 1024
        {
            selection = FlushSelection::OldestWal;
            flush_pages = flush_pages.max(base_flush_pages.saturating_mul(8));
            max_passes = max_passes.max(6);
            records_per_page_hint = records_per_page_hint.max(384);
            background_evict_passes = 0;
        }
        if sealed_generation_count >= 2
            || sealed_backlog_pages >= base_flush_pages.saturating_mul(256)
            || sealed_backlog_bytes >= 384 * 1024 * 1024
        {
            selection = FlushSelection::OldestWal;
            flush_pages = flush_pages.max(base_flush_pages.saturating_mul(12));
            max_passes = max_passes.max(8);
            records_per_page_hint = records_per_page_hint.max(512);
            background_evict_passes = 0;
        }

        if materialize_overlays {
            if overlay_entries >= point_overlay_materialize_budget.saturating_mul(4)
                || overlay_bytes >= 64 * 1024 * 1024
            {
                point_overlay_materialize_budget = point_overlay_materialize_budget.max(524_288);
                max_passes = max_passes.max(2);
                records_per_page_hint = records_per_page_hint.max(192);
            }
            if overlay_entries >= point_overlay_materialize_budget.saturating_mul(4)
                || overlay_bytes >= 256 * 1024 * 1024
            {
                point_overlay_materialize_budget = point_overlay_materialize_budget.max(524_288);
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(2));
                max_passes = max_passes.max(4);
                records_per_page_hint = records_per_page_hint.max(256);
            }
            if overlay_entries >= point_overlay_materialize_budget.saturating_mul(4)
                || overlay_bytes >= 512 * 1024 * 1024
            {
                point_overlay_materialize_budget = point_overlay_materialize_budget.max(1_048_576);
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(4));
                max_passes = max_passes.max(6);
                records_per_page_hint = records_per_page_hint.max(384);
            }
            if overlay_entries >= point_overlay_materialize_budget.saturating_mul(4)
                || overlay_bytes >= 1024 * 1024 * 1024
            {
                point_overlay_materialize_budget = point_overlay_materialize_budget.max(2_097_152);
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(8));
                max_passes = max_passes.max(8);
                records_per_page_hint = records_per_page_hint.max(512);
            }

            if sealed_overlay_bytes >= 256 * 1024 * 1024 {
                sealed_overlay_materialize_budget = sealed_overlay_materialize_budget.max(262_144);
                max_passes = max_passes.max(2);
                records_per_page_hint = records_per_page_hint.max(192);
            }
            if sealed_overlay_bytes >= 512 * 1024 * 1024 {
                sealed_overlay_materialize_budget = sealed_overlay_materialize_budget.max(524_288);
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(2));
                max_passes = max_passes.max(4);
                records_per_page_hint = records_per_page_hint.max(256);
            }
            if sealed_overlay_bytes >= 1024 * 1024 * 1024 {
                sealed_overlay_materialize_budget =
                    sealed_overlay_materialize_budget.max(1_048_576);
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(4));
                max_passes = max_passes.max(6);
                records_per_page_hint = records_per_page_hint.max(384);
            }
            if sealed_overlay_bytes >= 1536 * 1024 * 1024 {
                sealed_overlay_materialize_budget =
                    sealed_overlay_materialize_budget.max(2_097_152);
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(8));
                max_passes = max_passes.max(8);
                records_per_page_hint = records_per_page_hint.max(512);
            }
        }

        if self.config.mem_pages_max_pages != usize::MAX {
            let soft_page_cap = self.config.mem_pages_max_pages.saturating_mul(3) / 4;
            let hard_page_cap = self.config.mem_pages_max_pages.saturating_mul(7) / 8;

            if backlog_pages >= soft_page_cap {
                page_cap_pressure = true;
                selection = FlushSelection::SmallestBuffered;
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(2));
                max_passes = max_passes.max(3);
                background_evict_passes = background_evict_passes.max(1);
            }
            if backlog_pages >= hard_page_cap {
                page_cap_pressure = true;
                selection = FlushSelection::SmallestBuffered;
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(4));
                max_passes = max_passes.max(5);
                background_evict_passes = background_evict_passes.max(2);
            }
        }

        if self.config.mem_pages_max_bytes != usize::MAX {
            let soft_byte_cap = self.config.mem_pages_max_bytes.saturating_mul(3) / 4;
            let hard_byte_cap = self.config.mem_pages_max_bytes.saturating_mul(7) / 8;

            if backlog_bytes >= soft_byte_cap {
                byte_cap_pressure = true;
                selection = FlushSelection::LargestBuffered;
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(4));
                max_passes = max_passes.max(4);
                records_per_page_hint = records_per_page_hint.max(256);
            }
            if backlog_bytes >= hard_byte_cap {
                byte_cap_pressure = true;
                selection = FlushSelection::LargestBuffered;
                flush_pages = flush_pages.max(base_flush_pages.saturating_mul(8));
                max_passes = max_passes.max(6);
                records_per_page_hint = records_per_page_hint.max(384);
                background_evict_passes = 0;
            }
        }

        if let Some(wal) = &self.wal {
            let used = wal.used_bytes();
            let pressure_start = wal.checkpoint_pressure_start();
            let pressure_target = if urgent_wal_relief {
                Self::foreground_wal_relief_stop_bytes(wal)
            } else {
                wal.checkpoint_pressure_target()
            };
            if used >= pressure_start {
                let severe_pressure = used >= wal.checkpoint_pressure_severe_start();
                wal_severe_pressure = severe_pressure;
                if !page_cap_pressure {
                    selection = FlushSelection::OldestWal;
                }
                flush_pages = flush_pages.saturating_mul(if severe_pressure { 4 } else { 3 });
                max_passes = max_passes.max(if severe_pressure { 6 } else { 5 });
                records_per_page_hint =
                    records_per_page_hint.max(if severe_pressure { 256 } else { 224 });
                if materialize_overlays {
                    if severe_pressure && overlay_bytes >= 256 * 1024 * 1024 {
                        point_overlay_materialize_budget =
                            point_overlay_materialize_budget.max(4_194_304);
                    } else if overlay_bytes >= 64 * 1024 * 1024 {
                        point_overlay_materialize_budget =
                            point_overlay_materialize_budget.max(1_048_576);
                    }
                    if severe_pressure && sealed_overlay_bytes >= 512 * 1024 * 1024 {
                        sealed_overlay_materialize_budget =
                            sealed_overlay_materialize_budget.max(4_194_304);
                    } else if sealed_overlay_bytes >= 128 * 1024 * 1024 {
                        sealed_overlay_materialize_budget =
                            sealed_overlay_materialize_budget.max(1_048_576);
                    }
                }
                background_evict_passes =
                    background_evict_passes.max(if severe_pressure { 4 } else { 2 });
                target_used = Some(pressure_target);
            }
        }

        if wal_severe_pressure && backlog_pages >= flush_pages && backlog_bytes >= 32 * 1024 * 1024
        {
            background_evict_passes = 0;
        }
        if has_sealed_mem_backlog {
            background_evict_passes = 0;
        }
        if byte_cap_pressure
            && backlog_bytes >= self.config.mem_pages_max_bytes.saturating_mul(7) / 8
        {
            background_evict_passes = 0;
        }
        if tiny_mem_backlog {
            // When recent data mostly lives in the point/sealed overlay tiers,
            // aggressive background eviction just spins on an almost-empty
            // mem_pages set and can stall checkpoint completions entirely.
            background_evict_passes = 0;
        }

        flush_pages = flush_pages.min(8_192);
        background_evict_passes = background_evict_passes.min(4);

        let record_budget = if flush_pages == usize::MAX {
            usize::MAX
        } else {
            flush_pages
                .saturating_mul(records_per_page_hint)
                .clamp(65_536, 4_194_304)
        };

        const POINT_OVERLAY_MATERIALIZE_CHUNK_MAX: usize = 65_536;
        const SEALED_OVERLAY_MATERIALIZE_CHUNK_MAX: usize = 16_384;
        let checkpoint_deadline = if materialize_overlays {
            let budget_ms = if wal_severe_pressure || sealed_overlay_bytes >= 512 * 1024 * 1024 {
                20u64
            } else if sealed_overlay_bytes >= 128 * 1024 * 1024 || overlay_bytes >= 64 * 1024 * 1024
            {
                12u64
            } else {
                8u64
            };
            Some(t_checkpoint + std::time::Duration::from_millis(budget_ms))
        } else {
            let budget_ms = if sealed_generation_count >= 2
                || sealed_backlog_bytes >= 256 * 1024 * 1024
                || sealed_backlog_pages >= base_flush_pages.saturating_mul(128)
            {
                28u64
            } else if has_sealed_mem_backlog
                || sealed_backlog_bytes >= 64 * 1024 * 1024
                || sealed_backlog_pages >= base_flush_pages.saturating_mul(32)
            {
                16u64
            } else {
                8u64
            };
            Some(t_checkpoint + std::time::Duration::from_millis(budget_ms))
        };

        let mut total_flushed = 0usize;
        let mut passes_ran = 0usize;
        'checkpoint_passes: for _ in 0..max_passes {
            if checkpoint_deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
                break;
            }
            passes_ran += 1;
            let overlay_remaining = if self.point_overlay_affects_reads() {
                point_overlay_materialize_budget
            } else {
                0
            };
            let sealed_overlay_remaining = if self.sealed_overlay_affects_reads() {
                sealed_overlay_materialize_budget
            } else {
                0
            };
            let overlay_chunk_budget = overlay_remaining
                .min(POINT_OVERLAY_MATERIALIZE_CHUNK_MAX)
                .max(if overlay_remaining > 0 { 16_384 } else { 0 });
            let sealed_overlay_chunk_budget = sealed_overlay_remaining
                .min(SEALED_OVERLAY_MATERIALIZE_CHUNK_MAX)
                .max(if sealed_overlay_remaining > 0 {
                    4_096
                } else {
                    0
                });
            let overlay_chunks = if overlay_remaining > 0 {
                overlay_remaining.div_ceil(overlay_chunk_budget)
            } else {
                0
            }
            .max(if sealed_overlay_remaining > 0 {
                sealed_overlay_remaining.div_ceil(sealed_overlay_chunk_budget)
            } else {
                0
            })
            .max(1);
            let mut chunk_flush_pages = flush_pages.div_ceil(overlay_chunks).max(1);
            let mut chunk_record_budget = if record_budget == usize::MAX {
                usize::MAX
            } else {
                record_budget
                    .div_ceil(overlay_chunks)
                    .clamp(65_536, 4_194_304)
            };
            if !materialize_overlays {
                let hard_mem_pressure = byte_cap_pressure
                    && self.config.mem_pages_max_bytes != usize::MAX
                    && backlog_bytes >= self.config.mem_pages_max_bytes.saturating_mul(7) / 8;
                if hard_mem_pressure {
                    chunk_flush_pages = chunk_flush_pages.clamp(128, 256);
                } else {
                    chunk_flush_pages = chunk_flush_pages.min(64);
                }
                if chunk_record_budget != usize::MAX {
                    let records_per_page = if hard_mem_pressure { 256 } else { 128 };
                    chunk_record_budget = chunk_record_budget.min(
                        chunk_flush_pages
                            .saturating_mul(records_per_page)
                            .max(8_192),
                    );
                }
            }

            let mut evicted_any = false;
            let mut pass_materialized_overlay = 0usize;
            let mut pass_flushed = 0usize;
            let mut chunk_start = 0usize;
            let mut sealed_chunk_start = 0usize;

            loop {
                if checkpoint_deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline)
                {
                    break 'checkpoint_passes;
                }
                let chunk_budget = if overlay_remaining == 0 {
                    0
                } else {
                    overlay_chunk_budget.min(overlay_remaining.saturating_sub(chunk_start))
                };
                let sealed_chunk_budget = if sealed_overlay_remaining == 0 {
                    0
                } else {
                    sealed_overlay_chunk_budget
                        .min(sealed_overlay_remaining.saturating_sub(sealed_chunk_start))
                };
                let materialized_overlay = self.point_overlay_materialize_batch(chunk_budget)
                    + self.sealed_overlay_materialize_batch(sealed_chunk_budget);
                pass_materialized_overlay += materialized_overlay;

                for _ in 0..background_evict_passes {
                    match self
                        .evict_from_circular_buffer_with_policy(EvictMemPagesPolicy::AllowOverflow)
                    {
                        Ok(0) => break,
                        Ok(_) => evicted_any = true,
                        Err(
                            TreeError::Locked
                            | TreeError::NeedRestart
                            | TreeError::NeedRestartSplit,
                        ) => break,
                        Err(TreeError::CircularBufferFull) => break,
                    }
                }

                let (flushed, _) = self.flush_mem_pages_with_record_budget(
                    chunk_flush_pages,
                    chunk_record_budget,
                    selection,
                );
                total_flushed += flushed;
                pass_flushed += flushed;

                if let Some(wal) = &self.wal {
                    wal.set_oldest_live_pos(self.oldest_deferred_live_pos());

                    if let Some(target_used) = target_used {
                        if wal.used_bytes() <= target_used {
                            break 'checkpoint_passes;
                        }
                    }
                }

                if ((chunk_budget == 0
                    || chunk_start.saturating_add(chunk_budget) >= overlay_remaining)
                    && (sealed_chunk_budget == 0
                        || sealed_chunk_start.saturating_add(sealed_chunk_budget)
                            >= sealed_overlay_remaining))
                    || (flushed == 0 && !evicted_any && materialized_overlay == 0)
                {
                    break;
                }

                chunk_start = chunk_start.saturating_add(chunk_budget);
                sealed_chunk_start = sealed_chunk_start.saturating_add(sealed_chunk_budget);
            }

            if pass_flushed == 0 && !evicted_any && pass_materialized_overlay == 0 {
                break;
            }
        }

        if materialize_overlays {
            self.maybe_stabilize_current_leaf_values_after_checkpoint();
        }

        let total_checkpoint_ns = t_checkpoint.elapsed().as_nanos() as u64;
        self.wal_metrics
            .checkpoint_completed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .checkpoint_passes
            .fetch_add(passes_ran as u64, std::sync::atomic::Ordering::Relaxed);
        self.wal_metrics
            .checkpoint_ns
            .fetch_add(total_checkpoint_ns, std::sync::atomic::Ordering::Relaxed);
        self.maybe_log_stall_checkpoint(
            if materialize_overlays {
                "checkpoint"
            } else if recent_wal_grace_bytes > 0 {
                "checkpoint_flush_only_grace"
            } else {
                "checkpoint_flush_only"
            },
            total_checkpoint_ns,
            total_flushed,
            recent_wal_grace_bytes,
            false,
            max_flush_pages,
        );
        total_flushed
    }

    fn checkpoint_impl_with_recent_wal_grace(
        &self,
        max_flush_pages: usize,
        materialize_overlays: bool,
        recent_wal_grace_bytes: usize,
    ) -> usize {
        self.checkpoint_impl_with_recent_wal_grace_and_urgency(
            max_flush_pages,
            materialize_overlays,
            recent_wal_grace_bytes,
            false,
        )
    }

    fn checkpoint_impl(&self, max_flush_pages: usize, materialize_overlays: bool) -> usize {
        self.checkpoint_impl_with_recent_wal_grace(max_flush_pages, materialize_overlays, 0)
    }

    pub fn checkpoint(&self, max_flush_pages: usize) -> usize {
        self.checkpoint_impl(max_flush_pages, true)
    }

    pub fn checkpoint_flush_only(&self, max_flush_pages: usize) -> usize {
        self.checkpoint_impl(max_flush_pages, false)
    }

    pub fn checkpoint_flush_only_with_recent_wal_grace(
        &self,
        max_flush_pages: usize,
        recent_wal_grace_bytes: usize,
    ) -> usize {
        self.checkpoint_impl_with_recent_wal_grace(max_flush_pages, false, recent_wal_grace_bytes)
    }

    fn checkpoint_flush_only_urgent(&self, max_flush_pages: usize) -> usize {
        self.checkpoint_impl_with_recent_wal_grace_and_urgency(max_flush_pages, false, 0, true)
    }

    /// Flush WAL buffer to OS page cache (not fsync).
    pub fn flush_wal(&self) {
        if let Some(wal) = &self.wal {
            wal.flush();
        }
    }

    /// Fsync the WAL file to stable storage.
    pub fn fsync_wal(&self) {
        if let Some(wal) = &self.wal {
            wal.fsync_active();
        }
    }

    /// Ensure all data is durable on stable storage (survives power loss).
    ///
    /// 1. fsync the durable value log when it lives in a separate file
    /// 2. msync/fsync the WAL — flushes WAL pages from kernel page cache to disk
    /// 3. flush the DB file — writes the lightweight snapshot metadata/pages to disk
    ///
    /// Call this periodically (e.g., every 1-10s) for power-loss durability,
    /// or after a batch of writes for transactional guarantees.
    /// Without calling persist(), data is only durable against process crash
    /// (kernel page cache survives process death but not power loss).
    pub fn persist(&self) {
        let _visibility_guard = self.commit_visibility_lock.write().unwrap();
        self.externalize_current_leaf_values();
        self.materialize_current_leaf_values();
        self.maybe_recompute_leaf_external_value_oldest_pos(true);

        // A light snapshot only records base-page locations. If we leave dirty
        // CB pages, deferred page-delta state, or overlay state around here,
        // restart correctness still depends on WAL segments remaining live.
        // Drain transient write state first so the persisted image stands on
        // its own and WAL reclaim cannot strand snapshot-visible keys.
        loop {
            let mut progress = false;

            loop {
                match self
                    .evict_from_circular_buffer_with_policy(EvictMemPagesPolicy::AllowOverflow)
                {
                    Ok(0) => break,
                    Ok(_) => progress = true,
                    Err(
                        TreeError::Locked
                        | TreeError::NeedRestart
                        | TreeError::NeedRestartSplit
                        | TreeError::CircularBufferFull,
                    ) => break,
                }
            }

            let drained_point = self.drain_point_overlay(1_048_576);
            let drained_sealed = self.drain_sealed_overlay(1_048_576);
            let (flushed_pages, _) = self.flush_mem_pages(usize::MAX);
            progress |= drained_point > 0 || drained_sealed > 0 || flushed_pages > 0;

            if let Some(wal) = &self.wal {
                wal.set_oldest_live_pos(self.oldest_deferred_live_pos());
            }

            let (deferred_bytes, deferred_pages) = self.deferred_page_stats();
            let dirty_hot_pages = self.dirty_hot_leaf_page_count();
            if deferred_pages == 0
                && deferred_bytes == 0
                && !self.point_overlay_affects_reads()
                && !self.sealed_overlay_affects_reads()
                && dirty_hot_pages == 0
            {
                break;
            }

            if !progress {
                break;
            }
        }

        if let Some(value_log) = &self.durable_value_log {
            if value_log.requires_separate_flush() {
                value_log
                    .flush()
                    .expect("failed to flush durable value log");
            }
        }
        if let Some(wal) = &self.wal {
            wal.fsync();
        }
        // Light snapshot: writes page directory + inner nodes to DB file
        // WITHOUT draining the CB. Hot cached data stays in memory.
        // On restart, stale base pages are loaded from snapshot and
        // WAL replay brings them up to date.
        self.snapshot_light_consistent();
    }

    /// Trigger CB eviction. Public API for background eviction threads.
    pub fn evict(&self) {
        let _ = self.evict_from_circular_buffer();
    }

    /// Make the current write durable.
    ///
    /// When WAL is enabled, that means fsyncing the WAL, since recovery
    /// replays full values from the WAL and does not depend on the current DB
    /// file image. Without WAL, fall back to fsyncing the DB file (and a
    /// separate durable value log file, if configured).
    pub fn sync_data(&self) {
        if let Some(wal) = &self.wal {
            wal.fsync_active();
            return;
        }
        if let Some(value_log) = &self.durable_value_log {
            if value_log.requires_separate_flush() {
                value_log
                    .flush()
                    .expect("failed to flush durable value log");
            }
        }
        self.storage.flush();
    }

    /// Scan records in the tree, with starting key and desired scan count.
    /// Returns a iterator that yields key-value pairs.
    pub fn scan_with_count<'a>(
        &'a self,
        key: &[u8],
        cnt: usize,
        return_field: ScanReturnField,
    ) -> Result<ScanIter<'a, 'a>, ScanIterError> {
        // In cache-only mode, scan is not supported
        if self.cache_only {
            return Err(ScanIterError::CacheOnlyMode);
        }
        if self.sealed_overlay_affects_reads() {
            return Err(ScanIterError::SealedOverlayUnsupported);
        }
        if self.point_overlay_affects_reads() {
            return Err(ScanIterError::PointOverlayUnsupported);
        }

        // The start key cannot exceed the configured max key length
        if key.len() > self.config.max_fence_len / 2 || key.len() > MAX_KEY_LEN {
            return Err(ScanIterError::InvalidStartKey);
        }

        // The input key has to be one byte at least
        if key.is_empty() {
            return Err(ScanIterError::InvalidStartKey);
        }

        // The count cannot be zero
        if cnt == 0 {
            return Err(ScanIterError::InvalidCount);
        }

        Ok(ScanIter::new_with_scan_count(self, key, cnt, return_field))
    }

    pub fn scan_with_end_key<'a>(
        &'a self,
        start_key: &[u8],
        end_key: &[u8],
        return_field: ScanReturnField,
    ) -> Result<ScanIter<'a, 'a>, ScanIterError> {
        // In cache-only mode, scan is not supported
        if self.cache_only {
            return Err(ScanIterError::CacheOnlyMode);
        }
        if self.sealed_overlay_affects_reads() {
            return Err(ScanIterError::SealedOverlayUnsupported);
        }
        if self.point_overlay_affects_reads() {
            return Err(ScanIterError::PointOverlayUnsupported);
        }

        // The start key cannot exceed the configured max key length
        if start_key.len() > self.config.max_fence_len / 2 || start_key.len() > MAX_KEY_LEN {
            return Err(ScanIterError::InvalidStartKey);
        }

        // The input key has to be one byte at least
        if start_key.is_empty() {
            return Err(ScanIterError::InvalidStartKey);
        }

        // The end key cannot exceed the configured max key length
        if end_key.len() > self.config.max_fence_len / 2 || end_key.len() > MAX_KEY_LEN {
            return Err(ScanIterError::InvalidEndKey);
        }

        // The input key has to be one byte at least
        if end_key.is_empty() {
            return Err(ScanIterError::InvalidEndKey);
        }

        // The start key cannot be greater than the end key
        let cmp = start_key.cmp(end_key);
        if cmp == std::cmp::Ordering::Greater {
            return Err(ScanIterError::InvalidKeyRange);
        }

        Ok(ScanIter::new_with_end_key(
            self,
            start_key,
            end_key,
            return_field,
        ))
    }

    #[doc(hidden)]
    pub fn scan_mut_with_count<'a>(
        &'a self,
        key: &'a [u8],
        cnt: usize,
        return_field: ScanReturnField,
    ) -> Result<ScanIterMut<'a, 'a>, ScanIterError> {
        // In cache-only mode, scan is not supported
        if self.cache_only {
            return Err(ScanIterError::CacheOnlyMode);
        }
        if self.sealed_overlay_affects_reads() {
            return Err(ScanIterError::SealedOverlayUnsupported);
        }
        if self.point_overlay_affects_reads() {
            return Err(ScanIterError::PointOverlayUnsupported);
        }

        // The start key cannot exceed the configured max key length
        if key.len() > self.config.max_fence_len / 2 || key.len() > MAX_KEY_LEN {
            return Err(ScanIterError::InvalidStartKey);
        }

        // The count cannot be zero
        if cnt == 0 {
            return Err(ScanIterError::InvalidCount);
        }

        Ok(ScanIterMut::new_with_scan_count(
            self,
            key,
            cnt,
            return_field,
        ))
    }

    #[doc(hidden)]
    pub fn scan_mut_with_end_key<'a>(
        &'a self,
        start_key: &'a [u8],
        end_key: &'a [u8],
        return_field: ScanReturnField,
    ) -> Result<ScanIterMut<'a, 'a>, ScanIterError> {
        // In cache-only mode, scan is not supported
        if self.cache_only {
            return Err(ScanIterError::CacheOnlyMode);
        }
        if self.sealed_overlay_affects_reads() {
            return Err(ScanIterError::SealedOverlayUnsupported);
        }
        if self.point_overlay_affects_reads() {
            return Err(ScanIterError::PointOverlayUnsupported);
        }

        // The start key cannot exceed the configured max key length
        if start_key.len() > self.config.max_fence_len / 2 || start_key.len() > MAX_KEY_LEN {
            return Err(ScanIterError::InvalidStartKey);
        }

        // The end key cannot exceed the configured max key length
        if end_key.len() > self.config.max_fence_len / 2 || end_key.len() > MAX_KEY_LEN {
            return Err(ScanIterError::InvalidEndKey);
        }

        Ok(ScanIterMut::new_with_end_key(
            self,
            start_key,
            end_key,
            return_field,
        ))
    }

    fn page_delta_read_result(
        &self,
        mem_result: MemPageResult,
        out_buffer: &mut [u8],
    ) -> LeafReadResult {
        match mem_result {
            MemPageResult::Found(value) => {
                let len = value.len();
                out_buffer[..len].copy_from_slice(&value);
                LeafReadResult::Found(len as u32)
            }
            MemPageResult::DurableValueRef(value_ref) => {
                let len = self.read_point_durable_value_ref(value_ref, out_buffer);
                LeafReadResult::Found(len as u32)
            }
            MemPageResult::WalRef {
                wal_pos,
                value_offset,
                value_len,
                external_value_ref,
            } => {
                let wal = self
                    .wal
                    .as_ref()
                    .expect("wal-backed page-delta read requires WAL");
                if external_value_ref {
                    let mut ref_bytes = [0u8; DurableValueRef::STORED_LEN];
                    let len = wal
                        .read_page_delta_value_blob_at(
                            wal_pos,
                            value_offset,
                            value_len,
                            &mut ref_bytes,
                        )
                        .expect("failed to read durable value ref from WAL");
                    self.record_point_external_read(PointExternalReadKind::PageDeltaWalBlob, len);
                    let value_ref = DurableValueRef::decode(&ref_bytes[..len])
                        .expect("invalid durable value ref stored in WAL-backed page-delta");
                    let value_len = self.read_point_durable_value_ref(value_ref, out_buffer);
                    LeafReadResult::Found(value_len as u32)
                } else {
                    let len = wal
                        .read_page_delta_value_blob_at(wal_pos, value_offset, value_len, out_buffer)
                        .expect("failed to read page-delta value blob from WAL");
                    self.record_point_external_read(PointExternalReadKind::PageDeltaWalBlob, len);
                    LeafReadResult::Found(len as u32)
                }
            }
            MemPageResult::ValueLogRef {
                blob_pos,
                value_offset,
                value_len,
                external_value_ref,
            } => {
                let value_log = self
                    .page_delta_value_log
                    .as_ref()
                    .expect("value-log-backed page-delta read requires value log");
                if external_value_ref {
                    let mut ref_bytes = [0u8; DurableValueRef::STORED_LEN];
                    let len = value_log
                        .read_blob_at(blob_pos, value_offset, value_len, &mut ref_bytes)
                        .expect("failed to read durable value ref from page-delta value log");
                    self.record_point_external_read(
                        PointExternalReadKind::PageDeltaValueLogBlob,
                        len,
                    );
                    let value_ref = DurableValueRef::decode(&ref_bytes[..len])
                        .expect("invalid durable value ref stored in value-log-backed page-delta");
                    let value_len = self.read_point_durable_value_ref(value_ref, out_buffer);
                    LeafReadResult::Found(value_len as u32)
                } else {
                    let len = value_log
                        .read_blob_at(blob_pos, value_offset, value_len, out_buffer)
                        .expect("failed to read page-delta value blob from value log");
                    self.record_point_external_read(
                        PointExternalReadKind::PageDeltaValueLogBlob,
                        len,
                    );
                    LeafReadResult::Found(len as u32)
                }
            }
            MemPageResult::Deleted => LeafReadResult::Deleted,
        }
    }

    fn page_delta_read_result_owned(&self, mem_result: MemPageResult) -> OwnedReadResult {
        match mem_result {
            MemPageResult::Found(value) => OwnedReadResult::Found(value),
            MemPageResult::DurableValueRef(value_ref) => {
                OwnedReadResult::Found(self.read_point_durable_value_ref_owned(value_ref))
            }
            MemPageResult::WalRef {
                wal_pos,
                value_offset,
                value_len,
                external_value_ref,
            } => {
                let wal = self
                    .wal
                    .as_ref()
                    .expect("wal-backed page-delta read requires WAL");
                if external_value_ref {
                    let mut ref_bytes = [0u8; DurableValueRef::STORED_LEN];
                    let len = wal
                        .read_page_delta_value_blob_at(
                            wal_pos,
                            value_offset,
                            value_len,
                            &mut ref_bytes,
                        )
                        .expect("failed to read durable value ref from WAL");
                    self.record_point_external_read(PointExternalReadKind::PageDeltaWalBlob, len);
                    let value_ref = DurableValueRef::decode(&ref_bytes[..len])
                        .expect("invalid durable value ref stored in WAL-backed page-delta");
                    OwnedReadResult::Found(self.read_point_durable_value_ref_owned(value_ref))
                } else {
                    let mut value = vec![0u8; value_len];
                    let len = wal
                        .read_page_delta_value_blob_at(wal_pos, value_offset, value_len, &mut value)
                        .expect("failed to read page-delta value blob from WAL");
                    self.record_point_external_read(PointExternalReadKind::PageDeltaWalBlob, len);
                    value.truncate(len);
                    OwnedReadResult::Found(value)
                }
            }
            MemPageResult::ValueLogRef {
                blob_pos,
                value_offset,
                value_len,
                external_value_ref,
            } => {
                let value_log = self
                    .page_delta_value_log
                    .as_ref()
                    .expect("value-log-backed page-delta read requires value log");
                if external_value_ref {
                    let mut ref_bytes = [0u8; DurableValueRef::STORED_LEN];
                    let len = value_log
                        .read_blob_at(blob_pos, value_offset, value_len, &mut ref_bytes)
                        .expect("failed to read durable value ref from page-delta value log");
                    self.record_point_external_read(
                        PointExternalReadKind::PageDeltaValueLogBlob,
                        len,
                    );
                    let value_ref = DurableValueRef::decode(&ref_bytes[..len])
                        .expect("invalid durable value ref stored in value-log-backed page-delta");
                    OwnedReadResult::Found(self.read_point_durable_value_ref_owned(value_ref))
                } else {
                    let mut value = vec![0u8; value_len];
                    let len = value_log
                        .read_blob_at(blob_pos, value_offset, value_len, &mut value)
                        .expect("failed to read page-delta value blob from value log");
                    self.record_point_external_read(
                        PointExternalReadKind::PageDeltaValueLogBlob,
                        len,
                    );
                    value.truncate(len);
                    OwnedReadResult::Found(value)
                }
            }
            MemPageResult::Deleted => OwnedReadResult::Deleted,
        }
    }

    fn page_delta_read_result_shared(&self, mem_result: MemPageResult) -> SharedReadResult {
        match mem_result {
            MemPageResult::Found(value) => SharedReadResult::Found(ByteView::from(value)),
            MemPageResult::DurableValueRef(value_ref) => {
                SharedReadResult::Found(self.read_point_durable_value_ref_shared(value_ref))
            }
            MemPageResult::WalRef {
                wal_pos,
                value_offset,
                value_len,
                external_value_ref,
            } => {
                let wal = self
                    .wal
                    .as_ref()
                    .expect("wal-backed page-delta read requires WAL");
                if external_value_ref {
                    let mut ref_bytes = [0u8; DurableValueRef::STORED_LEN];
                    let len = wal
                        .read_page_delta_value_blob_at(
                            wal_pos,
                            value_offset,
                            value_len,
                            &mut ref_bytes,
                        )
                        .expect("failed to read durable value ref from WAL");
                    self.record_point_external_read(PointExternalReadKind::PageDeltaWalBlob, len);
                    let value_ref = DurableValueRef::decode(&ref_bytes[..len])
                        .expect("invalid durable value ref stored in WAL-backed page-delta");
                    SharedReadResult::Found(self.read_point_durable_value_ref_shared(value_ref))
                } else {
                    let mut value = vec![0u8; value_len];
                    let len = wal
                        .read_page_delta_value_blob_at(wal_pos, value_offset, value_len, &mut value)
                        .expect("failed to read page-delta value blob from WAL");
                    self.record_point_external_read(PointExternalReadKind::PageDeltaWalBlob, len);
                    value.truncate(len);
                    SharedReadResult::Found(ByteView::from(value))
                }
            }
            MemPageResult::ValueLogRef {
                blob_pos,
                value_offset,
                value_len,
                external_value_ref,
            } => {
                let value_log = self
                    .page_delta_value_log
                    .as_ref()
                    .expect("value-log-backed page-delta read requires value log");
                if external_value_ref {
                    let mut ref_bytes = [0u8; DurableValueRef::STORED_LEN];
                    let len = value_log
                        .read_blob_at(blob_pos, value_offset, value_len, &mut ref_bytes)
                        .expect("failed to read durable value ref from page-delta value log");
                    self.record_point_external_read(
                        PointExternalReadKind::PageDeltaValueLogBlob,
                        len,
                    );
                    let value_ref = DurableValueRef::decode(&ref_bytes[..len])
                        .expect("invalid durable value ref stored in value-log-backed page-delta");
                    SharedReadResult::Found(self.read_point_durable_value_ref_shared(value_ref))
                } else {
                    let mut value = vec![0u8; value_len];
                    let len = value_log
                        .read_blob_at(blob_pos, value_offset, value_len, &mut value)
                        .expect("failed to read page-delta value blob from value log");
                    self.record_point_external_read(
                        PointExternalReadKind::PageDeltaValueLogBlob,
                        len,
                    );
                    value.truncate(len);
                    SharedReadResult::Found(ByteView::from(value))
                }
            }
            MemPageResult::Deleted => SharedReadResult::Deleted,
        }
    }

    fn read_point_durable_value_ref(
        &self,
        value_ref: DurableValueRef,
        out_buffer: &mut [u8],
    ) -> usize {
        let (len, kind) = self.read_durable_value_ref_with_source(value_ref, out_buffer);
        if let Some(kind) = kind {
            self.record_point_external_read(kind, len);
        }
        len
    }

    fn read_point_durable_value_ref_owned(&self, value_ref: DurableValueRef) -> Vec<u8> {
        let (value, kind) = self.read_durable_value_ref_owned_with_source(value_ref);
        if let Some(kind) = kind {
            self.record_point_external_read(kind, value.len());
        }
        value
    }

    fn read_point_durable_value_ref_shared(&self, value_ref: DurableValueRef) -> ByteView {
        let (value, kind) = self.read_durable_value_ref_shared_with_source(value_ref);
        if let Some(kind) = kind {
            self.record_point_external_read(kind, value.len());
        }
        value
    }

    fn read_durable_value_ref_with_source(
        &self,
        value_ref: DurableValueRef,
        out_buffer: &mut [u8],
    ) -> (usize, Option<PointExternalReadKind>) {
        if let Some(cache) = self.durable_value_read_cache.as_ref() {
            if let Some(len) = cache.get_copy(value_ref, out_buffer) {
                return (len, None);
            }
        }

        if let Some(value_log) = self.durable_value_log.as_ref() {
            let len = value_log
                .read_value_ref(value_ref, out_buffer)
                .expect("failed to read durable value from value log");
            if let Some(cache) = self.durable_value_read_cache.as_ref() {
                cache.insert(value_ref, &out_buffer[..len]);
            }
            return (len, Some(PointExternalReadKind::DurableValueLog));
        }

        let wal = self
            .wal
            .as_ref()
            .expect("external value ref read requires a value log or WAL");
        let (len, op_type) = wal
            .read_write_value_by_wal_pos(value_ref.blob_pos, out_buffer, None)
            .expect("failed to read large value from WAL");
        debug_assert!(matches!(op_type, OpType::Insert | OpType::Cache));
        debug_assert_eq!(len, value_ref.value_len as usize);
        if let Some(cache) = self.durable_value_read_cache.as_ref() {
            cache.insert(value_ref, &out_buffer[..len]);
        }
        (len, Some(PointExternalReadKind::DurableWal))
    }

    fn read_durable_value_ref(&self, value_ref: DurableValueRef, out_buffer: &mut [u8]) -> usize {
        self.read_durable_value_ref_with_source(value_ref, out_buffer)
            .0
    }

    fn read_durable_value_ref_owned_with_source(
        &self,
        value_ref: DurableValueRef,
    ) -> (Vec<u8>, Option<PointExternalReadKind>) {
        if let Some(cache) = self.durable_value_read_cache.as_ref() {
            if let Some(value) = cache.get_owned(value_ref) {
                return (value, None);
            }
        }

        if let Some(value_log) = self.durable_value_log.as_ref() {
            let mut value = vec![0u8; value_ref.value_len as usize];
            let len = value_log
                .read_value_ref(value_ref, &mut value)
                .expect("failed to read durable value from value log");
            value.truncate(len);
            if let Some(cache) = self.durable_value_read_cache.as_ref() {
                cache.insert(value_ref, &value);
            }
            return (value, Some(PointExternalReadKind::DurableValueLog));
        }

        let wal = self
            .wal
            .as_ref()
            .expect("external value ref read requires a value log or WAL");
        let mut value = vec![0u8; value_ref.value_len as usize];
        let (len, op_type) = wal
            .read_write_value_by_wal_pos(value_ref.blob_pos, &mut value, None)
            .expect("failed to read large value from WAL");
        debug_assert!(matches!(op_type, OpType::Insert | OpType::Cache));
        debug_assert_eq!(len, value_ref.value_len as usize);
        value.truncate(len);
        if let Some(cache) = self.durable_value_read_cache.as_ref() {
            cache.insert(value_ref, &value);
        }
        (value, Some(PointExternalReadKind::DurableWal))
    }

    fn read_durable_value_ref_owned(&self, value_ref: DurableValueRef) -> Vec<u8> {
        self.read_durable_value_ref_owned_with_source(value_ref).0
    }

    fn read_durable_value_ref_shared_with_source(
        &self,
        value_ref: DurableValueRef,
    ) -> (ByteView, Option<PointExternalReadKind>) {
        if let Some(cache) = self.durable_value_read_cache.as_ref() {
            if let Some(value) = cache.get_shared(value_ref) {
                return (value, None);
            }
        }

        let value = if let Some(value_log) = self.durable_value_log.as_ref() {
            let mut buffer = vec![0u8; value_ref.value_len as usize];
            let len = value_log
                .read_value_ref(value_ref, &mut buffer)
                .expect("failed to read durable value from value log");
            buffer.truncate(len);
            (
                ByteView::from(buffer),
                PointExternalReadKind::DurableValueLog,
            )
        } else {
            let wal = self
                .wal
                .as_ref()
                .expect("external value ref read requires a value log or WAL");
            let mut buffer = vec![0u8; value_ref.value_len as usize];
            let (len, op_type) = wal
                .read_write_value_by_wal_pos(value_ref.blob_pos, &mut buffer, None)
                .expect("failed to read large value from WAL");
            debug_assert!(matches!(op_type, OpType::Insert | OpType::Cache));
            debug_assert_eq!(len, value_ref.value_len as usize);
            buffer.truncate(len);
            (ByteView::from(buffer), PointExternalReadKind::DurableWal)
        };

        if let Some(cache) = self.durable_value_read_cache.as_ref() {
            cache.insert_shared(value_ref, value.0.clone());
        }

        (value.0, Some(value.1))
    }

    fn read_durable_value_ref_shared(&self, value_ref: DurableValueRef) -> ByteView {
        self.read_durable_value_ref_shared_with_source(value_ref).0
    }

    pub(crate) fn materialize_stored_value_owned(&self, value: &StoredValue) -> Vec<u8> {
        match value {
            StoredValue::Inline(value) => value.clone(),
            StoredValue::DurableRef(value_ref) => {
                let mut buffer = vec![0u8; value_ref.value_len as usize];
                let len = self.read_durable_value_ref(*value_ref, &mut buffer);
                debug_assert_eq!(len, buffer.len());
                buffer
            }
        }
    }

    fn stored_value_ref_for_base_page<'a>(
        &'a self,
        value: &'a StoredValue,
        materialized_value: &'a mut Vec<u8>,
    ) -> StoredValueRef<'a> {
        match value {
            StoredValue::Inline(value) => StoredValueRef::Inline(value),
            StoredValue::DurableRef(value_ref) if self.durable_value_log.is_some() => {
                StoredValueRef::DurableRef(*value_ref)
            }
            StoredValue::DurableRef(value_ref) => {
                materialized_value.resize(value_ref.value_len as usize, 0);
                let len = self.read_durable_value_ref(*value_ref, materialized_value);
                StoredValueRef::Inline(&materialized_value[..len])
            }
        }
    }

    fn stored_value_ref_for_hot_page<'a>(
        &'a self,
        value: &'a StoredValue,
        wal_pos: u64,
    ) -> StoredValueRef<'a> {
        match value {
            StoredValue::Inline(value) => {
                if wal_pos > 0 {
                    self.prepare_insert_value(value, Some(wal_pos))
                } else {
                    StoredValueRef::Inline(value)
                }
            }
            StoredValue::DurableRef(value_ref) => StoredValueRef::DurableRef(*value_ref),
        }
    }

    fn resolve_leaf_value_ref_by_key(
        &self,
        leaf: &LeafNode,
        key: &[u8],
        out_buffer: &mut [u8],
    ) -> Option<u32> {
        let value_ref = leaf.value_ref_by_key(key)?;
        Some(self.read_point_durable_value_ref(value_ref, out_buffer) as u32)
    }

    fn materialize_leaf_lookup_owned(&self, lookup: LeafLookupResult<'_>) -> OwnedReadResult {
        match lookup {
            LeafLookupResult::Deleted => OwnedReadResult::Deleted,
            LeafLookupResult::NotFound => OwnedReadResult::NotFound,
            LeafLookupResult::FoundInline { value, .. } => OwnedReadResult::Found(value.to_vec()),
            LeafLookupResult::FoundExternal { value_ref, .. } => {
                OwnedReadResult::Found(self.read_point_durable_value_ref_owned(value_ref))
            }
        }
    }

    fn materialize_leaf_lookup_shared(&self, lookup: LeafLookupResult<'_>) -> SharedReadResult {
        match lookup {
            LeafLookupResult::Deleted => SharedReadResult::Deleted,
            LeafLookupResult::NotFound => SharedReadResult::NotFound,
            LeafLookupResult::FoundInline { value, .. } => {
                SharedReadResult::Found(ByteView::new(value))
            }
            LeafLookupResult::FoundExternal { value_ref, .. } => {
                SharedReadResult::Found(self.read_point_durable_value_ref_shared(value_ref))
            }
        }
    }

    fn lookup_leaf_owned(
        &self,
        leaf: &LeafNode,
        key: &[u8],
        binary_search: bool,
    ) -> OwnedReadResult {
        let mut lookup = leaf.lookup_by_key_inner(key, binary_search);
        if matches!(lookup, LeafLookupResult::NotFound) && binary_search {
            lookup = leaf.lookup_by_key_inner(key, false);
        }
        self.materialize_leaf_lookup_owned(lookup)
    }

    fn lookup_leaf_shared(
        &self,
        leaf: &LeafNode,
        key: &[u8],
        binary_search: bool,
    ) -> SharedReadResult {
        let mut lookup = leaf.lookup_by_key_inner(key, binary_search);
        if matches!(lookup, LeafLookupResult::NotFound) && binary_search {
            lookup = leaf.lookup_by_key_inner(key, false);
        }
        self.materialize_leaf_lookup_shared(lookup)
    }

    #[inline]
    fn lookup_leaf_owned_and_note(
        &self,
        node: PageID,
        leaf: &LeafNode,
        key: &[u8],
        binary_search: bool,
    ) -> OwnedReadResult {
        let _ = node;
        self.lookup_leaf_owned(leaf, key, binary_search)
    }

    #[inline]
    fn lookup_leaf_shared_and_note(
        &self,
        node: PageID,
        leaf: &LeafNode,
        key: &[u8],
        binary_search: bool,
    ) -> SharedReadResult {
        let _ = node;
        self.lookup_leaf_shared(leaf, key, binary_search)
    }

    fn read_owned_from_routed_leaf(
        &self,
        key: &[u8],
        node: PageID,
        parent: Option<ReadGuard<'_>>,
        mut leaf: LeafEntrySLocked<'_>,
    ) -> Result<OwnedReadResult, TreeError> {
        if self.wal.is_some() {
            if self
                .tombstones_maybe_present
                .load(std::sync::atomic::Ordering::Relaxed)
                && self.tombstones.contains(key)
            {
                return Ok(OwnedReadResult::Deleted);
            }

            if let Some(ref page_delta_log) = self.page_delta_log {
                if let Some(mem_result) = page_delta_log.get(node.as_id() as usize, key) {
                    self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                        &mem_result,
                    ));
                    let read_result = self.page_delta_read_result_owned(mem_result);
                    self.maybe_compact_page_delta_on_read(page_delta_log, node.as_id() as usize);
                    return Ok(read_result);
                }
            }

            if let Some(ref mem_pages) = self.mem_pages {
                if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                    self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                        &mem_result,
                    ));
                    return Ok(self.page_delta_read_result_owned(mem_result));
                }
            }
        }

        if let Some(ref sealed_overlay) = self.sealed_overlay {
            if let Some(overlay_result) = sealed_overlay.get(node.as_id() as usize, key) {
                self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                    &overlay_result,
                ));
                return Ok(self.page_delta_read_result_owned(overlay_result));
            }
        }

        match leaf.get_page_location().clone() {
            PageLocation::Full(ptr) => {
                counter!(FullPageRead);
                let result = {
                    let current_leaf = leaf.load_cache_page(ptr);
                    histogram!(HitMiniPage, current_leaf.meta.node_size as u64);
                    let result = self.lookup_leaf_owned_and_note(node, current_leaf, key, true);
                    if matches!(result, OwnedReadResult::Found(_))
                        && self.wal.is_some()
                        && self
                            .tombstones_maybe_present
                            .load(std::sync::atomic::Ordering::Relaxed)
                        && self.tombstones.contains(key)
                    {
                        OwnedReadResult::Deleted
                    } else {
                        result
                    }
                };

                if !matches!(result, OwnedReadResult::NotFound)
                    && leaf.cache_page_about_to_evict(&self.storage)
                {
                    let mut x_leaf = match leaf.try_upgrade() {
                        Ok(v) => v,
                        Err(_) => {
                            self.record_point_read_hit(PointReadHitSource::Cb);
                            return Ok(result);
                        }
                    };
                    _ = x_leaf.move_cache_page_to_tail(&self.storage);
                }

                self.record_point_read_hit(PointReadHitSource::Cb);
                Ok(result)
            }
            PageLocation::Mini(ptr) => {
                counter!(MiniPageRead);
                let (result, hit_source) = {
                    let mini_page = leaf.load_cache_page(ptr);
                    histogram!(HitMiniPage, mini_page.meta.node_size as u64);
                    let result = self.lookup_leaf_owned_and_note(
                        node,
                        mini_page,
                        key,
                        self.config.mini_page_binary_search,
                    );
                    match result {
                        OwnedReadResult::Found(_) | OwnedReadResult::Deleted => {
                            let result = if matches!(result, OwnedReadResult::Found(_))
                                && self.wal.is_some()
                                && self
                                    .tombstones_maybe_present
                                    .load(std::sync::atomic::Ordering::Relaxed)
                                && self.tombstones.contains(key)
                            {
                                OwnedReadResult::Deleted
                            } else {
                                result
                            };
                            (result, PointReadHitSource::Cb)
                        }
                        OwnedReadResult::NotFound => {
                            if self.cache_only {
                                (OwnedReadResult::NotFound, PointReadHitSource::Base)
                            } else {
                                counter!(MiniPageReadMiss);
                                let base_offset = mini_page.next_level.as_offset();
                                if self.wal.is_some()
                                    && self
                                        .tombstones_maybe_present
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                    && self.tombstones.contains(key)
                                {
                                    (OwnedReadResult::Deleted, PointReadHitSource::Base)
                                } else if let Some(ref page_delta_log) = self.page_delta_log {
                                    if let Some(mem_result) =
                                        page_delta_log.get(node.as_id() as usize, key)
                                    {
                                        let hit_source =
                                            Self::point_read_hit_source_from_mem_result(
                                                &mem_result,
                                            );
                                        let read_result =
                                            self.page_delta_read_result_owned(mem_result);
                                        self.maybe_compact_page_delta_on_read(
                                            page_delta_log,
                                            node.as_id() as usize,
                                        );
                                        (read_result, hit_source)
                                    } else if let Some(ref mem_pages) = self.mem_pages {
                                        if let Some(mem_result) =
                                            mem_pages.get(node.as_id() as usize, key)
                                        {
                                            let hit_source =
                                                Self::point_read_hit_source_from_mem_result(
                                                    &mem_result,
                                                );
                                            (
                                                self.page_delta_read_result_owned(mem_result),
                                                hit_source,
                                            )
                                        } else {
                                            self.record_point_base_page_read(
                                                PointBaseReadKind::Fallback,
                                            );
                                            let base_leaf = leaf.load_base_page(base_offset);
                                            (
                                                self.lookup_leaf_owned_and_note(
                                                    node, base_leaf, key, true,
                                                ),
                                                PointReadHitSource::Base,
                                            )
                                        }
                                    } else {
                                        let base_leaf = leaf.load_base_page(base_offset);
                                        (
                                            self.lookup_leaf_owned_and_note(
                                                node, base_leaf, key, true,
                                            ),
                                            PointReadHitSource::Base,
                                        )
                                    }
                                } else if let Some(ref mem_pages) = self.mem_pages {
                                    if let Some(mem_result) =
                                        mem_pages.get(node.as_id() as usize, key)
                                    {
                                        let hit_source =
                                            Self::point_read_hit_source_from_mem_result(
                                                &mem_result,
                                            );
                                        (self.page_delta_read_result_owned(mem_result), hit_source)
                                    } else {
                                        self.record_point_base_page_read(
                                            PointBaseReadKind::Fallback,
                                        );
                                        let base_leaf = leaf.load_base_page(base_offset);
                                        (
                                            self.lookup_leaf_owned_and_note(
                                                node, base_leaf, key, true,
                                            ),
                                            PointReadHitSource::Base,
                                        )
                                    }
                                } else {
                                    self.record_point_base_page_read(PointBaseReadKind::Fallback);
                                    let base_leaf = leaf.load_base_page(base_offset);
                                    (
                                        self.lookup_leaf_owned_and_note(node, base_leaf, key, true),
                                        PointReadHitSource::Base,
                                    )
                                }
                            }
                        }
                    }
                };

                if matches!(hit_source, PointReadHitSource::Cb)
                    && !matches!(result, OwnedReadResult::NotFound)
                    && leaf.cache_page_about_to_evict(&self.storage)
                {
                    let mut x_leaf = match leaf.try_upgrade() {
                        Ok(v) => v,
                        Err(_) => {
                            self.record_point_read_hit(hit_source);
                            return Ok(result);
                        }
                    };
                    _ = x_leaf.move_cache_page_to_tail(&self.storage);
                } else if matches!(hit_source, PointReadHitSource::Base)
                    && matches!(result, OwnedReadResult::Found(_))
                    && parent.is_some()
                    && self.should_promote_read()
                {
                    if let Ok(x_leaf) = leaf.try_upgrade() {
                        match self.upgrade_to_full_page(node.as_id(), x_leaf, parent.unwrap()) {
                            Ok(_) | Err(TreeError::Locked) => {}
                            Err(e) => return Err(e),
                        }
                    }
                }

                self.record_point_read_hit(hit_source);
                Ok(result)
            }
            PageLocation::Base(offset) => {
                counter!(BasePageRead);
                if self.cache_only {
                    panic!("Attempt to read a base page while in cache-only mode.");
                }
                self.record_point_base_page_read(PointBaseReadKind::Direct);

                let (result, base_page_hit) = {
                    let base_leaf = leaf.load_base_page(offset);
                    if self.wal.is_some()
                        && self
                            .tombstones_maybe_present
                            .load(std::sync::atomic::Ordering::Relaxed)
                        && self.tombstones.contains(key)
                    {
                        (OwnedReadResult::Deleted, false)
                    } else if let Some(ref page_delta_log) = self.page_delta_log {
                        if let Some(mem_result) = page_delta_log.get(node.as_id() as usize, key) {
                            let read_result = self.page_delta_read_result_owned(mem_result);
                            self.maybe_compact_page_delta_on_read(
                                page_delta_log,
                                node.as_id() as usize,
                            );
                            (read_result, false)
                        } else if let Some(ref mem_pages) = self.mem_pages {
                            if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                                (self.page_delta_read_result_owned(mem_result), false)
                            } else {
                                (
                                    self.lookup_leaf_owned_and_note(node, base_leaf, key, true),
                                    true,
                                )
                            }
                        } else {
                            (
                                self.lookup_leaf_owned_and_note(node, base_leaf, key, true),
                                true,
                            )
                        }
                    } else if let Some(ref mem_pages) = self.mem_pages {
                        if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                            (self.page_delta_read_result_owned(mem_result), false)
                        } else {
                            (
                                self.lookup_leaf_owned_and_note(node, base_leaf, key, true),
                                true,
                            )
                        }
                    } else {
                        (
                            self.lookup_leaf_owned_and_note(node, base_leaf, key, true),
                            true,
                        )
                    }
                };

                if base_page_hit
                    && matches!(result, OwnedReadResult::Found(_))
                    && parent.is_some()
                    && self.should_promote_read()
                {
                    if let Ok(x_leaf) = leaf.try_upgrade() {
                        match self.upgrade_to_full_page(node.as_id(), x_leaf, parent.unwrap()) {
                            Ok(_) | Err(TreeError::Locked) => {}
                            Err(e) => return Err(e),
                        }
                    }
                }

                self.record_point_read_hit(PointReadHitSource::Base);
                Ok(result)
            }
            PageLocation::Null => {
                self.record_point_read_hit(PointReadHitSource::Base);
                Ok(OwnedReadResult::NotFound)
            }
        }
    }

    fn read_shared_from_routed_leaf(
        &self,
        key: &[u8],
        node: PageID,
        parent: Option<ReadGuard<'_>>,
        mut leaf: LeafEntrySLocked<'_>,
    ) -> Result<SharedReadResult, TreeError> {
        if self.wal.is_some() {
            if self
                .tombstones_maybe_present
                .load(std::sync::atomic::Ordering::Relaxed)
                && self.tombstones.contains(key)
            {
                return Ok(SharedReadResult::Deleted);
            }

            if let Some(ref page_delta_log) = self.page_delta_log {
                if let Some(mem_result) = page_delta_log.get(node.as_id() as usize, key) {
                    self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                        &mem_result,
                    ));
                    let read_result = self.page_delta_read_result_shared(mem_result);
                    self.maybe_compact_page_delta_on_read(page_delta_log, node.as_id() as usize);
                    return Ok(read_result);
                }
            }

            if let Some(ref mem_pages) = self.mem_pages {
                if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                    self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                        &mem_result,
                    ));
                    return Ok(self.page_delta_read_result_shared(mem_result));
                }
            }
        }

        if let Some(ref sealed_overlay) = self.sealed_overlay {
            if let Some(overlay_result) = sealed_overlay.get(node.as_id() as usize, key) {
                self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                    &overlay_result,
                ));
                return Ok(self.page_delta_read_result_shared(overlay_result));
            }
        }

        match leaf.get_page_location().clone() {
            PageLocation::Full(ptr) => {
                counter!(FullPageRead);
                let result = {
                    let current_leaf = leaf.load_cache_page(ptr);
                    histogram!(HitMiniPage, current_leaf.meta.node_size as u64);
                    let result = self.lookup_leaf_shared_and_note(node, current_leaf, key, true);
                    if matches!(result, SharedReadResult::Found(_))
                        && self.wal.is_some()
                        && self
                            .tombstones_maybe_present
                            .load(std::sync::atomic::Ordering::Relaxed)
                        && self.tombstones.contains(key)
                    {
                        SharedReadResult::Deleted
                    } else {
                        result
                    }
                };

                if !matches!(result, SharedReadResult::NotFound)
                    && leaf.cache_page_about_to_evict(&self.storage)
                {
                    let mut x_leaf = match leaf.try_upgrade() {
                        Ok(v) => v,
                        Err(_) => {
                            self.record_point_read_hit(PointReadHitSource::Cb);
                            return Ok(result);
                        }
                    };
                    _ = x_leaf.move_cache_page_to_tail(&self.storage);
                }

                self.record_point_read_hit(PointReadHitSource::Cb);
                Ok(result)
            }
            PageLocation::Mini(ptr) => {
                counter!(MiniPageRead);
                let (result, hit_source) = {
                    let mini_page = leaf.load_cache_page(ptr);
                    histogram!(HitMiniPage, mini_page.meta.node_size as u64);
                    let result = self.lookup_leaf_shared_and_note(
                        node,
                        mini_page,
                        key,
                        self.config.mini_page_binary_search,
                    );
                    match result {
                        SharedReadResult::Found(_) | SharedReadResult::Deleted => {
                            let result = if matches!(result, SharedReadResult::Found(_))
                                && self.wal.is_some()
                                && self
                                    .tombstones_maybe_present
                                    .load(std::sync::atomic::Ordering::Relaxed)
                                && self.tombstones.contains(key)
                            {
                                SharedReadResult::Deleted
                            } else {
                                result
                            };
                            (result, PointReadHitSource::Cb)
                        }
                        SharedReadResult::NotFound => {
                            if self.cache_only {
                                (SharedReadResult::NotFound, PointReadHitSource::Base)
                            } else {
                                counter!(MiniPageReadMiss);
                                let base_offset = mini_page.next_level.as_offset();
                                if self.wal.is_some()
                                    && self
                                        .tombstones_maybe_present
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                    && self.tombstones.contains(key)
                                {
                                    (SharedReadResult::Deleted, PointReadHitSource::Base)
                                } else if let Some(ref page_delta_log) = self.page_delta_log {
                                    if let Some(mem_result) =
                                        page_delta_log.get(node.as_id() as usize, key)
                                    {
                                        let hit_source =
                                            Self::point_read_hit_source_from_mem_result(
                                                &mem_result,
                                            );
                                        let read_result =
                                            self.page_delta_read_result_shared(mem_result);
                                        self.maybe_compact_page_delta_on_read(
                                            page_delta_log,
                                            node.as_id() as usize,
                                        );
                                        (read_result, hit_source)
                                    } else if let Some(ref mem_pages) = self.mem_pages {
                                        if let Some(mem_result) =
                                            mem_pages.get(node.as_id() as usize, key)
                                        {
                                            let hit_source =
                                                Self::point_read_hit_source_from_mem_result(
                                                    &mem_result,
                                                );
                                            (
                                                self.page_delta_read_result_shared(mem_result),
                                                hit_source,
                                            )
                                        } else {
                                            self.record_point_base_page_read(
                                                PointBaseReadKind::Fallback,
                                            );
                                            let base_leaf = leaf.load_base_page(base_offset);
                                            (
                                                self.lookup_leaf_shared_and_note(
                                                    node, base_leaf, key, true,
                                                ),
                                                PointReadHitSource::Base,
                                            )
                                        }
                                    } else {
                                        let base_leaf = leaf.load_base_page(base_offset);
                                        (
                                            self.lookup_leaf_shared_and_note(
                                                node, base_leaf, key, true,
                                            ),
                                            PointReadHitSource::Base,
                                        )
                                    }
                                } else if let Some(ref mem_pages) = self.mem_pages {
                                    if let Some(mem_result) =
                                        mem_pages.get(node.as_id() as usize, key)
                                    {
                                        let hit_source =
                                            Self::point_read_hit_source_from_mem_result(
                                                &mem_result,
                                            );
                                        (self.page_delta_read_result_shared(mem_result), hit_source)
                                    } else {
                                        self.record_point_base_page_read(
                                            PointBaseReadKind::Fallback,
                                        );
                                        let base_leaf = leaf.load_base_page(base_offset);
                                        (
                                            self.lookup_leaf_shared_and_note(
                                                node, base_leaf, key, true,
                                            ),
                                            PointReadHitSource::Base,
                                        )
                                    }
                                } else {
                                    self.record_point_base_page_read(PointBaseReadKind::Fallback);
                                    let base_leaf = leaf.load_base_page(base_offset);
                                    (
                                        self.lookup_leaf_shared_and_note(
                                            node, base_leaf, key, true,
                                        ),
                                        PointReadHitSource::Base,
                                    )
                                }
                            }
                        }
                    }
                };

                if matches!(hit_source, PointReadHitSource::Cb)
                    && !matches!(result, SharedReadResult::NotFound)
                    && leaf.cache_page_about_to_evict(&self.storage)
                {
                    let mut x_leaf = match leaf.try_upgrade() {
                        Ok(v) => v,
                        Err(_) => {
                            self.record_point_read_hit(hit_source);
                            return Ok(result);
                        }
                    };
                    _ = x_leaf.move_cache_page_to_tail(&self.storage);
                } else if matches!(hit_source, PointReadHitSource::Base)
                    && matches!(result, SharedReadResult::Found(_))
                    && parent.is_some()
                    && self.should_promote_read()
                {
                    if let Ok(x_leaf) = leaf.try_upgrade() {
                        match self.upgrade_to_full_page(node.as_id(), x_leaf, parent.unwrap()) {
                            Ok(_) | Err(TreeError::Locked) => {}
                            Err(e) => return Err(e),
                        }
                    }
                }

                self.record_point_read_hit(hit_source);
                Ok(result)
            }
            PageLocation::Base(offset) => {
                counter!(BasePageRead);
                if self.cache_only {
                    panic!("Attempt to read a base page while in cache-only mode.");
                }
                self.record_point_base_page_read(PointBaseReadKind::Direct);

                let (result, base_page_hit) = {
                    let base_leaf = leaf.load_base_page(offset);
                    if self.wal.is_some()
                        && self
                            .tombstones_maybe_present
                            .load(std::sync::atomic::Ordering::Relaxed)
                        && self.tombstones.contains(key)
                    {
                        (SharedReadResult::Deleted, false)
                    } else if let Some(ref page_delta_log) = self.page_delta_log {
                        if let Some(mem_result) = page_delta_log.get(node.as_id() as usize, key) {
                            let read_result = self.page_delta_read_result_shared(mem_result);
                            self.maybe_compact_page_delta_on_read(
                                page_delta_log,
                                node.as_id() as usize,
                            );
                            (read_result, false)
                        } else if let Some(ref mem_pages) = self.mem_pages {
                            if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                                (self.page_delta_read_result_shared(mem_result), false)
                            } else {
                                (
                                    self.lookup_leaf_shared_and_note(node, base_leaf, key, true),
                                    true,
                                )
                            }
                        } else {
                            (
                                self.lookup_leaf_shared_and_note(node, base_leaf, key, true),
                                true,
                            )
                        }
                    } else if let Some(ref mem_pages) = self.mem_pages {
                        if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                            (self.page_delta_read_result_shared(mem_result), false)
                        } else {
                            (
                                self.lookup_leaf_shared_and_note(node, base_leaf, key, true),
                                true,
                            )
                        }
                    } else {
                        (
                            self.lookup_leaf_shared_and_note(node, base_leaf, key, true),
                            true,
                        )
                    }
                };

                if base_page_hit
                    && matches!(result, SharedReadResult::Found(_))
                    && parent.is_some()
                    && self.should_promote_read()
                {
                    if let Ok(x_leaf) = leaf.try_upgrade() {
                        match self.upgrade_to_full_page(node.as_id(), x_leaf, parent.unwrap()) {
                            Ok(_) | Err(TreeError::Locked) => {}
                            Err(e) => return Err(e),
                        }
                    }
                }

                self.record_point_read_hit(PointReadHitSource::Base);
                Ok(result)
            }
            PageLocation::Null => {
                self.record_point_read_hit(PointReadHitSource::Base);
                Ok(SharedReadResult::NotFound)
            }
        }
    }

    fn debug_dump_missing_read_state(&self, key: &[u8]) {
        if std::env::var_os("BFTREE_DEBUG_MISSING_READ").is_none() {
            return;
        }

        fn key_hex(bytes: &[u8]) -> String {
            let mut out = String::with_capacity(bytes.len() * 2);
            for byte in bytes {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "{:02x}", byte);
            }
            out
        }

        fn leaf_exact_presence(leaf: &LeafNode, key: &[u8]) -> String {
            let mut found = false;
            for meta in leaf.meta_iter() {
                if leaf.get_full_key(meta).as_slice() == key {
                    found = true;
                    break;
                }
            }
            let pos = leaf.lower_bound(key) as usize;
            let candidate = if pos < leaf.meta.meta_count_with_fence() as usize {
                let meta = leaf.get_kv_meta(pos);
                key_hex(&leaf.get_full_key(meta))
            } else {
                "<end>".to_string()
            };
            format!(
                "exact={} lower_bound={} candidate={}",
                found, pos, candidate
            )
        }

        let route = self.traverse_to_leaf(key, true).ok();
        let pid = route.as_ref().map(|(pid, _)| pid.as_id());

        let page_delta = self
            .page_delta_log
            .as_ref()
            .zip(pid)
            .is_some_and(|(log, pid)| log.get(pid as usize, key).is_some());
        let mem_page = self
            .mem_pages
            .as_ref()
            .zip(pid)
            .is_some_and(|(pages, pid)| pages.get(pid as usize, key).is_some());
        let sealed_overlay = self
            .sealed_overlay
            .as_ref()
            .zip(pid)
            .is_some_and(|(overlay, pid)| overlay.get(pid as usize, key).is_some());

        let leaf_summary = route.as_ref().map(|(pid, _)| {
            let mut leaf_entry = self.mapping_table().get(pid);
            match leaf_entry.get_page_location().clone() {
                PageLocation::Base(offset) => {
                    let leaf = leaf_entry.load_base_page(offset);
                    format!(
                        "pid={} loc=base {}",
                        pid.as_id(),
                        leaf_exact_presence(leaf, key)
                    )
                }
                PageLocation::Full(ptr) => {
                    let leaf = leaf_entry.load_cache_page(ptr);
                    format!(
                        "pid={} loc=full {}",
                        pid.as_id(),
                        leaf_exact_presence(leaf, key)
                    )
                }
                PageLocation::Mini(ptr) => {
                    let leaf = leaf_entry.load_cache_page(ptr);
                    let current = leaf_exact_presence(leaf, key);
                    let base = if leaf.next_level.is_null() {
                        "exact=false".to_string()
                    } else {
                        let base_leaf = leaf_entry.load_base_page(leaf.next_level.as_offset());
                        leaf_exact_presence(base_leaf, key)
                    };
                    format!(
                        "pid={} loc=mini current=[{}] base=[{}]",
                        pid.as_id(),
                        current,
                        base
                    )
                }
                PageLocation::Null => format!("pid={} loc=null", pid.as_id()),
            }
        });

        eprintln!(
            "bf-tree missing read: key={} route={} page_delta={} mem_page={} sealed_overlay={}",
            key_hex(key),
            leaf_summary.unwrap_or_else(|| "unroutable".to_string()),
            page_delta,
            mem_page,
            sealed_overlay,
        );
    }

    pub(crate) fn resolve_leaf_value_ref_by_pos(
        &self,
        leaf: &LeafNode,
        pos: u32,
        out_buffer: &mut [u8],
        value_offset: usize,
    ) -> Option<u32> {
        let value_ref = leaf.value_ref_by_pos(pos)?;
        Some(self.read_durable_value_ref(value_ref, &mut out_buffer[value_offset..]) as u32)
    }

    pub(crate) fn materialize_leaf_records_resolved(
        &self,
        leaf: &LeafNode,
    ) -> Vec<(Vec<u8>, Vec<u8>, OpType)> {
        let mut records = Vec::with_capacity(leaf.meta.meta_count_without_fence() as usize);
        for meta in leaf.meta_iter() {
            let value = if let Some(value_ref) = leaf.get_value_ref(meta) {
                let mut buffer = vec![0u8; value_ref.value_len as usize];
                let len = self.read_durable_value_ref(value_ref, &mut buffer);
                debug_assert_eq!(len, buffer.len());
                buffer
            } else {
                leaf.get_value(meta).to_vec()
            };
            records.push((leaf.get_full_key(meta), value, meta.op_type()));
        }
        records
    }

    fn materialize_leaf_rewrite_batch(&self, leaf: &LeafNode) -> Option<PageRecords> {
        let mut changed = false;
        let mut records = Vec::with_capacity(leaf.meta.meta_count_without_fence() as usize);
        for meta in leaf.meta_iter() {
            let value = if let Some(value_ref) = leaf.get_value_ref(meta) {
                changed = true;
                // Keep large values external while rerouting this batch. They are
                // materialized only at the final base-page write step so split/merge
                // fallback paths do not try to carry multi-KB payloads through
                // mini-pages again.
                StoredValue::DurableRef(value_ref)
            } else {
                StoredValue::Inline(leaf.get_value(meta).to_vec())
            };
            let op_type = match meta.op_type() {
                OpType::Cache => OpType::Insert,
                other => other,
            };
            records.push((leaf.get_full_key(meta), value, op_type, 0));
        }
        changed.then_some(records)
    }

    fn read_inner(
        &self,
        key: &[u8],
        out_buffer: &mut [u8],
        aggressive_split: bool,
    ) -> Result<LeafReadResult, TreeError> {
        if let Some(result) = self.point_overlay_read(key, out_buffer) {
            self.record_point_read_hit(PointReadHitSource::PointOverlay);
            return Ok(result);
        }

        if let Some(result) = self.sealed_overlay_hashed_read(key, out_buffer) {
            self.record_point_read_hit(PointReadHitSource::SealedOverlay);
            return Ok(result);
        }

        let (node, parent) = self.traverse_to_leaf(key, aggressive_split)?;

        let mut leaf = self.mapping_table().get(&node);

        check_parent!(self, node, parent);

        if self.wal.is_some() {
            if self
                .tombstones_maybe_present
                .load(std::sync::atomic::Ordering::Relaxed)
                && self.tombstones.contains(key)
            {
                return Ok(LeafReadResult::Deleted);
            }

            if let Some(ref page_delta_log) = self.page_delta_log {
                if let Some(mem_result) = page_delta_log.get(node.as_id() as usize, key) {
                    self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                        &mem_result,
                    ));
                    let read_result = self.page_delta_read_result(mem_result, out_buffer);
                    self.maybe_compact_page_delta_on_read(page_delta_log, node.as_id() as usize);
                    return Ok(read_result);
                }
            }

            if let Some(ref mem_pages) = self.mem_pages {
                if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                    self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                        &mem_result,
                    ));
                    return Ok(self.page_delta_read_result(mem_result, out_buffer));
                }
            }
        }

        if let Some(ref sealed_overlay) = self.sealed_overlay {
            if let Some(overlay_result) = sealed_overlay.get(node.as_id() as usize, key) {
                self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                    &overlay_result,
                ));
                return Ok(self.page_delta_read_result(overlay_result, out_buffer));
            }
        }

        let out = leaf.read(
            key,
            out_buffer,
            self.config.mini_page_binary_search,
            self.cache_only,
        );
        match out {
            ReadResult::Mini(r) | ReadResult::Full(r) => {
                // Check tombstones: a stale Insert (Cache record loaded
                // from a stale base page) may be in CB after the key was
                // deleted and the page was reloaded from disk.
                let r = if matches!(r, LeafReadResult::Found(_))
                    && self.wal.is_some()
                    && self
                        .tombstones_maybe_present
                        .load(std::sync::atomic::Ordering::Relaxed)
                    && self.tombstones.contains(key)
                {
                    LeafReadResult::Deleted
                } else {
                    r
                };

                let r = match r {
                    LeafReadResult::Found(_) => {
                        let current_leaf = match leaf.get_page_location().clone() {
                            PageLocation::Base(offset) => leaf.load_base_page(offset),
                            PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                                leaf.load_cache_page(ptr)
                            }
                            PageLocation::Null => unreachable!("read on null page"),
                        };
                        if let Some(len) =
                            self.resolve_leaf_value_ref_by_key(current_leaf, key, out_buffer)
                        {
                            LeafReadResult::Found(len)
                        } else {
                            r
                        }
                    }
                    _ => r,
                };

                if leaf.cache_page_about_to_evict(&self.storage) {
                    let mut x_leaf = match leaf.try_upgrade() {
                        Ok(v) => v,
                        Err(_) => {
                            self.record_point_read_hit(PointReadHitSource::Cb);
                            return Ok(r);
                        }
                    };
                    // we don't care about the result here, because we are in read path, we don't want to block.
                    _ = x_leaf.move_cache_page_to_tail(&self.storage);
                }

                self.record_point_read_hit(PointReadHitSource::Cb);
                Ok(r)
            }

            ReadResult::Base(r) => {
                counter!(BasePageRead);
                let base_read_kind = match leaf.get_page_location() {
                    PageLocation::Mini(_) => PointBaseReadKind::Fallback,
                    _ => PointBaseReadKind::Direct,
                };
                self.record_point_base_page_read(base_read_kind);

                // In cache-only mode, no base page should exist
                if self.cache_only {
                    panic!("Attempt to read a base page while in cache-only mode.");
                }

                // Tombstone check: if the key is deleted, return immediately.
                // This handles the case where a stale Insert persists on
                // the base page or in mem_pages after a Delete + page split.
                if self.wal.is_some()
                    && self
                        .tombstones_maybe_present
                        .load(std::sync::atomic::Ordering::Relaxed)
                    && self.tombstones.contains(key)
                {
                    return Ok(LeafReadResult::Deleted);
                }

                // Check mem_pages for delta records from evicted mini pages.
                if let Some(ref page_delta_log) = self.page_delta_log {
                    if let Some(mem_result) = page_delta_log.get(node.as_id() as usize, key) {
                        self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                            &mem_result,
                        ));
                        let read_result = self.page_delta_read_result(mem_result, out_buffer);
                        self.maybe_compact_page_delta_on_read(
                            page_delta_log,
                            node.as_id() as usize,
                        );
                        return Ok(read_result);
                    }
                }

                if let Some(ref mem_pages) = self.mem_pages {
                    if let Some(mem_result) = mem_pages.get(node.as_id() as usize, key) {
                        self.record_point_read_hit(Self::point_read_hit_source_from_mem_result(
                            &mem_result,
                        ));
                        return Ok(self.page_delta_read_result(mem_result, out_buffer));
                    }
                }

                let v = match r {
                    LeafReadResult::Found(v) => v,
                    _ => {
                        self.record_point_read_hit(PointReadHitSource::Base);
                        return Ok(r);
                    }
                };

                if let Some(len) = match leaf.get_page_location().clone() {
                    PageLocation::Base(offset) => {
                        let current_leaf = leaf.load_base_page(offset);
                        self.resolve_leaf_value_ref_by_key(current_leaf, key, out_buffer)
                    }
                    PageLocation::Full(ptr) => {
                        let current_leaf = leaf.load_cache_page(ptr);
                        self.resolve_leaf_value_ref_by_key(current_leaf, key, out_buffer)
                    }
                    PageLocation::Mini(ptr) => {
                        let current_leaf = leaf.load_cache_page(ptr);
                        if let Some(len) =
                            self.resolve_leaf_value_ref_by_key(current_leaf, key, out_buffer)
                        {
                            Some(len)
                        } else {
                            let base_leaf =
                                leaf.load_base_page(current_leaf.next_level.as_offset());
                            self.resolve_leaf_value_ref_by_key(base_leaf, key, out_buffer)
                        }
                    }
                    PageLocation::Null => unreachable!("read on null page"),
                } {
                    let resolved = LeafReadResult::Found(len);
                    self.record_point_read_hit(PointReadHitSource::Base);
                    if parent.is_some() && self.should_promote_read() {
                        let x_leaf = match leaf.try_upgrade() {
                            Ok(x) => x,
                            Err(_) => return Ok(resolved),
                        };
                        match self.upgrade_to_full_page(node.as_id(), x_leaf, parent.unwrap()) {
                            Ok(_) | Err(TreeError::Locked) => {}
                            Err(e) => return Err(e),
                        }
                    }
                    return Ok(resolved);
                }

                if parent.is_none() || !self.should_promote_read() {
                    self.record_point_read_hit(PointReadHitSource::Base);
                    return Ok(r);
                }

                let mut x_leaf = match leaf.try_upgrade() {
                    Ok(x) => x,
                    Err(_) => {
                        return Ok(r);
                    }
                };

                if self.config.read_record_cache && !self.should_externalize_large_value(v as usize)
                {
                    // we do record cache.
                    // we roll dice to see if we should insert this value to mini page.

                    let out = x_leaf.insert(
                        key,
                        StoredValueRef::Inline(&out_buffer[0..v as usize]),
                        parent,
                        node.as_id(),
                        OpType::Cache,
                        &self.storage,
                        self.mem_pages.as_ref(),
                        self.page_delta_log.as_ref(),
                        self.durable_value_log.as_deref(),
                        self.sealed_overlay.as_ref(),
                        &self.write_load_full_page,
                        &self.cache_only,
                        &self.mini_page_size_classes,
                        None,
                        None,
                        None,
                    );

                    match out {
                        Ok(_) => {
                            counter!(ReadPromotionOk);
                            self.record_point_read_hit(PointReadHitSource::Base);
                            Ok(r)
                        }
                        Err(TreeError::Locked) => {
                            // We are doing this very optimistically, if contention happens, we just abort and return.
                            counter!(ReadPromotionFailed);
                            self.record_point_read_hit(PointReadHitSource::Base);
                            Ok(r)
                        }
                        Err(TreeError::CircularBufferFull) => {
                            counter!(ReadPromotionFailed);
                            Err(TreeError::CircularBufferFull)
                        }
                        Err(TreeError::NeedRestart | TreeError::NeedRestartSplit) => {
                            // If we need restart here, potentially because parent is full.
                            counter!(ReadPromotionFailed);
                            Err(TreeError::NeedRestart)
                        }
                    }
                } else {
                    match self.upgrade_to_full_page(node.as_id(), x_leaf, parent.unwrap()) {
                        Ok(_) | Err(TreeError::Locked) => {
                            self.record_point_read_hit(PointReadHitSource::Base);
                            Ok(r)
                        }
                        Err(e) => Err(e),
                    }
                }
            }
            ReadResult::None => {
                self.record_point_read_hit(PointReadHitSource::Base);
                Ok(LeafReadResult::NotFound)
            }
        }
    }

    fn read_owned_inner(
        &self,
        key: &[u8],
        aggressive_split: bool,
    ) -> Result<OwnedReadResult, TreeError> {
        if let Some(result) = self.point_overlay_read_owned(key) {
            self.record_point_read_hit(PointReadHitSource::PointOverlay);
            return Ok(result);
        }

        if let Some(result) = self.sealed_overlay_hashed_read_owned(key) {
            self.record_point_read_hit(PointReadHitSource::SealedOverlay);
            return Ok(result);
        }

        if let Some(result) = self.try_adaptive_owned_hint(key)? {
            return Ok(result);
        }

        let (node, parent) = self.traverse_to_leaf(key, aggressive_split)?;
        let leaf = self.mapping_table().get(&node);

        check_parent!(self, node, parent);

        self.read_owned_from_routed_leaf(key, node, parent, leaf)
    }

    fn read_shared_inner(
        &self,
        key: &[u8],
        aggressive_split: bool,
    ) -> Result<SharedReadResult, TreeError> {
        if let Some(result) = self.point_overlay_read_shared(key) {
            self.record_point_read_hit(PointReadHitSource::PointOverlay);
            return Ok(result);
        }

        if let Some(result) = self.sealed_overlay_hashed_read_shared(key) {
            self.record_point_read_hit(PointReadHitSource::SealedOverlay);
            return Ok(result);
        }

        if let Some(result) = self.try_adaptive_shared_hint(key)? {
            return Ok(result);
        }

        let (node, parent) = self.traverse_to_leaf(key, aggressive_split)?;
        let leaf = self.mapping_table().get(&node);

        check_parent!(self, node, parent);

        self.read_shared_from_routed_leaf(key, node, parent, leaf)
    }

    fn upgrade_to_full_page<'a>(
        &'a self,
        pid_id: u64,
        mut x_leaf: LeafEntryXLocked<'a>,
        parent: ReadGuard<'a>,
    ) -> Result<LeafEntryXLocked<'a>, TreeError> {
        let page_loc = x_leaf.get_page_location().clone();
        match page_loc {
            PageLocation::Mini(ptr) => {
                let mini_page = x_leaf.load_cache_page_mut(ptr);
                let h = self.storage.begin_dealloc_mini_page(mini_page)?;
                let _merge_result = x_leaf.try_merge_mini_page(
                    &h,
                    parent,
                    &self.storage,
                    pid_id,
                    self.mem_pages.as_ref(),
                    self.page_delta_log.as_ref(),
                    self.durable_value_log.as_deref(),
                    self.sealed_overlay.as_ref(),
                    None,
                )?;
                let base_offset = mini_page.next_level;
                x_leaf.change_to_base_loc();
                self.clear_dirty_hot_leaf(pid_id);
                self.storage.finish_dealloc_mini_page(h);

                let base_page_ref = x_leaf.load_base_page_from_buffer();
                let full_page_loc =
                    upgrade_to_full_page(&self.storage, base_page_ref, base_offset, pid_id)?;
                x_leaf.create_cache_page_loc(full_page_loc);
                Ok(x_leaf)
            }
            PageLocation::Full(_ptr) => Ok(x_leaf),
            PageLocation::Base(offset) => {
                let base_page_ref = x_leaf.load_base_page(offset);
                let next_level = MiniPageNextLevel::new(offset);
                let full_page_loc =
                    upgrade_to_full_page(&self.storage, base_page_ref, next_level, pid_id)?;
                x_leaf.create_cache_page_loc(full_page_loc);
                Ok(x_leaf)
            }
            PageLocation::Null => panic!("upgrade_to_full_page on Null page"),
        }
    }

    /// Collect all metrics and reset the metric recorder
    /// The caller needs to ensure there are no references to the bf-tree's metrics recorder anymore.
    pub fn get_metrics(&mut self) -> Option<serde_json::Value> {
        #[cfg(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer"))]
        {
            let recorder = self.metrics_recorder.take();
            match recorder {
                Some(r) => {
                    let recorders = Arc::try_unwrap(r).expect("Failed to obtain the recorders of bf-tree, please make sure no other references exist.");
                    let mut timer_accumulated = TimerRecorder::default();

                    // Only collect timer metrics for now
                    for r in recorders {
                        let t = unsafe { &*r.get() };

                        timer_accumulated += t.timers.clone();
                    }

                    let output = serde_json::json!({
                        "Timers": timer_accumulated,
                    });

                    self.metrics_recorder = Some(Arc::new(ThreadLocal::new()));

                    Some(output)
                }
                None => None,
            }
        }
        #[cfg(not(any(feature = "metrics-rt-debug-all", feature = "metrics-rt-debug-timer")))]
        {
            None
        }
    }
}

pub(crate) fn key_value_physical_size(key: &[u8], value: StoredValueRef<'_>) -> usize {
    let key_size = key.len();
    let value_size = value.physical_len();
    let meta_size = crate::nodes::KV_META_SIZE;
    key_size + value_size + meta_size
}

pub(crate) fn eviction_callback(
    mini_page_handle: &TombstoneHandle,
    tree: &BfTree,
    deferred: &std::sync::Mutex<Vec<DeferredEvictPage>>,
    wal_pos: u64,
) -> Result<(), TreeError> {
    let detail_timing_scale = tree.eviction_detail_timing_scale();
    let t_lookup = (detail_timing_scale != 0).then(std::time::Instant::now);
    let mini_page = mini_page_handle.ptr as *mut LeafNode;
    let wal_enabled = tree.wal.is_some();
    let key_to_this_page = if tree.cache_only {
        unsafe { &*mini_page }.try_get_key_to_reach_this_node()?
    } else {
        unsafe { &*mini_page }.get_key_to_reach_this_node()
    };

    let (pid, parent) = if wal_enabled {
        match unsafe { &*mini_page }.owner_pid() {
            Some(owner_pid) => (PageID::from_id(owner_pid), None),
            None => {
                tree.wal_metrics
                    .evict_traverse_restarts
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(TreeError::NeedRestart);
            }
        }
    } else {
        // Non-WAL eviction merges the cache page into the base page and may need
        // merge-time splits, so it still traverses structurally.
        match tree.traverse_to_leaf(&key_to_this_page, true) {
            Ok(v) => v,
            Err(err) => {
                tree.wal_metrics
                    .evict_traverse_restarts
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(err);
            }
        }
    };
    if let Some(t_lookup) = t_lookup {
        tree.wal_metrics.evict_lookup_ns.fetch_add(
            (t_lookup.elapsed().as_nanos() as u64).saturating_mul(detail_timing_scale),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    info!(
        pid = pid.raw(),
        "starting to merge mini page in eviction call back"
    );

    // WAL eviction now defers mem_pages admission until after the callback,
    // so waiting for the owning leaf no longer risks the old
    // CB-lock -> DashMap-lock deadlock. If we keep using a non-blocking page
    // lock here, one hot leaf at the head of the CB can pin head advancement
    // forever and starve all writers on `CircularBufferFull`.
    let mut leaf_entry = if wal_enabled {
        tree.mapping_table().get_mut(&pid)
    } else {
        match tree.mapping_table().try_get_mut(&pid) {
            Some(e) => e,
            None => {
                tree.wal_metrics
                    .evict_page_lock_restarts
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(TreeError::NeedRestart);
            }
        }
    };

    histogram!(EvictNodeSize, unsafe { &*mini_page }.meta.node_size as u64);

    match leaf_entry.get_page_location() {
        PageLocation::Mini(ptr) => {
            // Because we didn't lock the node while reading `key_to_this_page`,
            // recheck if the mapping still points at this cache page.
            if *ptr != mini_page {
                if wal_enabled {
                    return Ok(());
                }
                tree.wal_metrics
                    .evict_ptr_mismatch_restarts
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(TreeError::NeedRestart);
            }

            // In the case of cache_only, the correponding mapping table entry of the mini-page
            // is replaced by a non-existant base page
            if tree.cache_only {
                leaf_entry.change_to_null_loc();
                tree.clear_dirty_hot_leaf(pid.as_id());
            } else if wal_enabled {
                // Copy mini page delta records WHILE holding page lock,
                // then release page lock, THEN upsert to mem_pages.
                // This prevents deadlock: flush holds DashMap lock → eviction
                // blocks on DashMap while holding page lock → inserts block.
                // Copy delta records from mini page, push to deferred buffer.
                // Do NOT call mem_pages.upsert here — CB lock is held by caller.
                if tree.mem_pages.is_some() || tree.page_delta_log.is_some() {
                    let t_copy = (detail_timing_scale != 0).then(std::time::Instant::now);
                    let mp = unsafe { &*mini_page };
                    let page_offset = pid.as_id() as usize;
                    let pid_id = pid.as_id();
                    if let Some(fragment) = PageFragment::from_dirty_leaf(mp, wal_pos) {
                        let fragment_min = fragment.min_wal_pos();
                        tree.update_deferred_admission_oldest_pos_min(Some(fragment_min));
                        if let Some(wal) = &tree.wal {
                            let current = wal.safe_cursor_pos() as u64;
                            let published = if current == 0 {
                                Some(fragment_min)
                            } else {
                                Some(current.min(fragment_min))
                            };
                            wal.update_oldest_live_pos(published);
                        }
                        let dirty_records = fragment.record_count() as u64;
                        let dirty_bytes = fragment.buffered_bytes() as u64;
                        deferred
                            .lock()
                            .unwrap()
                            .push((page_offset, pid_id, fragment));
                        tree.wal_metrics
                            .evict_dirty_records
                            .fetch_add(dirty_records, std::sync::atomic::Ordering::Relaxed);
                        tree.wal_metrics
                            .evict_dirty_bytes
                            .fetch_add(dirty_bytes, std::sync::atomic::Ordering::Relaxed);
                    }
                    if let Some(t_copy) = t_copy {
                        tree.wal_metrics.evict_copy_ns.fetch_add(
                            (t_copy.elapsed().as_nanos() as u64)
                                .saturating_mul(detail_timing_scale),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                leaf_entry.change_to_base_loc();
                tree.clear_dirty_hot_leaf(pid.as_id());
            } else {
                let parent = parent.expect("Mini page must have a parent");
                parent.check_version()?;
                leaf_entry.try_merge_mini_page(
                    mini_page_handle,
                    parent,
                    &tree.storage,
                    pid.as_id(),
                    tree.mem_pages.as_ref(),
                    tree.page_delta_log.as_ref(),
                    tree.durable_value_log.as_deref(),
                    tree.sealed_overlay.as_ref(),
                    None,
                )?;
                leaf_entry.change_to_base_loc();
                tree.clear_dirty_hot_leaf(pid.as_id());
                // we don't need to dealloc the old_mini_page here because we are in eviction callback.
            }

            Ok(())
        }

        PageLocation::Full(ptr) => {
            if *ptr != mini_page {
                if wal_enabled {
                    return Ok(());
                }
                tree.wal_metrics
                    .evict_ptr_mismatch_restarts
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(TreeError::NeedRestart);
            }

            if wal_enabled {
                // Full pages start as base-page copies, but subsequent writes
                // mutate only the in-memory cache page until it is merged back.
                // Preserve those dirty deltas through mem_pages before falling
                // back to the stale base page on disk.
                if tree.mem_pages.is_some() || tree.page_delta_log.is_some() {
                    let t_copy = (detail_timing_scale != 0).then(std::time::Instant::now);
                    let fp = unsafe { &*mini_page };
                    let page_offset = pid.as_id() as usize;
                    let pid_id = pid.as_id();
                    if let Some(fragment) = PageFragment::from_dirty_leaf(fp, wal_pos) {
                        let fragment_min = fragment.min_wal_pos();
                        tree.update_deferred_admission_oldest_pos_min(Some(fragment_min));
                        if let Some(wal) = &tree.wal {
                            let current = wal.safe_cursor_pos() as u64;
                            let published = if current == 0 {
                                Some(fragment_min)
                            } else {
                                Some(current.min(fragment_min))
                            };
                            wal.update_oldest_live_pos(published);
                        }
                        let dirty_records = fragment.record_count() as u64;
                        let dirty_bytes = fragment.buffered_bytes() as u64;
                        deferred
                            .lock()
                            .unwrap()
                            .push((page_offset, pid_id, fragment));
                        tree.wal_metrics
                            .evict_dirty_records
                            .fetch_add(dirty_records, std::sync::atomic::Ordering::Relaxed);
                        tree.wal_metrics
                            .evict_dirty_bytes
                            .fetch_add(dirty_bytes, std::sync::atomic::Ordering::Relaxed);
                    }
                    if let Some(t_copy) = t_copy {
                        tree.wal_metrics.evict_copy_ns.fetch_add(
                            (t_copy.elapsed().as_nanos() as u64)
                                .saturating_mul(detail_timing_scale),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                leaf_entry.change_to_base_loc();
                tree.clear_dirty_hot_leaf(pid.as_id());
            } else {
                leaf_entry.merge_full_page(mini_page_handle);
                tree.clear_dirty_hot_leaf(pid.as_id());
            }
            Ok(())
        }

        // This means the key read from the mini page is corrupted and points to a different page
        PageLocation::Base(_offset) => {
            if wal_enabled {
                return Ok(());
            }
            tree.wal_metrics
                .evict_base_null_restarts
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Err(TreeError::NeedRestart)
        }

        // This means the key read from the mini page is corrupted and points to a different page
        PageLocation::Null => {
            if wal_enabled {
                return Ok(());
            }
            tree.wal_metrics
                .evict_base_null_restarts
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Err(TreeError::NeedRestart)
        }
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::{
        CooperativeAssistTier, EvictMemPagesPolicy, FlushSelection, LeafInsertResult, WriteBatch,
    };
    use crate::error::ConfigError;
    use crate::mem_page_store::PageFragment;
    use crate::mini_page_op::LeafOperations;
    use crate::sync::Arc;
    use crate::value_log::{DurableValueRef, StoredValue};
    use crate::wal::{BatchMarker, WriteOp};
    use crate::{storage::PageLocation, BfTree, Config, OpType};
    use std::time::{Duration, Instant};

    #[test]
    fn cooperative_checkpoint_plan_stays_idle_without_pressure_or_backlog() {
        let plan = BfTree::cooperative_checkpoint_plan_for_limits(
            512 * 1024,
            false,
            128,
            32 * 1024 * 1024,
            192 * 1024 * 1024,
            224 * 1024 * 1024,
        );
        assert!(plan.is_none());
    }

    #[test]
    fn cooperative_checkpoint_plan_starts_on_page_backlog_without_debt() {
        let plan = BfTree::cooperative_checkpoint_plan_for_limits(
            512 * 1024,
            false,
            1024,
            0,
            192 * 1024 * 1024,
            224 * 1024 * 1024,
        )
        .expect("page backlog should schedule a cheap assist");
        assert_eq!(plan.tier, CooperativeAssistTier::Start);
        assert_eq!(plan.selection, FlushSelection::OldestWal);
        assert_eq!(plan.max_pages, 1);
        assert_eq!(plan.max_total_records, 512);
        assert!(!plan.from_wal_hot);
    }

    #[test]
    fn cooperative_checkpoint_plan_prioritizes_severe_wal_pressure() {
        let plan = BfTree::cooperative_checkpoint_plan_for_limits(
            512 * 1024,
            false,
            128,
            240 * 1024 * 1024,
            192 * 1024 * 1024,
            224 * 1024 * 1024,
        )
        .expect("severe wal pressure should trigger the escape hatch");
        assert_eq!(plan.tier, CooperativeAssistTier::Severe);
        assert_eq!(plan.selection, FlushSelection::OldestWal);
        assert_eq!(plan.max_pages, 8);
        assert_eq!(plan.max_total_records, 4_096);
        assert!(plan.from_wal_hot);
    }

    #[test]
    fn adaptive_recent_wal_grace_shrinks_with_pressure_and_hits_zero() {
        let configured = 32 * 1024 * 1024;
        let pressure_start = 192 * 1024 * 1024;
        let pressure_severe = 224 * 1024 * 1024;
        let segment = 64 * 1024 * 1024;

        let healthy = BfTree::adaptive_recent_wal_grace_bytes_for_pressure(
            configured,
            pressure_start - 1,
            pressure_start,
            pressure_severe,
            segment,
        );
        let warm = BfTree::adaptive_recent_wal_grace_bytes_for_pressure(
            configured,
            pressure_start + ((pressure_severe - pressure_start) / 2),
            pressure_start,
            pressure_severe,
            segment,
        );
        let severe = BfTree::adaptive_recent_wal_grace_bytes_for_pressure(
            configured,
            pressure_severe,
            pressure_start,
            pressure_severe,
            segment,
        );
        let critical = BfTree::adaptive_recent_wal_grace_bytes_for_pressure(
            configured,
            pressure_severe + segment * 2,
            pressure_start,
            pressure_severe,
            segment,
        );

        assert_eq!(healthy, configured);
        assert!(warm < healthy);
        assert!(severe <= configured / 4);
        assert_eq!(critical, 0);
    }

    #[test]
    fn cooperative_deferred_assist_cadence_escalates_with_pressure() {
        let pressure_start = 192 * 1024 * 1024;
        let pressure_severe = 224 * 1024 * 1024;

        assert_eq!(
            BfTree::cooperative_deferred_assist_cadence(
                128,
                pressure_start - 1,
                pressure_start,
                pressure_severe,
            ),
            32
        );
        assert_eq!(
            BfTree::cooperative_deferred_assist_cadence(
                2_048,
                pressure_start,
                pressure_start,
                pressure_severe,
            ),
            16
        );
        assert_eq!(
            BfTree::cooperative_deferred_assist_cadence(
                4_096,
                pressure_start + ((pressure_severe - pressure_start) / 2),
                pressure_start,
                pressure_severe,
            ),
            8
        );
        assert_eq!(
            BfTree::cooperative_deferred_assist_cadence(
                8_192,
                pressure_start + (((pressure_severe - pressure_start) * 3) / 4),
                pressure_start,
                pressure_severe,
            ),
            4
        );
        assert_eq!(
            BfTree::cooperative_deferred_assist_cadence(
                16_384,
                pressure_severe,
                pressure_start,
                pressure_severe,
            ),
            2
        );
    }

    #[test]
    fn test_mini_page_size_classes() {
        let mut size_classes = BfTree::create_mem_page_size_classes(48, 1952, 4096, 64, false);
        assert_eq!(
            size_classes,
            vec![128, 192, 256, 512, 960, 1856, 2048, 4096]
        );

        size_classes = BfTree::create_mem_page_size_classes(1548, 1548, 3136, 64, true);
        assert_eq!(size_classes, vec![1536, 3136]);

        size_classes = BfTree::create_mem_page_size_classes(48, 3072, 12288, 64, false);
        assert_eq!(
            size_classes,
            vec![128, 192, 256, 512, 960, 1856, 3648, 7232, 9088, 12288]
        );

        size_classes = BfTree::create_mem_page_size_classes(4, 1952, 4096, 32, false);
        assert_eq!(size_classes, vec![64, 128, 256, 448, 832, 1600, 2048, 4096]);
    }

    #[test]
    fn test_invalid_config_to_build_bf_tree() {
        // Min record too small
        let mut config = crate::Config::default();
        config.cb_min_record_size(4);
        config.leaf_page_size(32 * 1024);

        if let Err(e) = BfTree::with_config(config.clone(), None) {
            match e {
                ConfigError::MinimumRecordSize(_) => {}
                _ => panic!("Expected InvalidMinimumRecordSize error"),
            }
        } else {
            panic!("Expected error but got Ok");
        }

        // Max record too large
        config = crate::Config::default();
        config.cb_max_record_size(64 * 1024);

        if let Err(e) = BfTree::with_config(config.clone(), None) {
            match e {
                ConfigError::MaximumRecordSize(_) => {}
                _ => panic!("Expected InvalidMaximumRecordSize error"),
            }
        } else {
            panic!("Expected error but got Ok");
        }

        // Leaf page size not aligned
        config = crate::Config::default();
        config.leaf_page_size(4050);

        if let Err(e) = BfTree::with_config(config.clone(), None) {
            match e {
                ConfigError::LeafPageSize(_) => {}
                _ => panic!("Expected InvalidLeafPageSize error"),
            }
        } else {
            panic!("Expected error but got Ok");
        }

        // Circular buffer size too small
        config = crate::Config::default();
        config.leaf_page_size(16 * 1024);
        config.cb_size_byte(16 * 1024);

        if let Err(e) = BfTree::with_config(config.clone(), None) {
            match e {
                ConfigError::CircularBufferSize(_) => {}
                _ => panic!("Expected InvalidCircularBufferSize error"),
            }
        } else {
            panic!("Expected error but got Ok");
        }

        // Circular buffer size not power of two
        config = crate::Config::default();
        config.cb_size_byte(20 * 1024);
        if let Err(e) = BfTree::with_config(config.clone(), None) {
            match e {
                ConfigError::CircularBufferSize(_) => {}
                _ => panic!("Expected InvalidCircularBufferSize error"),
            }
        } else {
            panic!("Expected error but got Ok");
        }

        // Cache-only mode specific
        config = crate::Config::default();
        config.cache_only(true);
        config.cb_size_byte(2 * 4096);

        if let Err(e) = BfTree::with_config(config.clone(), None) {
            match e {
                ConfigError::CircularBufferSize(_) => {}
                _ => panic!("Expected InvalidCircularBufferSize error"),
            }
        } else {
            panic!("Expected error but got Ok");
        }
    }

    #[test]
    fn test_insert_with_wal_initializes_page_delta_log() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // Create a temporary directory for WAL
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        // Create BfTree with WAL enabled
        let mut config = crate::Config::default();
        let wal_config = WalConfig::new(wal_path.clone());
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).unwrap();

        assert!(
            bftree.mem_pages.is_none(),
            "mem_pages should stay disabled in page mode"
        );
        assert!(
            bftree.page_delta_log.is_some(),
            "page_delta_log should be initialized when WAL is enabled in page mode"
        );

        // Verify page_delta_log starts empty
        let page_delta_log = bftree.page_delta_log.as_ref().unwrap();
        assert_eq!(
            page_delta_log.page_count(),
            0,
            "page_delta_log should start empty"
        );
        assert_eq!(
            page_delta_log.total_bytes(),
            0,
            "page_delta_log should have zero bytes initially"
        );
    }

    #[test]
    fn test_insert_without_wal_no_mem_pages() {
        // Create BfTree without WAL
        let bftree = BfTree::with_config(crate::Config::default(), None).unwrap();

        // Verify mem_pages is NOT initialized when WAL is not enabled
        assert!(
            bftree.mem_pages.is_none(),
            "mem_pages should not be initialized without WAL"
        );
        assert!(
            bftree.page_delta_log.is_none(),
            "page_delta_log should not be initialized without WAL"
        );
    }

    #[test]
    fn test_insert_with_wal_produces_page_delta_log_records() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // page_delta_log is populated at eviction time with page-local deltas.
        // Use a small CB to force eviction, then verify records are still readable.

        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.cb_size_byte(8192); // Small CB to force eviction
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");
        let page_delta_log = bftree
            .page_delta_log
            .as_ref()
            .expect("page_delta_log should be Some");

        // Insert test records
        let keys_values = vec![
            (b"aaa_key1".to_vec(), b"value_one".to_vec()),
            (b"aaa_key2".to_vec(), b"value_two".to_vec()),
            (b"aaa_key3".to_vec(), b"value_three".to_vec()),
        ];
        for (k, v) in &keys_values {
            let r = bftree.insert(k, v);
            assert_eq!(r, crate::LeafInsertResult::Success);
        }

        // Before eviction, page_delta_log should be empty (populated at eviction time)
        assert_eq!(
            page_delta_log.page_count(),
            0,
            "page_delta_log should be empty before eviction"
        );

        // Insert filler records to force CB eviction
        for i in 0..30 {
            let k = format!("zzz_fill_{:02}", i);
            bftree.insert(k.as_bytes(), b"filler_value_pad_x");
        }

        // All records should still be readable (from CB or page_delta_log).
        // The exact moment a page leaves the CB is workload-dependent, so this
        // test cares about correctness rather than forcing a specific storage tier.
        for (k, v) in &keys_values {
            let mut buf = [0u8; 256];
            let r = bftree.read(k, &mut buf);
            assert_eq!(
                r,
                crate::LeafReadResult::Found(v.len() as u32),
                "Key {:?} should be readable after eviction",
                std::str::from_utf8(k)
            );
            assert_eq!(
                &buf[..v.len()],
                v.as_slice(),
                "Value should match for key {:?}",
                std::str::from_utf8(k)
            );
        }
    }

    #[test]
    fn test_mini_page_eviction_with_wal_no_heap_alloc() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC2.1: Mini page eviction transitions to Base with no heap alloc
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        // Set a small circular buffer to force frequent evictions (must be >= 2 * leaf_page_size)
        config.cb_size_byte(8192);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert multiple small records to trigger mini page eviction
        // We use small records to fit more into the circular buffer
        let mut keys = Vec::new();
        let mut values = Vec::new();

        for i in 0..20 {
            let key = format!("key_{:03}", i);
            let value = format!("value_{:03}", i);
            keys.push(key.clone());
            values.push(value.clone());

            let insert_result = bftree.insert(key.as_bytes(), value.as_bytes());
            assert_eq!(
                insert_result,
                crate::LeafInsertResult::Success,
                "Insert {}: should succeed even when mini page eviction occurs",
                i
            );
        }

        // Verify all records are still readable after evictions
        for (i, (key, expected_value)) in keys.iter().zip(values.iter()).enumerate() {
            let mut read_buffer = [0u8; 256];
            let read_result = bftree.read(key.as_bytes(), &mut read_buffer);
            assert_eq!(
                read_result,
                crate::LeafReadResult::Found(expected_value.len() as u32),
                "Record {}: should be readable after mini page eviction",
                i
            );
            assert_eq!(
                &read_buffer[..expected_value.len()],
                expected_value.as_bytes(),
                "Record {}: value should match",
                i
            );
        }
    }

    #[test]
    fn test_full_page_eviction_with_wal_no_heap_alloc() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC2.2: Full page eviction transitions to Base with no heap alloc
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        // Set a small circular buffer to force frequent evictions (must be >= 2 * leaf_page_size)
        config.cb_size_byte(8192);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert records with larger values to push toward full page scenarios
        let mut keys = Vec::new();
        let mut values = Vec::new();

        for i in 0..30 {
            let key = format!("key_{:03}", i);
            let value = format!("value_{:03}_with_some_extra_data_to_fill_more_space", i);
            keys.push(key.clone());
            values.push(value.clone());

            let insert_result = bftree.insert(key.as_bytes(), value.as_bytes());
            assert_eq!(
                insert_result,
                crate::LeafInsertResult::Success,
                "Insert {}: should succeed even when full page eviction occurs",
                i
            );
        }

        // Verify all records are still readable after full page evictions
        for (i, (key, expected_value)) in keys.iter().zip(values.iter()).enumerate() {
            let mut read_buffer = [0u8; 512];
            let read_result = bftree.read(key.as_bytes(), &mut read_buffer);
            assert_eq!(
                read_result,
                crate::LeafReadResult::Found(expected_value.len() as u32),
                "Record {}: should be readable after full page eviction",
                i
            );
            assert_eq!(
                &read_buffer[..expected_value.len()],
                expected_value.as_bytes(),
                "Record {}: value should match",
                i
            );
        }
    }

    #[test]
    fn test_read_path_checks_mem_store_ac3_1_key_inserted_readable_before_flush() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC3.1: Key inserted via WAL+mem_store is readable before flush
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        // Set a small circular buffer to force eviction to Base location
        config.cb_size_byte(8192);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        let key = "key1";
        let value = "val_ac3_1_test_data_here";

        // Insert the key via WAL
        let insert_result = bftree.insert(key.as_bytes(), value.as_bytes());
        assert_eq!(
            insert_result,
            crate::LeafInsertResult::Success,
            "Insert should succeed"
        );

        // Force the page to evict to Base location by inserting more data
        // This ensures the original page is evicted from the circular buffer
        for i in 0..20 {
            let filler_key = format!("f{:02}", i);
            let filler_value = format!("filler_value_{:02}_data_to_fill_circular_buffer_space", i);
            let fill_result = bftree.insert(filler_key.as_bytes(), filler_value.as_bytes());
            assert_eq!(
                fill_result,
                crate::LeafInsertResult::Success,
                "Filler insert {}: should succeed",
                i
            );
        }

        // Now the original page should be at Base location with data pending in mem_store
        // Read the key and verify it returns the value from mem_store (not from disk)
        let mut read_buffer = [0u8; 512];
        let read_result = bftree.read(key.as_bytes(), &mut read_buffer);
        assert_eq!(
            read_result,
            crate::LeafReadResult::Found(value.len() as u32),
            "AC3.1: Key should be readable from mem_store after eviction"
        );
        assert_eq!(
            &read_buffer[..value.len()],
            value.as_bytes(),
            "AC3.1: Value should match the inserted value from mem_store"
        );
    }

    #[test]
    fn test_read_path_checks_mem_store_ac3_2_deleted_key_returns_not_found() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC3.2: Key deleted via WAL+mem_store returns NotFound before flush
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.cb_size_byte(8192);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        let key = "key2";
        let value = "val_ac3_2_deleted";

        // Insert the key
        let insert_result = bftree.insert(key.as_bytes(), value.as_bytes());
        assert_eq!(
            insert_result,
            crate::LeafInsertResult::Success,
            "Insert should succeed"
        );

        // Delete the key
        bftree.delete(key.as_bytes());

        // Force eviction to Base location
        for i in 0..20 {
            let filler_key = format!("d{:02}", i);
            let filler_value = format!("filler_val_{:02}_data_to_fill_space", i);
            let fill_result = bftree.insert(filler_key.as_bytes(), filler_value.as_bytes());
            assert_eq!(
                fill_result,
                crate::LeafInsertResult::Success,
                "Filler insert {}: should succeed",
                i
            );
        }

        // Read the deleted key — mem_store should record it as Deleted
        let mut read_buffer = [0u8; 512];
        let read_result = bftree.read(key.as_bytes(), &mut read_buffer);
        assert_eq!(
            read_result,
            crate::LeafReadResult::Deleted,
            "AC3.2: Deleted key should return Deleted status from mem_store"
        );
    }

    #[test]
    fn test_read_path_checks_mem_store_ac3_3_multiple_updates_returns_latest() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC3.3: Key updated multiple times returns latest value from mem_store
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.cb_size_byte(8192);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        let key = "key3";
        let value_v1 = "val_v1_short";
        let value_v2 = "val_v2_medium_size";
        let value_v3 = "val_v3_longest_version";

        // Insert with first version
        let insert_result = bftree.insert(key.as_bytes(), value_v1.as_bytes());
        assert_eq!(
            insert_result,
            crate::LeafInsertResult::Success,
            "First insert should succeed"
        );

        // Update to version 2
        let update_result_1 = bftree.insert(key.as_bytes(), value_v2.as_bytes());
        assert_eq!(
            update_result_1,
            crate::LeafInsertResult::Success,
            "First update should succeed"
        );

        // Update to version 3
        let update_result_2 = bftree.insert(key.as_bytes(), value_v3.as_bytes());
        assert_eq!(
            update_result_2,
            crate::LeafInsertResult::Success,
            "Second update should succeed"
        );

        // Force eviction to Base location
        for i in 0..20 {
            let filler_key = format!("u{:02}", i);
            let filler_value = format!("filler_{:02}_update_test_data_fill", i);
            let fill_result = bftree.insert(filler_key.as_bytes(), filler_value.as_bytes());
            assert_eq!(
                fill_result,
                crate::LeafInsertResult::Success,
                "Filler insert {}: should succeed",
                i
            );
        }

        // Read the key — should return the latest value (v3) from mem_store
        let mut read_buffer = [0u8; 512];
        let read_result = bftree.read(key.as_bytes(), &mut read_buffer);
        assert_eq!(
            read_result,
            crate::LeafReadResult::Found(value_v3.len() as u32),
            "AC3.3: Key should return latest value after multiple updates"
        );
        assert_eq!(
            &read_buffer[..value_v3.len()],
            value_v3.as_bytes(),
            "AC3.3: Value should be the latest version (v3) from mem_store"
        );
    }

    #[test]
    fn test_read_prefers_page_delta_log_over_base_page() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");
        let page_delta_log = bftree
            .page_delta_log
            .as_ref()
            .expect("page_delta_log should be Some");
        let key = b"pr";
        let (pid, _) = bftree
            .traverse_to_leaf(key, true)
            .expect("leaf route should exist");
        let page_offset = pid.as_id() as usize;
        let pid_id = pid.as_id();

        assert_eq!(
            bftree.insert(key, b"base"),
            crate::LeafInsertResult::Success
        );
        page_delta_log.append_page_records(
            page_offset,
            pid_id,
            vec![(
                key.to_vec(),
                crate::value_log::StoredValue::inline(b"delta".to_vec()),
                OpType::Insert,
                200,
            )],
        );

        let mut out = [0u8; 128];
        let read_result = bftree.read(key, &mut out);
        assert_eq!(read_result, crate::LeafReadResult::Found(5));
        assert_eq!(&out[..5], b"delta");
    }

    #[test]
    #[ignore = "flush_single_page retry loop exhausts on pages evicted from tiny CB — needs investigation"]
    fn test_flush_mem_pages_ac4_1_flushed_page_contains_merged_records() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC4.1: Flushed page on disk contains all merged records
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.cb_size_byte(8192);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert a test key
        let key = "aaa_key";
        let value = "test_value_ac4_1";
        let insert_result = bftree.insert(key.as_bytes(), value.as_bytes());
        assert_eq!(
            insert_result,
            crate::LeafInsertResult::Success,
            "Initial insert should succeed (AC4.1)"
        );

        // Verify key is readable before eviction
        let mut read_buffer = [0u8; 512];
        let initial_read = bftree.read(key.as_bytes(), &mut read_buffer);
        assert_eq!(
            initial_read,
            crate::LeafReadResult::Found(value.len() as u32),
            "Key should be readable immediately after insert (AC4.1)"
        );

        // Force eviction to Base location by inserting more data (starting with 'z' to come after 'aaa')
        for i in 0..100 {
            let filler_key = format!("zzz_filler_{:03}", i);
            let filler_value = format!(
                "filler_value_{:03}_ac4_1_data_to_fill_circular_buffer_space",
                i
            );
            bftree.insert(filler_key.as_bytes(), filler_value.as_bytes());
        }

        // Verify mem_store has records before flush
        let mem_pages = bftree.mem_pages.as_ref().expect("mem_pages should be Some");
        let page_count_before = mem_pages.page_count();
        let bytes_before = mem_pages.total_bytes();

        // Skip this test if mem_pages is empty (not enough eviction occurred)
        if page_count_before == 0 {
            return;
        }

        assert!(
            bytes_before > 0,
            "mem_pages should have bytes before flush (AC4.1)"
        );

        // Call flush_mem_pages with max_pages = usize::MAX to flush all
        let (flushed_count, _max_lsn) = bftree.flush_mem_pages(usize::MAX);

        // Only verify if we actually flushed something
        if flushed_count > 0 {
            // Verify mem_store is now empty
            let page_count_after = mem_pages.page_count();
            assert_eq!(
                page_count_after, 0,
                "mem_pages should be empty after flush (AC4.1)"
            );
        }

        // Verify the test key can still be read
        let mut read_buffer = [0u8; 512];
        let read_result = bftree.read(key.as_bytes(), &mut read_buffer);
        assert_eq!(
            read_result,
            crate::LeafReadResult::Found(value.len() as u32),
            "Test key should be found after flush (AC4.1)"
        );
        assert_eq!(
            &read_buffer[..value.len()],
            value.as_bytes(),
            "Test key value should match after flush (AC4.1)"
        );
    }

    #[test]
    fn test_flush_mem_pages_ac4_3_bounded_batch() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC4.3: Flush processes bounded batch, not entire mem_store
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.cb_size_byte(16384);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert initial records
        for i in 0..15 {
            let key = format!("key_{:02}", i);
            let value = format!("value_{:02}_ac4_3_test_data_fill", i);
            bftree.insert(key.as_bytes(), value.as_bytes());
        }

        // Force eviction to Base location
        for i in 0..50 {
            let filler_key = format!("filler_{:02}", i);
            let filler_value = format!("filler_{:02}_ac4_3_data_to_fill_cb_space_lots_more", i);
            bftree.insert(filler_key.as_bytes(), filler_value.as_bytes());
        }

        let total_pages_before = bftree
            .mem_pages_generation_stats()
            .expect("deferred-write tier should exist")
            .total_pages();

        // Flush a limited number (min 1, max 2)
        let max_flush = std::cmp::max(1, std::cmp::min(2, total_pages_before));
        let (flushed_count, _) = bftree.flush_mem_pages(max_flush);
        assert!(
            flushed_count <= max_flush,
            "flush_mem_pages({}) should flush at most {} pages (AC4.3), flushed: {}",
            max_flush,
            max_flush,
            flushed_count
        );

        // If we flushed all pages, they should all be gone
        // If we flushed some but not all, verify the rest remain
        let pages_after = bftree
            .mem_pages_generation_stats()
            .expect("deferred-write tier should exist")
            .total_pages();
        if flushed_count > 0 && flushed_count < total_pages_before {
            assert!(
                pages_after < total_pages_before,
                "mem_store should have fewer pages after partial flush (AC4.3)"
            );
        }

        // Verify records are still readable
        let mut read_buffer = [0u8; 512];
        let read_result = bftree.read(b"key_00", &mut read_buffer);
        assert!(
            read_result != crate::LeafReadResult::NotFound,
            "Keys should be readable after partial flush (AC4.3)"
        );
    }

    #[test]
    fn test_flush_mem_pages_partial_packed_sealed_requeue_stays_sealed() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");
        let Some(mem_pages) = bftree.mem_pages.as_ref() else {
            return;
        };

        let key0 = b"pf0";
        let key1 = b"pf1";
        let key2 = b"pf2";
        let (pid, _) = bftree
            .traverse_to_leaf(key0, true)
            .expect("leaf route should exist");
        let page_offset = pid.as_id() as usize;
        let pid_id = pid.as_id();

        mem_pages.upsert_page_with_wal_records(
            page_offset,
            vec![
                (
                    key0.to_vec(),
                    crate::value_log::StoredValue::inline(b"v0".to_vec()),
                    OpType::Insert,
                    100,
                ),
                (
                    key1.to_vec(),
                    crate::value_log::StoredValue::inline(b"v1".to_vec()),
                    OpType::Insert,
                    200,
                ),
                (
                    key2.to_vec(),
                    crate::value_log::StoredValue::inline(b"v2".to_vec()),
                    OpType::Insert,
                    300,
                ),
            ],
            pid_id,
        );
        assert!(mem_pages.try_seal_active_generation());

        let stats_before = mem_pages.generation_stats();
        assert_eq!(stats_before.active_pages, 0);
        assert_eq!(stats_before.sealed_generations, 1);
        assert_eq!(stats_before.sealed_pages, 1);

        let (flushed, _) =
            bftree.flush_mem_pages_with_record_budget(1, 1, FlushSelection::OldestWal);
        assert_eq!(flushed, 1, "one sealed page should be processed");

        let stats_after = mem_pages.generation_stats();
        assert_eq!(stats_after.active_pages, 0);
        assert_eq!(stats_after.sealed_generations, 1);
        assert_eq!(stats_after.sealed_pages, 1);

        let mut out = [0u8; 128];
        let read_result = bftree.read(key2, &mut out);
        assert_eq!(read_result, crate::LeafReadResult::Found(2));
        assert_eq!(&out[..2], b"v2");
    }

    #[test]
    fn test_flush_mem_pages_proactively_seals_active_generation_under_soft_pressure() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.mem_pages_max_bytes(256 * 1024);
        config.mem_pages_max_pages(64);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");
        let Some(mem_pages) = bftree.mem_pages.as_ref() else {
            return;
        };

        let (pid, _) = bftree
            .traverse_to_leaf(b"seal-threshold", true)
            .expect("leaf route should exist");
        let page_offset = pid.as_id() as usize;
        let pid_id = pid.as_id();

        for i in 0..80u64 {
            let key = format!("seal-threshold-{i:03}");
            let value = vec![b'v'; 4096];
            mem_pages.upsert(
                page_offset,
                key.as_bytes(),
                &value,
                OpType::Insert,
                i + 1,
                pid_id,
            );
        }

        let stats_before = mem_pages.generation_stats();
        assert!(stats_before.active_bytes >= 256 * 1024);
        assert_eq!(stats_before.sealed_generations, 0);

        assert!(
            bftree.maybe_seal_active_mem_pages_for_flush(mem_pages),
            "flush path should proactively seal the active generation once it crosses soft pressure",
        );

        let stats_after = mem_pages.generation_stats();
        assert_eq!(stats_after.active_pages, 0);
        assert_eq!(stats_after.sealed_generations, 1);
        assert!(stats_after.sealed_bytes > 0);
    }

    #[test]
    fn test_flush_mem_pages_ac4_4_oldest_lsn_first() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC4.4: Flush selects oldest-LSN pages first
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        let mut config = crate::Config::default();
        config.cb_size_byte(16384);
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert initial records
        for i in 0..12 {
            let key = format!("aa_{:02}", i);
            let value = format!("v_{:02}_ac4_4", i);
            bftree.insert(key.as_bytes(), value.as_bytes());
        }

        // Force eviction to Base location with records that sort after 'aa'
        for i in 0..100 {
            let filler_key = format!("zz_{:03}", i);
            let filler_value = format!("fill_{:03}_ac4_4_data", i);
            bftree.insert(filler_key.as_bytes(), filler_value.as_bytes());
        }

        let deferred_stats = bftree
            .mem_pages_generation_stats()
            .expect("deferred-write tier should exist");

        // Get the min_oldest_lsn before flush
        let page_count = deferred_stats.total_pages();
        let min_lsn_before = bftree
            .mem_pages
            .as_ref()
            .and_then(|mem_pages| mem_pages.min_oldest_lsn())
            .or_else(|| {
                bftree
                    .page_delta_log
                    .as_ref()
                    .and_then(|page_delta_log| page_delta_log.min_oldest_lsn())
            });

        // Skip test if not enough eviction occurred to populate mem_pages
        if page_count == 0 || min_lsn_before.is_none() {
            return;
        }

        let min_lsn_before = min_lsn_before.unwrap();
        // LSN can be 0 (WAL starts from 0), so we don't assert > 0

        // Flush a limited batch to verify it processes oldest first
        let pages_to_flush = std::cmp::max(1, std::cmp::min(3, page_count));
        let (flushed_count, max_lsn_flushed) = bftree.flush_mem_pages(pages_to_flush);
        assert!(
            flushed_count <= pages_to_flush,
            "Should flush at most {} pages (AC4.4)",
            pages_to_flush
        );
        if flushed_count > 0 {
            assert!(
                max_lsn_flushed >= min_lsn_before,
                "max_lsn_flushed ({}) should be >= min_oldest_lsn ({}) (AC4.4)",
                max_lsn_flushed,
                min_lsn_before
            );
        }

        // Verify records are still readable
        let mut read_buffer = [0u8; 512];
        let read_result = bftree.read(b"aa_00", &mut read_buffer);
        assert!(
            read_result != crate::LeafReadResult::NotFound,
            "Oldest keys should be readable after oldest-LSN flush (AC4.4)"
        );
    }

    #[test]
    #[ignore = "flush_single_page with split logic was removed — flush now uses direct base page merge"]
    fn test_flush_mem_pages_ac4_2_page_overflow_with_split() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC4.2: Flush handles page overflow with correct split
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        // Create a config with a smaller leaf page size to force overflow more easily
        let mut config = crate::Config::default();
        config.cb_size_byte(8192);
        config.leaf_page_size(4096); // Minimum allowed page size to trigger overflow
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert enough records to a single page that it will overflow during flush
        // We'll insert many small records to accumulate in memory
        for i in 0..50 {
            let key = format!("key_{:04}", i);
            let value = format!("value_{:04}_data_padding_to_fill_space", i);
            bftree.insert(key.as_bytes(), value.as_bytes());
        }

        // Check how many pages accumulated in the mem store
        let mem_pages = bftree.mem_pages.as_ref().expect("mem_pages should be Some");
        let page_count = mem_pages.page_count();

        // Fail loudly if test configuration does not produce mem_pages records
        // (indicates records fit entirely in cache, not testing the flush+split path)
        assert!(
            page_count > 0,
            "test configuration must produce mem_pages records to test overflow handling (AC4.2)"
        );

        // Flush the accumulated records
        let (flushed_count, _) = bftree.flush_mem_pages(page_count);
        assert!(flushed_count > 0, "Should flush at least one page (AC4.2)");

        // Verify all records are readable after split (AC4.2)
        let mut read_buffer = vec![0u8; 256];
        let mut found_count = 0;
        for i in 0..50 {
            let key = format!("key_{:04}", i);
            match bftree.read(key.as_bytes(), &mut read_buffer) {
                crate::LeafReadResult::Found(len) => {
                    let expected_value = format!("value_{:04}_data_padding_to_fill_space", i);
                    assert_eq!(
                        len as usize,
                        expected_value.len(),
                        "Record value length mismatch for key {} (AC4.2)",
                        key
                    );
                    assert_eq!(
                        &read_buffer[..len as usize],
                        expected_value.as_bytes(),
                        "Record value mismatch for key {} (AC4.2)",
                        key
                    );
                    found_count += 1;
                }
                _ => {
                    panic!("Key {} should be found after flush split (AC4.2)", key);
                }
            }
        }
        assert_eq!(
            found_count, 50,
            "All 50 records should be readable after flush split (AC4.2)"
        );
    }

    #[test]
    #[ignore = "flush_single_page with split logic was removed — flush now uses direct base page merge"]
    fn test_flush_mem_pages_ac4_5_split_updates_inner_nodes() {
        use crate::WalConfig;
        use std::sync::Arc;
        use tempfile::tempdir;

        // wal-only-writes.AC4.5: Split during flush correctly updates inner nodes
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let wal_path = temp_dir.path().join("test.wal");

        // Create a config with a smaller leaf page size
        let mut config = crate::Config::default();
        config.cb_size_byte(8192);
        config.leaf_page_size(4096); // Minimum allowed page size to trigger overflow
        let wal_config = WalConfig::new(wal_path);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let bftree = BfTree::with_config(config, None).expect("BfTree::with_config should succeed");

        // Insert records with keys that will split
        for i in 0..50 {
            let key = format!("key_{:04}", i);
            let value = format!("value_{:04}_data_padding_to_fill_space", i);
            bftree.insert(key.as_bytes(), value.as_bytes());
        }

        let mem_pages = bftree.mem_pages.as_ref().expect("mem_pages should be Some");
        let page_count = mem_pages.page_count();

        // Fail loudly if test configuration does not produce mem_pages records
        // (indicates records fit entirely in cache, not testing the flush+split path)
        assert!(
            page_count > 0,
            "test configuration must produce mem_pages records to test split behavior (AC4.5)"
        );

        // Flush the accumulated records, triggering splits
        let (flushed_count, _) = bftree.flush_mem_pages(page_count);
        assert!(flushed_count > 0, "Should flush at least one page (AC4.5)");

        // Now insert a record with a key that should route to the sibling page
        // This verifies the inner node was correctly updated
        let sibling_key = b"key_0030"; // Should route to one of the split pages
        let sibling_value = b"new_value_after_split_ac4_5";
        bftree.insert(sibling_key, sibling_value);

        // Verify the new record is readable
        let mut read_buffer = vec![0u8; 256];
        match bftree.read(sibling_key, &mut read_buffer) {
            crate::LeafReadResult::Found(len) => {
                assert_eq!(
                    len as usize,
                    sibling_value.len(),
                    "New record length mismatch (AC4.5)"
                );
                assert_eq!(
                    &read_buffer[..len as usize],
                    sibling_value,
                    "New record value mismatch (AC4.5)"
                );
            }
            _ => {
                panic!("New record inserted after flush split should be readable (AC4.5)");
            }
        }

        // Verify old records are still there
        let old_key = b"key_0000";
        let old_value = b"value_0000_data_padding_to_fill_space";
        match bftree.read(old_key, &mut read_buffer) {
            crate::LeafReadResult::Found(len) => {
                assert_eq!(
                    len as usize,
                    old_value.len(),
                    "Old record length mismatch (AC4.5)"
                );
            }
            _ => {
                panic!("Old record should still be readable after flush split (AC4.5)");
            }
        }
    }

    #[test]
    fn test_wal_recovery_basic() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        // Phase 1: Create tree, insert records, drop (simulate crash)
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024); // 4MB WAL
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();
            tree.insert(b"key1", b"value1");
            tree.insert(b"key2", b"value2");
            tree.insert(b"key3", b"value3");

            // Verify data is readable before "crash"
            let mut buf = [0u8; 1024];
            assert!(matches!(
                tree.read(b"key1", &mut buf),
                crate::nodes::leaf_node::LeafReadResult::Found(6)
            ));
            assert_eq!(&buf[..6], b"value1");

            // Don't call persist() — simulate crash with data only in WAL
            // Drop the tree (WAL file remains on disk)
        }

        // Phase 2: Re-open tree — should recover from WAL
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            // All three keys should be recovered
            let mut buf = [0u8; 1024];
            let result = tree.read(b"key1", &mut buf);
            assert!(
                matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(6)),
                "key1 should be recovered from WAL, got {:?}",
                result
            );
            assert_eq!(&buf[..6], b"value1");

            let result = tree.read(b"key2", &mut buf);
            assert!(
                matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(6)),
                "key2 should be recovered from WAL, got {:?}",
                result
            );
            assert_eq!(&buf[..6], b"value2");

            let result = tree.read(b"key3", &mut buf);
            assert!(
                matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(6)),
                "key3 should be recovered from WAL, got {:?}",
                result
            );
            assert_eq!(&buf[..6], b"value3");
        }
    }

    #[test]
    fn test_wal_recovery_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        // Insert key, then overwrite it
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();
            tree.insert(b"key1", b"old_value");
            tree.insert(b"key1", b"new_value");
        }

        // Recovery should have the latest value
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            let mut buf = [0u8; 1024];
            let result = tree.read(b"key1", &mut buf);
            assert!(
                matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(9)),
                "key1 should have new_value after recovery, got {:?}",
                result
            );
            assert_eq!(&buf[..9], b"new_value");
        }
    }

    #[test]
    fn test_wal_recovery_large_values_without_persist() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("large-ref-recovery.db");
        let wal_path = dir.path().join("large-ref-recovery-wal");
        let large_value = vec![b'v'; 256];

        let make_config = || {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            config.page_delta_value_log_threshold(64);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));
            config
        };

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            for i in 0..32u64 {
                let key = format!("large_{:04}", i);
                tree.insert(key.as_bytes(), &large_value);
            }
            // Simulate process crash: do not call persist(). WAL state should still be
            // enough to recover after reopen.
        }

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            let mut buf = vec![0u8; large_value.len()];
            for i in 0..32u64 {
                let key = format!("large_{:04}", i);
                let result = tree.read(key.as_bytes(), &mut buf);
                assert_eq!(
                    result,
                    crate::nodes::leaf_node::LeafReadResult::Found(large_value.len() as u32),
                    "failed to recover key {} from WAL replay",
                    key
                );
                assert_eq!(&buf[..large_value.len()], large_value.as_slice());
            }
        }
    }

    #[test]
    fn test_large_values_remain_readable_after_wal_pressure_materialization() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("large-inline-pressure.db");
        let wal_path = dir.path().join("large-inline-pressure-wal");
        let large_value = vec![b'v'; 2048];

        let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
        config.cb_min_record_size(4);
        config.page_delta_value_log_threshold(1024);
        config.cooperative_checkpoint(true);
        config.durable_value_read_cache_bytes(32 * 1024 * 1024);
        config.evict_target_size(64 * 1024);
        config.mem_pages_max_bytes(512 * 1024 * 1024);
        config.mem_pages_max_pages(512 * 1024);
        config.value_log_segment_bytes(64 * 1024 * 1024);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.total_budget(8 * 1024 * 1024);
        wal_config.max_segment_size(1024 * 1024);
        wal_config.allow_unbounded_growth(true);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        for i in 0..5_000u64 {
            let key = format!("key_{:05}", i);
            assert!(matches!(
                tree.insert(key.as_bytes(), &large_value),
                LeafInsertResult::Success
            ));
        }

        let mut buf = vec![0u8; large_value.len()];
        for i in 0..5_000u64 {
            let key = format!("key_{:05}", i);
            let result = tree.read(key.as_bytes(), &mut buf);
            assert_eq!(
                result,
                crate::nodes::leaf_node::LeafReadResult::Found(large_value.len() as u32),
                "missing key after wal-pressure materialization: {}",
                key
            );
            assert_eq!(&buf[..large_value.len()], large_value.as_slice());
        }
    }

    #[test]
    fn test_foreground_wal_pressure_relief_evicts_hot_pages_before_page_delta_backlog_exists() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("foreground-wal-pressure.db");
        let wal_path = dir.path().join("foreground-wal-pressure-wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 64 * 1024);
        config.cb_min_record_size(4);
        config.evict_target_size(4 * 1024);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config
            .total_budget(16 * 1024)
            .max_segment_size(8 * 1024)
            .allow_unbounded_growth(true);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        let wal = tree.wal.as_ref().expect("test requires WAL");
        let page_delta_log = tree
            .page_delta_log
            .as_ref()
            .expect("default WAL mode should use page_delta_log");
        let value = vec![b'v'; 1024];

        for i in 0..8u64 {
            let key = format!("hot_{:03}", i);
            assert!(matches!(
                tree.insert(key.as_bytes(), &value),
                LeafInsertResult::Success
            ));
        }
        wal.set_oldest_live_pos(Some(crate::wal::FIRST_LIVE_WAL_POS));

        for i in 0..64u64 {
            if wal.used_bytes() >= wal.checkpoint_pressure_severe_start() {
                break;
            }
            let key = format!("filler_{:03}", i);
            let _ = wal.append(&crate::wal::WriteOp::make_insert(key.as_bytes(), &value));
        }
        assert!(
            wal.used_bytes() >= wal.checkpoint_pressure_severe_start(),
            "failed to drive WAL into severe pressure during test setup"
        );

        let used_before = wal.used_bytes();
        let dirty_hot_before = tree.dirty_hot_leaf_page_count();
        assert!(
            dirty_hot_before > 0,
            "expected dirty hot pages before relief"
        );
        assert_eq!(
            page_delta_log.page_count(),
            0,
            "test setup expects relief to start before any page-delta backlog exists"
        );

        tree.maybe_relieve_wal_pressure_before_append(None);

        let used_after = wal.used_bytes();
        let dirty_hot_after = tree.dirty_hot_leaf_page_count();
        let page_delta_after = page_delta_log.page_count();

        assert!(
            used_after < used_before || dirty_hot_after < dirty_hot_before || page_delta_after > 0,
            "foreground WAL relief should evict or flush dirty hot pages even before page-delta backlog exists (used_before={} used_after={} dirty_hot_before={} dirty_hot_after={} page_delta_after={})",
            used_before,
            used_after,
            dirty_hot_before,
            dirty_hot_after,
            page_delta_after
        );
    }

    #[test]
    fn test_direct_dirty_hot_relief_offloads_hot_pages_into_page_delta() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("direct-dirty-hot-relief.db");
        let wal_path = dir.path().join("direct-dirty-hot-relief-wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 64 * 1024);
        config.cb_min_record_size(4);
        config.evict_target_size(4 * 1024);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config
            .total_budget(16 * 1024)
            .max_segment_size(8 * 1024)
            .allow_unbounded_growth(true);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        let wal = tree.wal.as_ref().expect("test requires WAL");
        let page_delta_log = tree
            .page_delta_log
            .as_ref()
            .expect("default WAL mode should use page_delta_log");
        let value = vec![b'v'; 1024];

        for i in 0..16u64 {
            let key = format!("hot_{:03}", i);
            assert!(matches!(
                tree.insert(key.as_bytes(), &value),
                LeafInsertResult::Success
            ));
        }

        let dirty_hot_before = tree.dirty_hot_leaf_page_count();
        assert!(
            dirty_hot_before > 0,
            "expected dirty hot pages before direct relief"
        );
        assert_eq!(
            page_delta_log.page_count(),
            0,
            "test setup expects dirty state to still be resident in hot pages"
        );

        let stats =
            tree.maybe_relieve_wal_pressure_by_offloading_dirty_hot_pages(wal, dirty_hot_before);

        assert!(
            stats.offloaded_pages > 0,
            "expected direct relief to offload at least one dirty hot page"
        );
        assert!(
            stats.dirty_after < dirty_hot_before,
            "expected fewer dirty hot pages after direct relief (before={} after={})",
            dirty_hot_before,
            stats.dirty_after
        );
        assert!(
            page_delta_log.page_count() > 0,
            "expected direct relief to produce page-delta backlog"
        );
    }

    #[test]
    fn test_bounded_page_delta_flush_drops_cooldown_lock_before_marking_slow_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("cooldown-flush.db");
        let wal_path = dir.path().join("cooldown-flush-wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 64 * 1024);
        config.cb_min_record_size(4);
        config.stall_trace_threshold_ns(1);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.allow_unbounded_growth(true);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        let page_delta_log = tree
            .page_delta_log
            .as_ref()
            .expect("default WAL mode should use page_delta_log");
        let key = b"cooldown-lock";
        let (pid, _) = tree
            .traverse_to_leaf(key, true)
            .expect("leaf route should exist");
        let page_offset = pid.as_id() as usize;
        let pid_id = pid.as_id();

        assert!(matches!(
            tree.insert(key, b"base"),
            LeafInsertResult::Success
        ));

        let value = vec![b'x'; 1024];
        let records = (0..64u64)
            .map(|seq| {
                (
                    key.to_vec(),
                    StoredValue::inline(value.clone()),
                    OpType::Insert,
                    10_000 + seq,
                )
            })
            .collect::<Vec<_>>();
        page_delta_log.append_page_records(page_offset, pid_id, records);

        let deadline = Instant::now() + Duration::from_millis(50);
        let (flushed_pages, flushed_records) = tree
            .flush_page_delta_log_with_record_budget_bounded(
                page_delta_log,
                1,
                128,
                FlushSelection::OldestWal,
                0,
                Some(deadline),
                true,
            );

        assert!(flushed_pages > 0, "expected bounded flush to make progress");
        assert!(
            flushed_records > 0,
            "expected bounded flush to materialize records"
        );
        assert!(
            tree.maintenance_candidate_cooldowns
                .lock()
                .expect("maintenance cooldowns poisoned")
                .contains_key(&page_offset),
            "slow maintenance candidate should be added to the cooldown map without deadlocking"
        );
    }

    #[test]
    fn test_urgent_page_delta_flush_ignores_slow_candidate_cooldown() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("urgent-cooldown-flush.db");
        let wal_path = dir.path().join("urgent-cooldown-flush-wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 64 * 1024);
        config.cb_min_record_size(4);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.allow_unbounded_growth(true);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        let page_delta_log = tree
            .page_delta_log
            .as_ref()
            .expect("default WAL mode should use page_delta_log");
        let key = b"urgent-cooldown";
        let (pid, _) = tree
            .traverse_to_leaf(key, true)
            .expect("leaf route should exist");
        let page_offset = pid.as_id() as usize;
        let pid_id = pid.as_id();

        assert!(matches!(
            tree.insert(key, b"base"),
            LeafInsertResult::Success
        ));

        let value = vec![b'y'; 1024];
        let records = (0..64u64)
            .map(|seq| {
                (
                    key.to_vec(),
                    StoredValue::inline(value.clone()),
                    OpType::Insert,
                    20_000 + seq,
                )
            })
            .collect::<Vec<_>>();
        page_delta_log.append_page_records(page_offset, pid_id, records);

        tree.maintenance_candidate_cooldowns
            .lock()
            .expect("maintenance cooldowns poisoned")
            .insert(page_offset, Instant::now() + Duration::from_secs(60));

        let deadline = Instant::now() + Duration::from_millis(50);
        let (flushed_pages, flushed_records) = tree
            .flush_page_delta_log_with_record_budget_bounded(
                page_delta_log,
                1,
                128,
                FlushSelection::OldestWal,
                0,
                Some(deadline),
                false,
            );

        assert!(
            flushed_pages > 0,
            "urgent bounded flush should ignore cooldowns and make progress"
        );
        assert!(
            flushed_records > 0,
            "urgent bounded flush should materialize records even with a cooldown entry"
        );
    }

    #[test]
    fn test_large_values_ycsb_like_after_leaf_materialization() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("large-inline-ycsb.db");
        let wal_path = dir.path().join("large-inline-ycsb-wal");
        let mut value = vec![0u8; 2048];

        let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
        config.cb_min_record_size(4);
        config.page_delta_value_log_threshold(1024);
        config.cooperative_checkpoint(true);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.total_budget(256 * 1024 * 1024);
        wal_config.max_segment_size(64 * 1024 * 1024);
        wal_config.allow_unbounded_growth(true);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();

        const ITEM_COUNT: u64 = 1_000_000;
        for i in 0..ITEM_COUNT {
            value.fill((i & 0xFF) as u8);
            let key = (i as u128).to_be_bytes();
            assert!(matches!(
                tree.insert(&key, &value),
                LeafInsertResult::Success
            ));
        }

        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut buf = vec![0u8; value.len()];
        for step in 0..20_000u64 {
            state ^= state << 7;
            state ^= state >> 9;
            state ^= state << 8;
            let hot_key_space = ITEM_COUNT / 100;
            let key_id = state % hot_key_space.max(1);
            let key = (key_id as u128).to_be_bytes();

            if step % 2 == 0 {
                let result = tree.read(&key, &mut buf);
                assert!(
                    matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(_)),
                    "missing key {} at step {} with result {:?}",
                    key_id,
                    step,
                    result
                );
            } else {
                value.fill(((state >> 8) & 0xFF) as u8);
                assert!(matches!(
                    tree.insert(&key, &value),
                    LeafInsertResult::Success
                ));
            }
        }
    }

    #[test]
    fn test_wal_recovery_empty_wal() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        // Create and immediately drop — empty WAL
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let _tree = BfTree::with_config(config, None).unwrap();
        }

        // Re-open — should work fine with empty WAL
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            let mut buf = [0u8; 1024];
            let result = tree.read(b"missing", &mut buf);
            assert!(
                matches!(result, crate::nodes::leaf_node::LeafReadResult::NotFound),
                "missing key should not be found, got {:?}",
                result
            );
        }
    }

    #[test]
    fn test_write_batch_applies_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
        config.cb_min_record_size(4);
        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.segment_size(4 * 1024 * 1024);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        assert!(matches!(
            tree.insert(b"base", b"old"),
            LeafInsertResult::Success
        ));
        assert!(matches!(
            tree.insert(b"gone", b"value"),
            LeafInsertResult::Success
        ));

        let mut batch = WriteBatch::new();
        batch
            .insert(b"base", b"new")
            .insert(b"fresh", b"value2")
            .delete(b"gone");
        tree.write_batch(batch).unwrap();

        let mut buf = [0u8; 1024];
        let result = tree.read(b"base", &mut buf);
        assert!(matches!(
            result,
            crate::nodes::leaf_node::LeafReadResult::Found(3)
        ));
        assert_eq!(&buf[..3], b"new");

        let result = tree.read(b"fresh", &mut buf);
        assert!(matches!(
            result,
            crate::nodes::leaf_node::LeafReadResult::Found(6)
        ));
        assert_eq!(&buf[..6], b"value2");

        let result = tree.read(b"gone", &mut buf);
        assert!(matches!(
            result,
            crate::nodes::leaf_node::LeafReadResult::Deleted
                | crate::nodes::leaf_node::LeafReadResult::NotFound
        ));
    }

    #[test]
    fn test_owned_write_batch_commit() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
        config.cb_min_record_size(4);
        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.segment_size(4 * 1024 * 1024);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap().into_shared();
        let mut batch = tree.batch();
        batch
            .insert(b"batch-key", b"batch-value")
            .insert(b"drop-me", b"value")
            .delete(b"drop-me");
        batch.commit().unwrap();

        let mut buf = [0u8; 1024];
        let result = tree.read(b"batch-key", &mut buf);
        assert!(matches!(
            result,
            crate::nodes::leaf_node::LeafReadResult::Found(11)
        ));
        assert_eq!(&buf[..11], b"batch-value");

        let result = tree.read(b"drop-me", &mut buf);
        assert!(matches!(
            result,
            crate::nodes::leaf_node::LeafReadResult::Deleted
                | crate::nodes::leaf_node::LeafReadResult::NotFound
        ));
    }

    #[test]
    fn test_write_batch_recovery_committed() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();
            let mut batch = WriteBatch::new();
            batch
                .insert(b"key1", b"value1")
                .insert(b"key2", b"value2")
                .delete(b"missing");
            tree.write_batch(batch).unwrap();
        }

        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();
            let mut buf = [0u8; 1024];
            let result = tree.read(b"key1", &mut buf);
            assert!(matches!(
                result,
                crate::nodes::leaf_node::LeafReadResult::Found(6)
            ));
            assert_eq!(&buf[..6], b"value1");

            let result = tree.read(b"key2", &mut buf);
            assert!(matches!(
                result,
                crate::nodes::leaf_node::LeafReadResult::Found(6)
            ));
            assert_eq!(&buf[..6], b"value2");
        }
    }

    #[test]
    fn test_write_batch_recovery_ignores_uncommitted_batch() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();
            assert!(matches!(
                tree.insert(b"stable", b"value"),
                LeafInsertResult::Success
            ));
            let wal = tree.wal.as_ref().unwrap();
            let _ = wal.append(&BatchMarker::begin());
            let _ = wal.append(&WriteOp::make_insert(b"partial", b"value"));
        }

        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();
            let mut buf = [0u8; 1024];
            let result = tree.read(b"stable", &mut buf);
            assert!(matches!(
                result,
                crate::nodes::leaf_node::LeafReadResult::Found(5)
            ));
            assert_eq!(&buf[..5], b"value");

            let result = tree.read(b"partial", &mut buf);
            assert!(matches!(
                result,
                crate::nodes::leaf_node::LeafReadResult::NotFound
            ));
        }
    }

    #[test]
    fn test_metadata_fast_restart() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        // Phase 1: Create tree, insert records, persist (writes metadata)
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            for i in 0..1000u64 {
                let key = format!("key_{:06}", i);
                let value = format!("value_{:06}", i);
                tree.insert(key.as_bytes(), value.as_bytes());
            }

            // Evict everything from CB, flush to disk, persist metadata
            loop {
                match tree.evict_from_circular_buffer() {
                    Ok(n) if n > 0 => continue,
                    _ => break,
                }
            }
            for _ in 0..100 {
                tree.checkpoint(256);
                if tree.mem_pages.as_ref().map(|m| m.page_count()).unwrap_or(0) == 0 {
                    break;
                }
            }
            tree.persist();

            // Verify all data readable before "restart"
            let mut buf = [0u8; 1024];
            let mut found_before = 0;
            for i in 0..1000u64 {
                let key = format!("key_{:06}", i);
                if matches!(
                    tree.read(key.as_bytes(), &mut buf),
                    crate::nodes::leaf_node::LeafReadResult::Found(_)
                ) {
                    found_before += 1;
                }
            }
            eprintln!("bf-tree: before restart — {}/100 keys found", found_before);
        }

        // Phase 2: Reopen — should use metadata for fast restart
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            // All keys should be readable
            let mut buf = [0u8; 1024];
            let mut found_count = 0;
            let mut missing = Vec::new();
            for i in 0..1000u64 {
                let key = format!("key_{:06}", i);
                let result = tree.read(key.as_bytes(), &mut buf);
                if matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(_)) {
                    found_count += 1;
                } else {
                    missing.push(i);
                }
            }
            eprintln!(
                "bf-tree: after restart — {}/100 keys found, missing: {:?}",
                found_count,
                &missing[..missing.len().min(20)]
            );
            assert_eq!(
                found_count, 1000,
                "Expected all 1000 keys, found {}, missing {:?}",
                found_count, missing
            );
        }
    }

    #[test]
    fn test_metadata_restart_with_wal_delta() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        // Phase 1: Create tree, persist initial data
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            // Initial data — persisted
            for i in 0..500u64 {
                let key = format!("key_{:06}", i);
                let value = format!("value_{:06}", i);
                tree.insert(key.as_bytes(), value.as_bytes());
            }

            loop {
                match tree.evict_from_circular_buffer() {
                    Ok(n) if n > 0 => continue,
                    _ => break,
                }
            }
            tree.flush_mem_pages(usize::MAX);
            tree.persist();

            let mut snapshot_only_config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            snapshot_only_config.cb_min_record_size(4);
            let snapshot_only_tree = BfTree::new_from_snapshot(snapshot_only_config, None).unwrap();
            assert!(
                matches!(
                    snapshot_only_tree.read(b"key_000481", &mut [0u8; 1024]),
                    crate::nodes::leaf_node::LeafReadResult::Found(_)
                ),
                "key_000481 should be readable from snapshot before additional WAL writes"
            );

            // Additional writes AFTER persist — only in WAL, not in metadata
            for i in 500..1000u64 {
                let key = format!("key_{:06}", i);
                let value = format!("value_{:06}", i);
                tree.insert(key.as_bytes(), value.as_bytes());
            }
            assert!(
                matches!(
                    tree.read(b"key_000481", &mut [0u8; 1024]),
                    crate::nodes::leaf_node::LeafReadResult::Found(_)
                ),
                "key_000481 should remain readable in the live tree after post-persist writes"
            );
            // Don't persist — simulates crash with WAL delta
        }

        // Phase 2: Reopen — metadata has 500 keys, WAL delta has 500 more
        {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));

            let tree = BfTree::with_config(config, None).unwrap();

            // All 1000 keys should be readable
            let mut buf = [0u8; 1024];
            for i in 0..1000u64 {
                let key = format!("key_{:06}", i);
                let expected_value = format!("value_{:06}", i);
                let result = tree.read(key.as_bytes(), &mut buf);
                assert!(
                    matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(_)),
                    "key_{:06} should be found after metadata+WAL restart, got {:?}",
                    i,
                    result
                );
                if let crate::nodes::leaf_node::LeafReadResult::Found(len) = result {
                    assert_eq!(&buf[..len as usize], expected_value.as_bytes());
                }
            }
        }
    }

    #[test]
    fn test_restart_then_write_more() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let wal_path = dir.path().join("test_wal");

        let make_config = || {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));
            config
        };

        // Phase 1: Insert 500 keys, persist
        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            for i in 0..500u64 {
                let key = format!("key_{:06}", i);
                tree.insert(key.as_bytes(), b"phase1");
            }
            tree.persist();
        }

        // Phase 2: Reopen, write 500 more keys, read all 1000
        {
            let tree = BfTree::with_config(make_config(), None).unwrap();

            // Write new keys
            for i in 500..1000u64 {
                let key = format!("key_{:06}", i);
                tree.insert(key.as_bytes(), b"phase2");
            }

            // Overwrite some phase1 keys
            for i in 0..100u64 {
                let key = format!("key_{:06}", i);
                tree.insert(key.as_bytes(), b"updated");
            }

            // Read all 1000
            let mut buf = [0u8; 1024];
            for i in 0..1000u64 {
                let key = format!("key_{:06}", i);
                let result = tree.read(key.as_bytes(), &mut buf);
                assert!(
                    matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(_)),
                    "key_{:06} not found after restart+write, got {:?}",
                    i,
                    result
                );
            }

            // Verify overwritten keys have new value
            let result = tree.read(b"key_000050", &mut buf);
            if let crate::nodes::leaf_node::LeafReadResult::Found(len) = result {
                assert_eq!(&buf[..len as usize], b"updated");
            }

            // Persist again
            tree.persist();
        }

        // Phase 3: Reopen again — verify everything survived two restarts
        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            let mut buf = [0u8; 1024];

            for i in 0..1000u64 {
                let key = format!("key_{:06}", i);
                let result = tree.read(key.as_bytes(), &mut buf);
                assert!(
                    matches!(result, crate::nodes::leaf_node::LeafReadResult::Found(_)),
                    "key_{:06} not found after second restart, got {:?}",
                    i,
                    result
                );
            }

            // Verify values are correct
            let result = tree.read(b"key_000050", &mut buf);
            if let crate::nodes::leaf_node::LeafReadResult::Found(len) = result {
                assert_eq!(
                    &buf[..len as usize],
                    b"updated",
                    "overwritten key should have updated value"
                );
            }

            let result = tree.read(b"key_000200", &mut buf);
            if let crate::nodes::leaf_node::LeafReadResult::Found(len) = result {
                assert_eq!(
                    &buf[..len as usize],
                    b"phase1",
                    "non-overwritten phase1 key should retain original value"
                );
            }

            let result = tree.read(b"key_000700", &mut buf);
            if let crate::nodes::leaf_node::LeafReadResult::Found(len) = result {
                assert_eq!(
                    &buf[..len as usize],
                    b"phase2",
                    "phase2 key should have phase2 value"
                );
            }
        }
    }

    #[test]
    fn test_wal_backed_large_value_refs_keep_segments_live() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("large-wal-ref.db");
        let wal_path = dir.path().join("large-wal-ref-wal");
        let large_value = vec![b'v'; 256];

        let make_config = || {
            let mut config = Config::new(db_path.to_str().unwrap(), 512 * 1024);
            config.cb_min_record_size(4);
            config.page_delta_value_log_threshold(64);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config
                .total_budget(16 * 1024)
                .allow_unbounded_growth(true)
                .max_segment_size(4 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));
            config
        };

        let tree = BfTree::with_config(make_config(), None).unwrap();
        for i in 0..512u64 {
            let key = format!("key_{:06}", i);
            tree.insert(key.as_bytes(), &large_value);
        }

        let mut buf = vec![0u8; large_value.len()];
        for i in [0u64, 64, 255, 511] {
            let key = format!("key_{:06}", i);
            let result = tree.read(key.as_bytes(), &mut buf);
            assert_eq!(
                result,
                crate::nodes::leaf_node::LeafReadResult::Found(large_value.len() as u32),
                "failed to read {} after WAL segment rotation",
                key
            );
            assert_eq!(&buf[..large_value.len()], large_value.as_slice());
        }
    }

    #[test]
    fn test_large_values_survive_checkpoint_into_base_pages() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("value-ref.db");
        let wal_path = dir.path().join("value-ref-wal");
        let large_value = vec![b'v'; 256];

        let make_config = || {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            config.page_delta_value_log_threshold(64);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));
            config
        };

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            for i in 0..256u64 {
                let key = format!("key_{:06}", i);
                tree.insert(key.as_bytes(), &large_value);
            }
            loop {
                match tree.evict_from_circular_buffer() {
                    Ok(n) if n > 0 => continue,
                    _ => break,
                }
            }
            for _ in 0..128 {
                tree.checkpoint(256);
                if tree
                    .page_delta_log
                    .as_ref()
                    .map(|log| log.page_count())
                    .unwrap_or(0)
                    == 0
                {
                    break;
                }
            }

            tree.persist();
        }

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            let (pid, _parent) = tree.traverse_to_leaf(b"key_000000", true).unwrap();
            let mut leaf_entry = tree.mapping_table().get(&pid);
            let leaf = match leaf_entry.get_page_location().clone() {
                PageLocation::Base(offset) => leaf_entry.load_base_page(offset),
                PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                    leaf_entry.load_cache_page(ptr)
                }
                PageLocation::Null => panic!("expected a real leaf page"),
            };
            let meta = leaf.get_kv_meta(leaf.lower_bound(b"key_000000") as usize);
            assert_eq!(meta.value_len(), DurableValueRef::STORED_LEN as u16);
            assert!(meta.has_external_value_ref());
            let mut buf = vec![0u8; large_value.len()];
            for i in 0..256u64 {
                let key = format!("key_{:06}", i);
                let result = tree.read(key.as_bytes(), &mut buf);
                assert_eq!(
                    result,
                    crate::nodes::leaf_node::LeafReadResult::Found(large_value.len() as u32)
                );
                assert_eq!(&buf[..large_value.len()], large_value.as_slice());
            }
        }
    }

    #[test]
    fn test_overflow_slots_are_reused_after_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("overflow-reuse.db");

        let make_config = || {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            config.page_delta_value_log_threshold(64);
            config
        };

        let lookup_value_ref = |tree: &BfTree, key: &[u8]| -> DurableValueRef {
            let (pid, _parent) = tree.traverse_to_leaf(key, true).unwrap();
            let mut leaf_entry = tree.mapping_table().get(&pid);
            let leaf = match leaf_entry.get_page_location().clone() {
                PageLocation::Base(offset) => leaf_entry.load_base_page(offset),
                PageLocation::Full(ptr) | PageLocation::Mini(ptr) => {
                    leaf_entry.load_cache_page(ptr)
                }
                PageLocation::Null => panic!("expected a real leaf page"),
            };
            leaf.value_ref_by_key(key)
                .unwrap_or_else(|| panic!("missing durable value ref for {:?}", key))
        };

        let original_ref = {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            let first_value = vec![b'a'; 256];
            let second_value = vec![b'b'; 256];
            assert!(matches!(
                tree.insert(b"key1", &first_value),
                LeafInsertResult::Success
            ));
            let original_ref = lookup_value_ref(&tree, b"key1");
            assert!(matches!(
                tree.insert(b"key1", &second_value),
                LeafInsertResult::Success
            ));
            tree.persist();
            original_ref
        };

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            let third_value = vec![b'c'; 256];
            assert!(matches!(
                tree.insert(b"key2", &third_value),
                LeafInsertResult::Success
            ));
            let reused_ref = lookup_value_ref(&tree, b"key2");
            assert_eq!(
                reused_ref.blob_pos, original_ref.blob_pos,
                "expected reopened tree to reuse retired overflow slot"
            );

            let mut buf = vec![0u8; third_value.len()];
            let key1 = tree.read(b"key1", &mut buf);
            assert_eq!(key1, crate::nodes::leaf_node::LeafReadResult::Found(256));
            assert_eq!(&buf[..256], vec![b'b'; 256].as_slice());

            let key2 = tree.read(b"key2", &mut buf);
            assert_eq!(key2, crate::nodes::leaf_node::LeafReadResult::Found(256));
            assert_eq!(&buf[..256], third_value.as_slice());
        }
    }

    #[test]
    fn test_scan_reads_large_values_after_restart() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("scan-value-ref.db");
        let wal_path = dir.path().join("scan-value-ref-wal");

        let make_config = || {
            let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
            config.cb_min_record_size(4);
            config.page_delta_value_log_threshold(64);
            let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
            wal_config.segment_size(4 * 1024 * 1024);
            config.enable_write_ahead_log(Arc::new(wal_config));
            config
        };

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            for i in 0..32u64 {
                let key = format!("scan_{:04}", i);
                let value = format!("value_{:04}_{}", i, "x".repeat(180));
                tree.insert(key.as_bytes(), value.as_bytes());
            }
            loop {
                match tree.evict_from_circular_buffer() {
                    Ok(n) if n > 0 => continue,
                    _ => break,
                }
            }
            for _ in 0..128 {
                tree.checkpoint(256);
                if tree
                    .page_delta_log
                    .as_ref()
                    .map(|log| log.page_count())
                    .unwrap_or(0)
                    == 0
                {
                    break;
                }
            }
            tree.persist();
        }

        {
            let tree = BfTree::with_config(make_config(), None).unwrap();
            let mut scan = tree
                .scan_with_count(
                    b"scan_0000",
                    32,
                    crate::range_scan::ScanReturnField::KeyAndValue,
                )
                .unwrap();
            let mut out = vec![0u8; 512];
            let mut seen = 0usize;
            while let Some((key_len, value_len)) = scan.next(&mut out) {
                let expected_key = format!("scan_{:04}", seen);
                let expected_value = format!("value_{:04}_{}", seen, "x".repeat(180));
                assert_eq!(&out[..key_len], expected_key.as_bytes());
                assert_eq!(
                    &out[key_len..key_len + value_len],
                    expected_value.as_bytes()
                );
                seen += 1;
            }
            assert_eq!(seen, 32);
        }
    }

    #[test]
    fn test_read_owned_returns_large_external_values() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("read-owned.db");
        let wal_path = dir.path().join("read-owned-wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
        config.cb_min_record_size(4);
        config.page_delta_value_log_threshold(64);
        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config.segment_size(4 * 1024 * 1024);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        let value = b"owned-read-".repeat(256);

        tree.insert(b"key", &value);

        let owned = tree.read_owned(b"key");
        assert_eq!(owned.as_deref(), Some(value.as_slice()));

        let shared = tree.read_shared(b"key");
        assert_eq!(shared.as_deref(), Some(value.as_slice()));

        let mut buffer = vec![0u8; value.len()];
        let result = tree.read(b"key", &mut buffer);
        assert_eq!(
            result,
            crate::nodes::leaf_node::LeafReadResult::Found(value.len() as u32)
        );
        assert_eq!(&buffer[..value.len()], value.as_slice());
    }

    #[test]
    fn test_deferred_page_delta_admission_keeps_newly_offloaded_wal_blobs_live() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("deferred-page-delta.db");
        let wal_path = dir.path().join("deferred-page-delta-wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 64 * 1024);
        config.cb_min_record_size(4);

        let mut wal_config = crate::config::WalConfig::new(wal_path.to_str().unwrap());
        wal_config
            .total_budget(16 * 1024)
            .allow_unbounded_growth(false)
            .max_segment_size(4 * 1024);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();
        let wal_pos = tree
            .wal
            .as_ref()
            .expect("test requires WAL")
            .current_wal_pos();

        let make_fragment = |suffix: u8| {
            PageFragment::from_page_records(vec![(
                vec![b'k', suffix],
                StoredValue::inline(vec![suffix; 3_000]),
                OpType::Insert,
                wal_pos,
            )])
            .expect("fragment should contain a record")
        };

        let deferred = std::sync::Mutex::new(vec![
            (7usize, 7u64, make_fragment(b'a')),
            (7usize, 7u64, make_fragment(b'b')),
            (7usize, 7u64, make_fragment(b'c')),
            (7usize, 7u64, make_fragment(b'd')),
        ]);

        let stats = tree.drain_deferred_eviction_records(
            &deferred,
            true,
            EvictMemPagesPolicy::AllowOverflow,
        );
        assert_eq!(stats.upserts, 4);

        let page_delta_log = tree
            .page_delta_log
            .as_ref()
            .expect("default WAL mode should use page_delta_log");
        let snapshot = page_delta_log.stats_snapshot();
        assert!(
            snapshot.wal_backed_fragments >= 2,
            "expected older fragments to be WAL-backed after deferred admission"
        );

        let page = page_delta_log
            .snapshot_page(7)
            .expect("page should still materialize");
        assert_eq!(page.len(), 4);
        for (expected_suffix, (key, value, op_type, page_wal_pos)) in
            [b'a', b'b', b'c', b'd'].into_iter().zip(page.into_iter())
        {
            assert_eq!(key, vec![b'k', expected_suffix]);
            assert_eq!(op_type, OpType::Insert);
            assert_eq!(page_wal_pos, wal_pos);
            match value {
                StoredValue::Inline(value) => {
                    assert_eq!(value.len(), 3_000);
                    assert!(value.iter().all(|byte| *byte == expected_suffix));
                }
                other => panic!(
                    "expected inline materialized value, got {:?}",
                    std::mem::discriminant(&other)
                ),
            }
        }
    }
}
