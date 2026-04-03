// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use memmap2::MmapMut;

mod operations;

use crate::config::WalConfig;
use crate::internal_metrics::MetricU64;
use crate::nodes::leaf_node::OpType;
use crate::sync::Condvar;
use crate::sync::Mutex;
use crate::tree::WalMetrics;
use crate::value_log::{DurableValueRef, StoredValue, ValueLog};

pub(crate) use operations::{BatchMarker, BatchMarkerKind, LogEntry, WriteOp};

use operations::parse_batch_marker;

const NO_LIVE_POS: u64 = 0;
pub(crate) const FIRST_LIVE_WAL_POS: u64 = 1u64 << 32;
const MIN_SEGMENT_FILE_SIZE: usize = 1024 * 1024;
const MAX_SEGMENT_FILE_SIZE: usize = 16 * 1024 * 1024;
const MAX_CACHED_SEALED_SEGMENT_FILES: usize = 128;
const RECLAIM_SEGMENT_GRACE: u64 = 2;
const RECLAIM_READ_GRACE_MS: u64 = 1_000;
const PAGE_DELTA_VALUE_BLOB_TAG: u8 = 0xFF;
const PAGE_DELTA_VALUE_BLOB_HEADER_LEN: usize = 9;

pub(crate) trait LogEntryImpl<'a> {
    fn log_size(&self) -> usize;
    fn write_to_buffer(&self, buffer: &mut [u8]);
    fn read_from_buffer(buffer: &'a [u8]) -> Self;
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AppendStats {
    pub total_ns: u64,
    pub wait_ns: u64,
    pub wait_loops: u64,
    pub lock_wait_ns: u64,
    pub reclaim_ns: u64,
    pub rotate_ns: u64,
    pub write_ns: u64,
    pub locked_ns: u64,
}

impl AppendStats {
    pub fn had_wait(self) -> bool {
        self.wait_loops > 0 || self.wait_ns > 0
    }
}

#[derive(Clone, Debug)]
struct WalSegmentMeta {
    path: PathBuf,
    len: usize,
    sealed: bool,
}

struct WalState {
    active_id: u64,
    active_file: std::fs::File,
    active_mmap: MmapMut,
    active_len: usize,
    used_bytes: usize,
    segments: BTreeMap<u64, WalSegmentMeta>,
    spare_segment: Option<PreparedSegment>,
}

struct PreparedSegment {
    id: u64,
    path: PathBuf,
    file: std::fs::File,
    mmap: MmapMut,
}

struct PendingSegmentTruncation {
    segment_id: u64,
    path: PathBuf,
    len: usize,
}

struct PendingRetiredSegment {
    segment_id: u64,
    file: std::fs::File,
    mmap: MmapMut,
}

struct RotateResult {
    pending_truncation: PendingSegmentTruncation,
    retired_segment: PendingRetiredSegment,
}

struct ReclaimedSegmentGrace {
    path: PathBuf,
    len: usize,
    delete_after: std::time::Instant,
}

#[derive(Default)]
struct ReclaimResult {
    freed_space: bool,
    grace_segments: Vec<(u64, PathBuf, usize)>,
    deleted_segments: Vec<(u64, PathBuf)>,
}

impl ReclaimResult {
    fn merge(&mut self, other: Self) {
        self.freed_space |= other.freed_space;
        self.grace_segments.extend(other.grace_segments);
        self.deleted_segments.extend(other.deleted_segments);
    }
}

#[derive(Default)]
struct SealedSegmentFileCache {
    files: BTreeMap<u64, Arc<std::fs::File>>,
    lru: VecDeque<u64>,
}

impl SealedSegmentFileCache {
    fn get(&mut self, segment_id: u64) -> Option<Arc<std::fs::File>> {
        let file = self.files.get(&segment_id).cloned();
        if file.is_some() {
            self.touch(segment_id);
        }
        file
    }

    fn insert(&mut self, segment_id: u64, file: Arc<std::fs::File>) -> Arc<std::fs::File> {
        if let Some(existing) = self.files.get(&segment_id).cloned() {
            self.touch(segment_id);
            return existing;
        }

        self.files.insert(segment_id, Arc::clone(&file));
        self.touch(segment_id);
        self.evict_overflow();
        file
    }

    fn remove(&mut self, segment_id: u64) {
        self.files.remove(&segment_id);
        self.lru.retain(|id| *id != segment_id);
    }

    fn clear(&mut self) {
        self.files.clear();
        self.lru.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.files.len()
    }

    fn touch(&mut self, segment_id: u64) {
        self.lru.retain(|id| *id != segment_id);
        self.lru.push_back(segment_id);
    }

    fn evict_overflow(&mut self) {
        while self.files.len() > MAX_CACHED_SEALED_SEGMENT_FILES {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            self.files.remove(&oldest);
        }
    }
}

pub(crate) struct WriteAheadLog {
    state: Mutex<WalState>,
    sealed_segment_files: Mutex<SealedSegmentFileCache>,
    reclaimed_segment_grace: Mutex<BTreeMap<u64, ReclaimedSegmentGrace>>,
    pending_retired_segments: Mutex<VecDeque<PendingRetiredSegment>>,
    pending_segment_truncations: Mutex<VecDeque<PendingSegmentTruncation>>,
    background_file_worker_thread: Mutex<Option<std::thread::Thread>>,
    space_available: Condvar,
    next_lsn: AtomicU64,
    total_appended_bytes: AtomicU64,
    oldest_live_pos: AtomicU64,
    background_file_worker_started: std::sync::atomic::AtomicBool,
    background_file_worker_requested: std::sync::atomic::AtomicBool,
    total_budget: usize,
    overcommit_budget: usize,
    allow_unbounded_growth: bool,
    segment_file_size: usize,
    config: Arc<WalConfig>,
    metrics: Option<Arc<WalMetrics>>,
}

impl Drop for WriteAheadLog {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            let _ = state.active_mmap.flush();
            let _ = state.active_file.sync_data();
            if let Some(prepared) = state.spare_segment.take() {
                let _ = std::fs::remove_file(prepared.path);
            }
        }
    }
}

impl WriteAheadLog {
    pub(crate) fn new(config: Arc<WalConfig>, metrics: Option<Arc<WalMetrics>>) -> Arc<Self> {
        let total_budget = config.total_budget.max(4096);
        let overcommit_budget = config.overcommit_budget.min(total_budget);
        let segment_file_size = config
            .max_segment_size
            .map(|size| size.clamp(4096, total_budget))
            .unwrap_or_else(|| compute_segment_file_size(total_budget));

        prepare_wal_dir(&config.file_path);
        let state = load_state(&config.file_path, segment_file_size).unwrap_or_else(|| {
            create_fresh_state(&config.file_path, segment_file_size)
                .expect("Failed to initialize WAL state")
        });
        let wal = Arc::new(Self {
            state: Mutex::new(state),
            sealed_segment_files: Mutex::new(SealedSegmentFileCache::default()),
            reclaimed_segment_grace: Mutex::new(BTreeMap::new()),
            pending_retired_segments: Mutex::new(VecDeque::new()),
            pending_segment_truncations: Mutex::new(VecDeque::new()),
            background_file_worker_thread: Mutex::new(None),
            space_available: Condvar::new(),
            next_lsn: AtomicU64::new(0),
            total_appended_bytes: AtomicU64::new(0),
            oldest_live_pos: AtomicU64::new(NO_LIVE_POS),
            background_file_worker_started: std::sync::atomic::AtomicBool::new(false),
            background_file_worker_requested: std::sync::atomic::AtomicBool::new(false),
            total_budget,
            overcommit_budget,
            allow_unbounded_growth: config.allow_unbounded_growth,
            segment_file_size,
            config,
            metrics,
        });
        wal
    }

    pub(crate) fn dir_path(&self) -> &Path {
        &self.config.file_path
    }

    fn stall_trace_threshold_ns(&self) -> u64 {
        self.config.stall_trace_threshold_ns
    }

    fn maybe_log_stall(&self, kind: &str, total_ns: u64, details: impl FnOnce() -> String) {
        let threshold_ns = self.stall_trace_threshold_ns();
        if threshold_ns == 0 || total_ns < threshold_ns {
            return;
        }

        eprintln!(
            "bf-tree stall: wal {} total={:.1}ms {}",
            kind,
            total_ns as f64 / 1_000_000.0,
            details()
        );
    }

    fn scan_entries(&self, min_lsn: u64) -> Vec<(Vec<u8>, StoredValue, OpType)> {
        use operations::WriteOp;

        enum RecoveryEntry {
            Write(Vec<u8>, StoredValue, OpType),
            BatchMarker(BatchMarkerKind),
        }

        let mut entries: Vec<(u64, RecoveryEntry)> = Vec::new();
        let mut skipped_checksum = 0usize;

        {
            let state = self.state.lock().unwrap();
            state
                .active_mmap
                .flush()
                .expect("Failed to flush active WAL segment");
        }

        for path in list_segment_paths(&self.config.file_path) {
            let mut file = match std::fs::OpenOptions::new().read(true).open(&path) {
                Ok(file) => file,
                Err(_) => continue,
            };
            let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
            let mut offset = 0usize;

            while offset + LogHeader::size() <= file_len {
                let mut header_bytes = [0u8; LogHeader::size()];
                if file.seek(SeekFrom::Start(offset as u64)).is_err()
                    || file.read_exact(&mut header_bytes).is_err()
                {
                    break;
                }
                let header = LogHeader::from_slice(&header_bytes);
                if header.log_len == 0
                    || header.log_len < LogHeader::size()
                    || header.log_len > self.segment_file_size
                    || offset + header.log_len > file_len
                {
                    break;
                }

                let data_len = header.log_len - LogHeader::size();
                let mut data = vec![0u8; data_len];
                if file.read_exact(&mut data).is_err() {
                    break;
                }

                let computed = {
                    use std::hash::Hasher;
                    let mut h = rapidhash::fast::RapidHasher::default();
                    h.write(&data);
                    h.finish()
                };
                if computed != header.checksum {
                    skipped_checksum += 1;
                    break;
                }

                if let Some(kind) = parse_batch_marker(&data) {
                    entries.push((header.lsn, RecoveryEntry::BatchMarker(kind)));
                } else if header.lsn >= min_lsn && data_len >= 5 {
                    let key_size = u16::from_le_bytes([data[0], data[1]]) as usize;
                    let value_size = u16::from_le_bytes([data[2], data[3]]) as usize;

                    if 6 + key_size + value_size == data_len && key_size > 0 {
                        let op = WriteOp::read_from_buffer(&data);
                        entries.push((
                            header.lsn,
                            RecoveryEntry::Write(op.key.to_vec(), op.to_owned_value(), op.op_type),
                        ));
                    }
                }

                offset += header.log_len;
            }
        }

        if skipped_checksum > 0 {
            eprintln!(
                "bf-tree: WAL recovery skipped {} corrupt entries",
                skipped_checksum
            );
        }

        entries.sort_unstable_by_key(|e| e.0);
        let mut deduped: std::collections::BTreeMap<Vec<u8>, (StoredValue, OpType)> =
            std::collections::BTreeMap::new();
        let mut pending_batch: Vec<(Vec<u8>, StoredValue, OpType)> = Vec::new();
        let mut batch_active = false;
        for (_lsn, entry) in entries {
            match entry {
                RecoveryEntry::Write(key, value, op) => {
                    if batch_active {
                        pending_batch.push((key, value, op));
                    } else {
                        deduped.insert(key, (value, op));
                    }
                }
                RecoveryEntry::BatchMarker(BatchMarkerKind::Begin) => {
                    pending_batch.clear();
                    batch_active = true;
                }
                RecoveryEntry::BatchMarker(BatchMarkerKind::Commit) => {
                    if batch_active {
                        for (key, value, op) in pending_batch.drain(..) {
                            deduped.insert(key, (value, op));
                        }
                        batch_active = false;
                    }
                }
            }
        }

        deduped
            .into_iter()
            .map(|(key, (value, op))| (key, value, op))
            .collect()
    }

    fn reset(&self) {
        let mut state = self.state.lock().unwrap();
        reset_locked(&self.config.file_path, &mut state).expect("Failed to reset WAL");
        drop(state);
        self.clear_cached_segment_files();
        self.oldest_live_pos.store(NO_LIVE_POS, Ordering::Release);
        self.total_appended_bytes.store(0, Ordering::Release);
        self.next_lsn.store(0, Ordering::Release);
        self.space_available.notify_all();
    }

    pub(crate) fn recover(&self) -> Vec<(Vec<u8>, StoredValue, OpType)> {
        let entries = self.scan_entries(0);
        self.reset();
        entries
    }

    pub(crate) fn recover_since(&self, min_lsn: u64) -> Vec<(Vec<u8>, StoredValue, OpType)> {
        let entries = self.scan_entries(min_lsn);
        self.reset();
        entries
    }

    pub(crate) fn append<'a>(
        &self,
        log_entry: &impl LogEntryImpl<'a>,
    ) -> (u64, usize, AppendStats) {
        let append_start = std::time::Instant::now();
        let required_bytes = LogHeader::size() + log_entry.log_size();
        assert!(
            required_bytes <= self.segment_file_size,
            "WAL entry ({}) exceeds per-segment limit ({})",
            required_bytes,
            self.segment_file_size
        );

        let mut wait_ns = 0u64;
        let mut wait_max_ns = 0u64;
        let mut wait_loops = 0u64;
        let mut lock_wait_ns = 0u64;
        let mut lock_wait_max_ns = 0u64;
        let mut locked_ns = 0u64;
        let mut reclaim_ns = 0u64;
        let mut rotate_ns = 0u64;
        let mut write_ns = 0u64;

        loop {
            let lock_wait_start = std::time::Instant::now();
            let mut state = self.state.lock().unwrap();
            let lock_wait_elapsed = lock_wait_start.elapsed().as_nanos() as u64;
            lock_wait_ns += lock_wait_elapsed;
            lock_wait_max_ns = lock_wait_max_ns.max(lock_wait_elapsed);
            let locked_start = std::time::Instant::now();
            let mut reclaim_result = ReclaimResult::default();
            let mut request_background_prepare = false;

            let reclaim_start = std::time::Instant::now();
            reclaim_result.merge(self.reclaim_locked(&mut state, false));
            reclaim_ns += reclaim_start.elapsed().as_nanos() as u64;

            if state.active_len + required_bytes > self.segment_file_size {
                let rotate_start = std::time::Instant::now();
                let rotate_result =
                    rotate_locked(&self.config.file_path, &mut state, self.segment_file_size)
                        .expect("Failed to rotate WAL");
                sync_retired_segment(&rotate_result.retired_segment)
                    .expect("Failed to sync retired WAL segment");
                if self.background_file_worker_started.load(Ordering::Acquire) {
                    self.pending_retired_segments
                        .lock()
                        .unwrap()
                        .push_back(rotate_result.retired_segment);
                    self.pending_segment_truncations
                        .lock()
                        .unwrap()
                        .push_back(rotate_result.pending_truncation);
                    self.request_background_file_work();
                } else {
                    drop(rotate_result.retired_segment);
                    truncate_segment_now(&rotate_result.pending_truncation);
                }
                rotate_ns += rotate_start.elapsed().as_nanos() as u64;
                let reclaim_start = std::time::Instant::now();
                reclaim_result.merge(self.reclaim_locked(&mut state, false));
                reclaim_ns += reclaim_start.elapsed().as_nanos() as u64;
            }

            if state.used_bytes + required_bytes > self.append_budget_limit() {
                locked_ns += locked_start.elapsed().as_nanos() as u64;
                let used_before_wait = state.used_bytes;
                drop(state);
                self.finish_reclaim_result(reclaim_result);
                let wait_start = std::time::Instant::now();
                let mut state = self.state.lock().unwrap();
                state = self.space_available.wait(state).unwrap();
                let used_after_wait = state.used_bytes;
                drop(state);
                let wait_elapsed = wait_start.elapsed().as_nanos() as u64;
                wait_ns += wait_elapsed;
                wait_max_ns = wait_max_ns.max(wait_elapsed);
                wait_loops += 1;
                self.maybe_log_stall("append_wait", wait_elapsed, || {
                    format!(
                        "required={}B used_before={:.1}MB used_after={:.1}MB budget={:.1}MB overcommit={:.1}MB loops={}",
                        required_bytes,
                        used_before_wait as f64 / 1_048_576.0,
                        used_after_wait as f64 / 1_048_576.0,
                        self.total_budget as f64 / 1_048_576.0,
                        self.overcommit_budget as f64 / 1_048_576.0,
                        wait_loops
                    )
                });
                continue;
            }

            let write_start = std::time::Instant::now();
            let offset = state.active_len;
            let segment_id = state.active_id;
            let lsn = self.next_lsn.fetch_add(1, Ordering::Relaxed);
            let data_start = offset + LogHeader::size();
            let data_end = offset + required_bytes;
            let data = &mut state.active_mmap[data_start..data_end];
            log_entry.write_to_buffer(data);
            let checksum = {
                use std::hash::Hasher;
                let mut h = rapidhash::fast::RapidHasher::default();
                h.write(data);
                h.finish()
            };
            let header = LogHeader::new(lsn, checksum, required_bytes);
            state.active_mmap[offset..data_start].copy_from_slice(header.as_slice());

            state.active_len += required_bytes;
            state.used_bytes += required_bytes;
            let active_len = state.active_len;
            if let Some(meta) = state.segments.get_mut(&segment_id) {
                meta.len = active_len;
            }
            write_end_sentinel(&mut state.active_mmap, active_len);
            if state.spare_segment.is_none() && active_len >= self.segment_file_size / 2 {
                request_background_prepare = true;
            }
            write_ns += write_start.elapsed().as_nanos() as u64;
            locked_ns += locked_start.elapsed().as_nanos() as u64;
            drop(state);
            self.finish_reclaim_result(reclaim_result);
            if request_background_prepare {
                self.request_background_file_work();
            }

            self.total_appended_bytes
                .fetch_add(required_bytes as u64, Ordering::Relaxed);
            let wal_pos = encode_wal_pos(segment_id, offset);
            if let Some(metrics) = &self.metrics {
                metrics
                    .wal_append_wait_ns
                    .fetch_add(wait_ns, Ordering::Relaxed);
                metrics
                    .wal_append_wait_loops
                    .fetch_add(wait_loops, Ordering::Relaxed);
                update_metric_max(&metrics.wal_append_wait_max_ns, wait_max_ns);
                metrics
                    .wal_append_lock_wait_ns
                    .fetch_add(lock_wait_ns, Ordering::Relaxed);
                update_metric_max(&metrics.wal_append_lock_wait_max_ns, lock_wait_max_ns);
                metrics
                    .wal_append_locked_ns
                    .fetch_add(locked_ns, Ordering::Relaxed);
                metrics
                    .wal_append_reclaim_ns
                    .fetch_add(reclaim_ns, Ordering::Relaxed);
                metrics
                    .wal_append_rotate_ns
                    .fetch_add(rotate_ns, Ordering::Relaxed);
                metrics
                    .wal_append_write_ns
                    .fetch_add(write_ns, Ordering::Relaxed);
                update_metric_max(
                    &metrics.wal_append_max_ns,
                    append_start.elapsed().as_nanos() as u64,
                );
            }
            return (
                lsn,
                wal_pos as usize,
                AppendStats {
                    total_ns: append_start.elapsed().as_nanos() as u64,
                    wait_ns,
                    wait_loops,
                    lock_wait_ns,
                    reclaim_ns,
                    rotate_ns,
                    write_ns,
                    locked_ns,
                },
            );
        }
    }

    pub(crate) fn append_and_wait<'a>(
        &self,
        log_entry: &impl LogEntryImpl<'a>,
        page_offset: u64,
    ) -> u64 {
        let _ = page_offset;
        let (lsn, _wal_pos, _append_stats) = self.append(log_entry);
        lsn
    }

    pub(crate) fn flush(&self) {
        let state = self.state.lock().unwrap();
        state
            .active_mmap
            .flush_async()
            .expect("Failed to flush active WAL segment");
    }

    pub(crate) fn fsync_active(&self) {
        let state = self.state.lock().unwrap();
        state
            .active_mmap
            .flush()
            .expect("Failed to flush active WAL segment");
        state
            .active_file
            .sync_data()
            .expect("Failed to fsync active WAL segment");
    }

    pub(crate) fn fsync(&self) {
        let paths: Vec<PathBuf> = {
            let state = self.state.lock().unwrap();
            state
                .active_mmap
                .flush()
                .expect("Failed to flush active WAL segment");
            state
                .active_file
                .sync_data()
                .expect("Failed to fsync active WAL segment");
            state
                .segments
                .values()
                .filter(|meta| meta.sealed)
                .map(|meta| meta.path.clone())
                .collect()
        };

        for path in paths {
            if let Ok(file) = open_segment_file(&path) {
                file.sync_data().expect("Failed to fsync WAL segment");
            }
        }
    }

    pub(crate) fn stop_background_job(&self) {}

    pub(crate) fn cursor_pos(&self) -> usize {
        self.total_appended_bytes.load(Ordering::Relaxed) as usize
    }

    pub(crate) fn safe_cursor_pos(&self) -> usize {
        self.oldest_live_pos.load(Ordering::Relaxed) as usize
    }

    pub(crate) fn capacity(&self) -> usize {
        self.total_budget
    }

    pub(crate) fn append_limit(&self) -> usize {
        self.append_budget_limit()
    }

    pub(crate) fn used_bytes(&self) -> usize {
        self.state.lock().unwrap().used_bytes
    }

    pub(crate) fn active_len(&self) -> usize {
        self.state.lock().unwrap().active_len
    }

    pub(crate) fn segment_file_size(&self) -> usize {
        self.segment_file_size
    }

    fn checkpoint_pressure_budget(&self) -> usize {
        self.total_budget
            .max(self.segment_file_size.saturating_mul(4))
    }

    pub(crate) fn checkpoint_pressure_start(&self) -> usize {
        self.checkpoint_pressure_budget()
            .saturating_sub(self.segment_file_size)
    }

    pub(crate) fn checkpoint_pressure_severe_start(&self) -> usize {
        self.checkpoint_pressure_budget()
            .saturating_sub((self.segment_file_size / 2).max(1))
    }

    pub(crate) fn checkpoint_pressure_target(&self) -> usize {
        self.checkpoint_pressure_budget()
            .saturating_sub(self.segment_file_size.saturating_mul(3))
    }

    pub(crate) fn needs_checkpoint(&self) -> bool {
        self.used_bytes() > self.checkpoint_pressure_budget() * 3 / 4
    }

    pub(crate) fn current_wal_pos(&self) -> u64 {
        let state = self.state.lock().unwrap();
        encode_wal_pos(state.active_id, state.active_len)
    }

    pub(crate) fn read_write_value_at(
        &self,
        wal_pos: u64,
        key_len: usize,
        out_buffer: &mut [u8],
        durable_value_log: Option<&ValueLog>,
    ) -> std::io::Result<(usize, OpType)> {
        let segment_id = wal_segment_id(wal_pos);
        let offset = wal_offset(wal_pos);

        let (segment_path, segment_len) = {
            let state = self.state.lock().unwrap();
            let meta = state.segments.get(&segment_id).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "WAL segment {} not found for wal_pos {}",
                        segment_id, wal_pos
                    ),
                )
            })?;

            if segment_id == state.active_id {
                return read_value_from_segment_slice(
                    &state.active_mmap,
                    offset,
                    state.active_len,
                    Some(key_len),
                    out_buffer,
                    durable_value_log,
                );
            } else {
                (meta.path.clone(), meta.len)
            }
        };

        let file = self.cached_sealed_segment_file(segment_id, &segment_path)?;
        read_value_from_segment_file(
            &file,
            offset,
            segment_len,
            Some(key_len),
            out_buffer,
            durable_value_log,
        )
    }

    pub(crate) fn read_write_value_by_wal_pos(
        &self,
        wal_pos: u64,
        out_buffer: &mut [u8],
        durable_value_log: Option<&ValueLog>,
    ) -> std::io::Result<(usize, OpType)> {
        let segment_id = wal_segment_id(wal_pos);
        let offset = wal_offset(wal_pos);

        let (segment_path, segment_len) = {
            let state = self.state.lock().unwrap();
            let meta = state.segments.get(&segment_id).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "WAL segment {} not found for wal_pos {}",
                        segment_id, wal_pos
                    ),
                )
            })?;

            if segment_id == state.active_id {
                return read_value_from_segment_slice(
                    &state.active_mmap,
                    offset,
                    state.active_len,
                    None,
                    out_buffer,
                    durable_value_log,
                );
            } else {
                (meta.path.clone(), meta.len)
            }
        };

        let file = self.cached_sealed_segment_file(segment_id, &segment_path)?;
        read_value_from_segment_file(
            &file,
            offset,
            segment_len,
            None,
            out_buffer,
            durable_value_log,
        )
    }

    pub(crate) fn read_write_op_at(
        &self,
        wal_pos: u64,
    ) -> std::io::Result<(Vec<u8>, StoredValue, OpType, u64)> {
        let mut current_pos = wal_pos;

        loop {
            let segment_id = wal_segment_id(current_pos);
            let offset = wal_offset(current_pos);

            let decoded = {
                let state = self.state.lock().unwrap();
                let meta = state.segments.get(&segment_id).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!(
                            "WAL segment {} not found for wal_pos {}",
                            segment_id, current_pos
                        ),
                    )
                })?;

                if segment_id == state.active_id {
                    read_entry_from_segment_slice(
                        &state.active_mmap,
                        segment_id,
                        offset,
                        state.active_len,
                    )
                } else {
                    let file = self.cached_sealed_segment_file(segment_id, &meta.path)?;
                    read_entry_from_segment_file(&file, segment_id, offset, meta.len)
                }
            }?;

            match decoded {
                DecodedWalEntry::Write {
                    key,
                    value,
                    op_type,
                    next_wal_pos,
                } => return Ok((key, value, op_type, next_wal_pos)),
                DecodedWalEntry::BatchMarker { next_wal_pos, .. } => {
                    current_pos = next_wal_pos;
                }
            }
        }
    }

    pub(crate) fn read_page_delta_value_blob_at(
        &self,
        wal_pos: u64,
        value_offset: usize,
        value_len: usize,
        out_buffer: &mut [u8],
    ) -> std::io::Result<usize> {
        let segment_id = wal_segment_id(wal_pos);
        let offset = wal_offset(wal_pos);

        let (segment_path, segment_len) = {
            let state = self.state.lock().unwrap();
            let Some(meta) = state.segments.get(&segment_id) else {
                drop(state);
                let (segment_path, segment_len) =
                    self.grace_segment_meta(segment_id).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            format!(
                                "WAL segment {} not found for wal_pos {}",
                                segment_id, wal_pos
                            ),
                        )
                    })?;
                let file = self.cached_sealed_segment_file(segment_id, &segment_path)?;
                return read_page_delta_value_from_segment_file(
                    &file,
                    offset,
                    segment_len,
                    value_offset,
                    value_len,
                    out_buffer,
                )
                .map_err(|err| {
                    std::io::Error::new(
                        err.kind(),
                        format!(
                            "{} (wal_pos={} segment={} offset={} segment_len={} value_offset={} value_len={} path={})",
                            err,
                            wal_pos,
                            segment_id,
                            offset,
                            segment_len,
                            value_offset,
                            value_len,
                            segment_path.display()
                        ),
                    )
                });
            };

            if segment_id == state.active_id {
                return read_page_delta_value_from_segment_slice(
                    &state.active_mmap,
                    offset,
                    state.active_len,
                    value_offset,
                    value_len,
                    out_buffer,
                )
                .map_err(|err| {
                    std::io::Error::new(
                        err.kind(),
                        format!(
                            "{} (wal_pos={} segment={} offset={} segment_len={} value_offset={} value_len={} active_segment=true)",
                            err,
                            wal_pos,
                            segment_id,
                            offset,
                            state.active_len,
                            value_offset,
                            value_len
                        ),
                    )
                });
            } else {
                (meta.path.clone(), meta.len)
            }
        };

        let file = self.cached_sealed_segment_file(segment_id, &segment_path)?;
        read_page_delta_value_from_segment_file(
            &file,
            offset,
            segment_len,
            value_offset,
            value_len,
            out_buffer,
        )
        .map_err(|err| {
            std::io::Error::new(
                err.kind(),
                format!(
                    "{} (wal_pos={} segment={} offset={} segment_len={} value_offset={} value_len={} path={})",
                    err,
                    wal_pos,
                    segment_id,
                    offset,
                    segment_len,
                    value_offset,
                    value_len,
                    segment_path.display()
                ),
            )
        })
    }

    pub(crate) fn set_oldest_live_pos(&self, pos: Option<u64>) {
        self.update_oldest_live_pos(pos);
        let reclaim_start = std::time::Instant::now();
        self.reclaim();
        let reclaim_ns = reclaim_start.elapsed().as_nanos() as u64;
        self.maybe_log_stall("reclaim", reclaim_ns, || {
            format!(
                "oldest_live_pos={} used={:.1}MB segments={}",
                pos.unwrap_or(NO_LIVE_POS),
                self.used_bytes() as f64 / 1_048_576.0,
                self.segment_count()
            )
        });
    }

    pub(crate) fn update_oldest_live_pos(&self, pos: Option<u64>) {
        self.oldest_live_pos
            .store(pos.unwrap_or(NO_LIVE_POS), Ordering::Release);
    }

    pub(crate) fn advance_safe_cursor(&self, new_safe_pos: usize) {
        self.set_oldest_live_pos(Some(new_safe_pos as u64));
    }

    pub(crate) fn checkpoint(&self, _safe_lsn: u64) {}

    fn reclaim(&self) {
        let mut state = self.state.lock().unwrap();
        let reclaim_result = self.reclaim_locked(&mut state, true);
        drop(state);
        self.finish_reclaim_result(reclaim_result);
    }

    fn reclaim_locked(&self, state: &mut WalState, allow_active_reset: bool) -> ReclaimResult {
        let mut result = ReclaimResult::default();
        let used_before = state.used_bytes;
        let oldest_live = self.oldest_live_pos.load(Ordering::Acquire);
        if oldest_live == NO_LIVE_POS {
            let sealed_ids: Vec<u64> = state
                .segments
                .iter()
                .filter_map(|(id, meta)| meta.sealed.then_some(*id))
                .collect();
            for id in sealed_ids {
                if let Some(meta) = detach_segment_locked(state, id) {
                    result.grace_segments.push((id, meta.path, meta.len));
                }
            }
            let _ = allow_active_reset;
            // Reusing the active segment is only safe if every in-flight WAL
            // reference is already reflected in `oldest_live_pos`. The tree can
            // still hold short-lived local page fragments across foreground
            // eviction, flush, or maintenance handoffs, so resetting `active_len`
            // here can strand otherwise-live wal_pos values inside the reused
            // segment. Keep the active segment append-only and reclaim only
            // sealed segments instead.
            result.freed_space = state.used_bytes < used_before;
            return result;
        }

        let live_segment_id = wal_segment_id(oldest_live);
        let reclaim_before_segment = live_segment_id.saturating_sub(RECLAIM_SEGMENT_GRACE);
        let reclaimable: Vec<u64> = state
            .segments
            .iter()
            .filter_map(|(id, meta)| (*id < reclaim_before_segment && meta.sealed).then_some(*id))
            .collect();
        for id in reclaimable {
            if let Some(meta) = detach_segment_locked(state, id) {
                result.grace_segments.push((id, meta.path, meta.len));
            }
        }
        result.freed_space = state.used_bytes < used_before;
        result
    }

    fn finish_reclaim_result(&self, reclaim_result: ReclaimResult) {
        if !reclaim_result.grace_segments.is_empty() {
            let delete_after =
                std::time::Instant::now() + std::time::Duration::from_millis(RECLAIM_READ_GRACE_MS);
            let mut grace = self.reclaimed_segment_grace.lock().unwrap();
            for (segment_id, path, len) in reclaim_result.grace_segments {
                grace.insert(
                    segment_id,
                    ReclaimedSegmentGrace {
                        path,
                        len,
                        delete_after,
                    },
                );
            }
        }
        let mut deleted_segments = reclaim_result.deleted_segments;
        deleted_segments.extend(self.reap_expired_grace_segments());
        let deleted_count = deleted_segments.len();
        let unlink_start = std::time::Instant::now();
        if reclaim_result.freed_space {
            self.space_available.notify_all();
        }
        for (segment_id, path) in deleted_segments {
            self.remove_cached_segment_file(segment_id);
            let _ = std::fs::remove_file(path);
        }
        let unlink_ns = unlink_start.elapsed().as_nanos() as u64;
        self.maybe_log_stall("unlink", unlink_ns, || {
            format!(
                "deleted_segments={} used={:.1}MB segments={}",
                deleted_count,
                self.used_bytes() as f64 / 1_048_576.0,
                self.segment_count()
            )
        });
    }

    fn cached_sealed_segment_file(
        &self,
        segment_id: u64,
        path: &Path,
    ) -> std::io::Result<Arc<std::fs::File>> {
        if let Some(file) = self.sealed_segment_files.lock().unwrap().get(segment_id) {
            return Ok(file);
        }

        let opened = Arc::new(std::fs::OpenOptions::new().read(true).open(path)?);
        let mut cache = self.sealed_segment_files.lock().unwrap();
        Ok(cache.insert(segment_id, opened))
    }

    fn remove_cached_segment_file(&self, segment_id: u64) {
        self.sealed_segment_files.lock().unwrap().remove(segment_id);
    }

    fn clear_cached_segment_files(&self) {
        self.sealed_segment_files.lock().unwrap().clear();
    }

    #[cfg(test)]
    fn cached_segment_file_count(&self) -> usize {
        self.sealed_segment_files.lock().unwrap().len()
    }

    fn grace_segment_meta(&self, segment_id: u64) -> Option<(PathBuf, usize)> {
        self.reclaimed_segment_grace
            .lock()
            .unwrap()
            .get(&segment_id)
            .map(|meta| (meta.path.clone(), meta.len))
    }

    fn reap_expired_grace_segments(&self) -> Vec<(u64, PathBuf)> {
        let now = std::time::Instant::now();
        let mut grace = self.reclaimed_segment_grace.lock().unwrap();
        let expired_ids: Vec<u64> = grace
            .iter()
            .filter_map(|(&segment_id, meta)| (meta.delete_after <= now).then_some(segment_id))
            .collect();
        expired_ids
            .into_iter()
            .filter_map(|segment_id| {
                grace
                    .remove(&segment_id)
                    .map(|meta| (segment_id, meta.path))
            })
            .collect()
    }

    fn append_budget_limit(&self) -> usize {
        if self.allow_unbounded_growth {
            return usize::MAX;
        }
        self.total_budget.saturating_add(self.overcommit_budget)
    }

    pub(crate) fn maybe_prepare_spare_segment(&self, min_active_bytes: usize) {
        let next_id = {
            let state = self.state.lock().unwrap();
            if state.active_len < min_active_bytes || state.spare_segment.is_some() {
                return;
            }
            state.active_id.saturating_add(1)
        };

        let path = segment_path(&self.config.file_path, next_id);
        let prepared =
            create_mapped_segment(&path, self.segment_file_size).map(|(file, mut mmap)| {
                write_end_sentinel(&mut mmap, 0);
                PreparedSegment {
                    id: next_id,
                    path,
                    file,
                    mmap,
                }
            });

        let Ok(prepared) = prepared else {
            return;
        };

        let mut state = self.state.lock().unwrap();
        if state.active_id.saturating_add(1) == prepared.id
            && state.spare_segment.is_none()
            && !state.segments.contains_key(&prepared.id)
        {
            state.spare_segment = Some(prepared);
            return;
        }
        drop(state);
        let _ = std::fs::remove_file(prepared.path);
    }

    pub(crate) fn ensure_background_file_worker(self: &Arc<Self>) {
        if self
            .background_file_worker_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let weak = Arc::downgrade(self);
        let thread = std::thread::Builder::new()
            .name("bf-tree-wal-worker".to_string())
            .spawn(move || loop {
                let Some(wal) = weak.upgrade() else {
                    break;
                };

                if wal
                    .background_file_worker_requested
                    .swap(false, Ordering::AcqRel)
                {
                    wal.process_pending_retired_segments(1);
                    wal.process_pending_segment_truncations(1);
                    wal.maybe_prepare_spare_segment(0);
                    continue;
                }

                drop(wal);
                std::thread::park_timeout(std::time::Duration::from_millis(50));
            })
            .expect("Failed to spawn WAL background file worker");

        *self.background_file_worker_thread.lock().unwrap() = Some(thread.thread().clone());
    }

    pub(crate) fn request_background_file_work(&self) {
        if !self.background_file_worker_started.load(Ordering::Acquire) {
            return;
        }
        self.background_file_worker_requested
            .store(true, Ordering::Release);
        if let Some(thread) = self.background_file_worker_thread.lock().unwrap().as_ref() {
            thread.unpark();
        }
    }

    pub(crate) fn process_pending_segment_truncations(&self, max_count: usize) {
        if max_count == 0 {
            return;
        }

        let mut pending = Vec::new();
        {
            let mut queue = self.pending_segment_truncations.lock().unwrap();
            for _ in 0..max_count {
                let Some(item) = queue.pop_front() else {
                    break;
                };
                pending.push(item);
            }
        }

        for truncation in pending {
            let start = std::time::Instant::now();
            let result = std::fs::OpenOptions::new()
                .write(true)
                .open(&truncation.path)
                .and_then(|file| file.set_len(truncation.len as u64));
            let elapsed = start.elapsed().as_nanos() as u64;
            self.maybe_log_stall("truncate", elapsed, || {
                format!(
                    "segment={} len={:.1}MB path={}",
                    truncation.segment_id,
                    truncation.len as f64 / 1_048_576.0,
                    truncation.path.display()
                )
            });
            if let Err(err) = result {
                if err.kind() != std::io::ErrorKind::NotFound {
                    eprintln!(
                        "bf-tree stall: wal truncate error segment={} path={} err={}",
                        truncation.segment_id,
                        truncation.path.display(),
                        err
                    );
                }
            }
        }
    }

    pub(crate) fn process_pending_retired_segments(&self, max_count: usize) {
        if max_count == 0 {
            return;
        }

        let mut pending = Vec::new();
        {
            let mut queue = self.pending_retired_segments.lock().unwrap();
            for _ in 0..max_count {
                let Some(item) = queue.pop_front() else {
                    break;
                };
                pending.push(item);
            }
        }

        for retired in pending {
            let start = std::time::Instant::now();
            let segment_id = retired.segment_id;
            let mapped_len = retired.mmap.len();
            let _ = retired.file.metadata();
            drop(retired);
            let elapsed = start.elapsed().as_nanos() as u64;
            self.maybe_log_stall("retire_segment", elapsed, || {
                format!(
                    "segment={} mapped_len={:.1}MB",
                    segment_id,
                    mapped_len as f64 / 1_048_576.0
                )
            });
        }
    }

    pub(crate) fn segment_count(&self) -> usize {
        self.state.lock().unwrap().segments.len()
    }
}
fn truncate_segment_now(truncation: &PendingSegmentTruncation) {
    let _ = std::fs::OpenOptions::new()
        .write(true)
        .open(&truncation.path)
        .and_then(|file| file.set_len(truncation.len as u64));
}

fn sync_retired_segment(retired: &PendingRetiredSegment) -> std::io::Result<()> {
    retired.mmap.flush()?;
    retired.file.sync_data()
}

fn compute_segment_file_size(total_budget: usize) -> usize {
    if total_budget <= MIN_SEGMENT_FILE_SIZE {
        return total_budget;
    }

    let target = (total_budget / 32)
        .max(MIN_SEGMENT_FILE_SIZE)
        .min(MAX_SEGMENT_FILE_SIZE);
    target.min(total_budget)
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

fn encode_wal_pos(segment_id: u64, offset: usize) -> u64 {
    debug_assert!(segment_id > 0);
    debug_assert!(offset <= u32::MAX as usize);
    (segment_id << 32) | offset as u64
}

pub(crate) fn wal_segment_id(pos: u64) -> u64 {
    pos >> 32
}

fn wal_offset(pos: u64) -> usize {
    (pos & u32::MAX as u64) as usize
}

pub(crate) fn wal_pos_is_at_least_bytes_behind(
    head: u64,
    candidate: u64,
    min_distance_bytes: u64,
    segment_file_size: usize,
) -> bool {
    if min_distance_bytes == 0 {
        return true;
    }
    let segment_file_size = segment_file_size.max(1) as u64;
    let head_segment = wal_segment_id(head);
    let candidate_segment = wal_segment_id(candidate);
    if candidate_segment > head_segment {
        return false;
    }

    let head_offset = wal_offset(head) as u64;
    let candidate_offset = wal_offset(candidate) as u64;
    let distance = if head_segment == candidate_segment {
        head_offset.saturating_sub(candidate_offset)
    } else {
        head_offset
            .saturating_add(
                head_segment
                    .saturating_sub(candidate_segment)
                    .saturating_sub(1)
                    .saturating_mul(segment_file_size),
            )
            .saturating_add(segment_file_size.saturating_sub(candidate_offset))
    };
    distance >= min_distance_bytes
}

fn read_value_from_segment_slice(
    segment_data: &[u8],
    offset: usize,
    segment_len: usize,
    key_len: Option<usize>,
    out_buffer: &mut [u8],
    durable_value_log: Option<&ValueLog>,
) -> std::io::Result<(usize, OpType)> {
    if offset + LogHeader::size() > segment_len || offset + LogHeader::size() > segment_data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL read past segment end",
        ));
    }

    let header = LogHeader::from_slice(&segment_data[offset..]);
    if header.log_len < LogHeader::size() || offset + header.log_len > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL log header",
        ));
    }

    let data_start = offset + LogHeader::size();
    let data_end = offset + header.log_len;
    if data_end > segment_data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL read entry truncated in memory map",
        ));
    }

    read_value_from_data(
        &segment_data[data_start..data_end],
        key_len,
        out_buffer,
        durable_value_log,
    )
}

fn read_value_from_segment_file(
    file: &std::fs::File,
    offset: usize,
    segment_len: usize,
    key_len: Option<usize>,
    out_buffer: &mut [u8],
    durable_value_log: Option<&ValueLog>,
) -> std::io::Result<(usize, OpType)> {
    if offset + LogHeader::size() > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL read past sealed segment end",
        ));
    }

    let mut header_bytes = [0u8; LogHeader::size()];
    read_exact_at(file, offset as u64, &mut header_bytes)?;
    let header = LogHeader::from_slice(&header_bytes);
    if header.log_len < LogHeader::size() || offset + header.log_len > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL log header",
        ));
    }

    let mut prefix = [0u8; 6];
    read_exact_at(file, (offset + LogHeader::size()) as u64, &mut prefix)?;
    let stored_key_len = u16::from_le_bytes(prefix[0..2].try_into().unwrap()) as usize;
    let value_len = u16::from_le_bytes(prefix[2..4].try_into().unwrap()) as usize;
    let op_type = decode_op_type(prefix[4])?;
    let flags = prefix[5];

    if let Some(key_len) = key_len {
        if stored_key_len != key_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "WAL point-overlay key length mismatch: expected {}, found {}",
                    key_len, stored_key_len
                ),
            ));
        }
    }
    if 6 + stored_key_len + value_len != header.log_len - LogHeader::size() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL write entry layout",
        ));
    }
    let value_offset = offset + LogHeader::size() + 6 + stored_key_len;
    let mut stored_value = vec![0u8; value_len];
    read_exact_at(file, value_offset as u64, &mut stored_value)?;
    read_stored_wal_value(flags, &stored_value, op_type, out_buffer, durable_value_log)
}

enum DecodedWalEntry {
    Write {
        key: Vec<u8>,
        value: StoredValue,
        op_type: OpType,
        next_wal_pos: u64,
    },
    BatchMarker {
        next_wal_pos: u64,
    },
}

fn read_entry_from_segment_slice(
    segment_data: &[u8],
    segment_id: u64,
    offset: usize,
    segment_len: usize,
) -> std::io::Result<DecodedWalEntry> {
    if offset + LogHeader::size() > segment_len || offset + LogHeader::size() > segment_data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL read past segment end",
        ));
    }

    let header = LogHeader::from_slice(&segment_data[offset..]);
    if header.log_len < LogHeader::size() || offset + header.log_len > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL log header",
        ));
    }

    let data_start = offset + LogHeader::size();
    let data_end = offset + header.log_len;
    if data_end > segment_data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL read entry truncated in memory map",
        ));
    }

    read_entry_from_data(segment_id, offset, &segment_data[data_start..data_end])
}

fn read_entry_from_segment_file(
    file: &std::fs::File,
    segment_id: u64,
    offset: usize,
    segment_len: usize,
) -> std::io::Result<DecodedWalEntry> {
    if offset + LogHeader::size() > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL read past sealed segment end",
        ));
    }

    let mut header_bytes = [0u8; LogHeader::size()];
    read_exact_at(file, offset as u64, &mut header_bytes)?;
    let header = LogHeader::from_slice(&header_bytes);
    if header.log_len < LogHeader::size() || offset + header.log_len > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL log header",
        ));
    }

    let data_len = header.log_len - LogHeader::size();
    let mut data = vec![0u8; data_len];
    read_exact_at(file, (offset + LogHeader::size()) as u64, &mut data)?;
    read_entry_from_data(segment_id, offset, &data)
}

fn read_value_from_data(
    data: &[u8],
    key_len: Option<usize>,
    out_buffer: &mut [u8],
    durable_value_log: Option<&ValueLog>,
) -> std::io::Result<(usize, OpType)> {
    if data.len() < 6 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "WAL write entry too short",
        ));
    }

    let stored_key_len = u16::from_le_bytes(data[0..2].try_into().unwrap()) as usize;
    let value_len = u16::from_le_bytes(data[2..4].try_into().unwrap()) as usize;
    let op_type = decode_op_type(data[4])?;
    let flags = data[5];

    if let Some(key_len) = key_len {
        if stored_key_len != key_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "WAL point-overlay key length mismatch: expected {}, found {}",
                    key_len, stored_key_len
                ),
            ));
        }
    }
    if 6 + stored_key_len + value_len != data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL write entry layout",
        ));
    }
    let value_start = 6 + stored_key_len;
    let value_end = value_start + value_len;
    read_stored_wal_value(
        flags,
        &data[value_start..value_end],
        op_type,
        out_buffer,
        durable_value_log,
    )
}

fn read_exact_at(file: &std::fs::File, mut offset: u64, mut out: &mut [u8]) -> std::io::Result<()> {
    while !out.is_empty() {
        #[cfg(unix)]
        let read = file.read_at(out, offset)?;
        #[cfg(windows)]
        let read = file.seek_read(out, offset)?;
        #[cfg(not(any(unix, windows)))]
        let read = {
            let mut cloned = file.try_clone()?;
            cloned.seek(SeekFrom::Start(offset))?;
            cloned.read(out)?
        };

        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short WAL segment read",
            ));
        }

        offset = offset.saturating_add(read as u64);
        let (_, rest) = out.split_at_mut(read);
        out = rest;
    }
    Ok(())
}

fn read_entry_from_data(
    segment_id: u64,
    offset: usize,
    data: &[u8],
) -> std::io::Result<DecodedWalEntry> {
    let next_wal_pos = encode_wal_pos(segment_id, offset + LogHeader::size() + data.len());

    if parse_batch_marker(data).is_some() {
        return Ok(DecodedWalEntry::BatchMarker { next_wal_pos });
    }

    if data.len() < 6 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "WAL write entry too short",
        ));
    }

    let key_len = u16::from_le_bytes(data[0..2].try_into().unwrap()) as usize;
    let value_len = u16::from_le_bytes(data[2..4].try_into().unwrap()) as usize;
    let op_type = decode_op_type(data[4])?;
    let flags = data[5];

    if 6 + key_len + value_len != data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid WAL write entry layout",
        ));
    }

    let key_start = 6;
    let key_end = key_start + key_len;
    let value_end = key_end + value_len;
    let key = data[key_start..key_end].to_vec();
    let value = decode_stored_wal_value(flags, &data[key_end..value_end])?;
    Ok(DecodedWalEntry::Write {
        key,
        value,
        op_type,
        next_wal_pos,
    })
}

fn decode_stored_wal_value(flags: u8, data: &[u8]) -> std::io::Result<StoredValue> {
    if (flags & 0x01) != 0 {
        let value_ref = DurableValueRef::decode(data).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid durable value ref in WAL entry",
            )
        })?;
        Ok(StoredValue::DurableRef(value_ref))
    } else {
        Ok(StoredValue::Inline(data.to_vec()))
    }
}

fn read_stored_wal_value(
    flags: u8,
    data: &[u8],
    op_type: OpType,
    out_buffer: &mut [u8],
    durable_value_log: Option<&ValueLog>,
) -> std::io::Result<(usize, OpType)> {
    let stored_value = decode_stored_wal_value(flags, data)?;
    match stored_value {
        StoredValue::Inline(value) => {
            if out_buffer.len() < value.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "output buffer too small for WAL value",
                ));
            }
            out_buffer[..value.len()].copy_from_slice(&value);
            Ok((value.len(), op_type))
        }
        StoredValue::DurableRef(value_ref) => {
            let value_log = durable_value_log.ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "durable value log required for WAL ref read",
                )
            })?;
            let len = value_log.read_value_ref(value_ref, out_buffer)?;
            Ok((len, op_type))
        }
    }
}

fn read_page_delta_value_from_segment_slice(
    segment_data: &[u8],
    offset: usize,
    segment_len: usize,
    value_offset: usize,
    value_len: usize,
    out_buffer: &mut [u8],
) -> std::io::Result<usize> {
    if offset + LogHeader::size() + PAGE_DELTA_VALUE_BLOB_HEADER_LEN > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL page-delta blob extends past segment end",
        ));
    }

    let data_start = offset + LogHeader::size();
    let header = &segment_data[data_start..data_start + PAGE_DELTA_VALUE_BLOB_HEADER_LEN];
    let key_len = u16::from_le_bytes(header[0..2].try_into().unwrap());
    let value_len_field = u16::from_le_bytes(header[2..4].try_into().unwrap());
    let tag = header[4];
    let blob_len = u32::from_le_bytes(header[5..9].try_into().unwrap()) as usize;

    if key_len != 0 || value_len_field != 0 || tag != PAGE_DELTA_VALUE_BLOB_TAG {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "WAL entry is not a page-delta value blob",
        ));
    }

    let blob_start = data_start + PAGE_DELTA_VALUE_BLOB_HEADER_LEN;
    let blob_end = blob_start + blob_len;
    if blob_end > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL page-delta blob payload extends past segment end",
        ));
    }
    if value_offset + value_len > blob_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "WAL page-delta blob read exceeds payload length",
        ));
    }
    if out_buffer.len() < value_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "output buffer too small for page-delta blob value",
        ));
    }

    let value_start = blob_start + value_offset;
    let value_end = value_start + value_len;
    out_buffer[..value_len].copy_from_slice(&segment_data[value_start..value_end]);
    Ok(value_len)
}

fn read_page_delta_value_from_segment_file(
    file: &std::fs::File,
    offset: usize,
    segment_len: usize,
    value_offset: usize,
    value_len: usize,
    out_buffer: &mut [u8],
) -> std::io::Result<usize> {
    if offset + LogHeader::size() + PAGE_DELTA_VALUE_BLOB_HEADER_LEN > segment_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "WAL page-delta blob extends past segment end",
        ));
    }

    let mut header = [0u8; PAGE_DELTA_VALUE_BLOB_HEADER_LEN];
    read_exact_at(file, (offset + LogHeader::size()) as u64, &mut header)?;

    let key_len = u16::from_le_bytes(header[0..2].try_into().unwrap());
    let value_len_field = u16::from_le_bytes(header[2..4].try_into().unwrap());
    let tag = header[4];
    let blob_len = u32::from_le_bytes(header[5..9].try_into().unwrap()) as usize;

    if key_len != 0 || value_len_field != 0 || tag != PAGE_DELTA_VALUE_BLOB_TAG {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "WAL entry is not a page-delta value blob",
        ));
    }
    if value_offset + value_len > blob_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "WAL page-delta blob read exceeds payload length",
        ));
    }
    if out_buffer.len() < value_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "output buffer too small for page-delta blob value",
        ));
    }

    read_exact_at(
        file,
        (offset + LogHeader::size() + PAGE_DELTA_VALUE_BLOB_HEADER_LEN + value_offset) as u64,
        &mut out_buffer[..value_len],
    )?;
    Ok(value_len)
}

fn decode_op_type(value: u8) -> std::io::Result<OpType> {
    match value {
        0 => Ok(OpType::Insert),
        1 => Ok(OpType::Delete),
        2 => Ok(OpType::Cache),
        3 => Ok(OpType::Phantom),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unknown WAL op type {}", value),
        )),
    }
}

fn segment_file_name(id: u64) -> OsString {
    OsString::from(format!("seg.{:020}", id))
}

fn segment_path(root: &Path, id: u64) -> PathBuf {
    root.join(segment_file_name(id))
}

fn list_segment_ids(root: &Path) -> Vec<u64> {
    if !root.is_dir() {
        return Vec::new();
    }

    let prefix = "seg.";
    let mut ids = Vec::new();
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(id_part) = name.strip_prefix(&prefix) {
                if let Ok(id) = id_part.parse::<u64>() {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids
}

fn list_segment_paths(anchor: &Path) -> Vec<PathBuf> {
    list_segment_ids(anchor)
        .into_iter()
        .map(|id| segment_path(anchor, id))
        .collect()
}

fn legacy_segment_file_name(anchor: &Path, id: u64) -> OsString {
    let name = anchor
        .file_name()
        .expect("WAL anchor path must have a file name")
        .to_string_lossy();
    OsString::from(format!("{}.seg.{:020}", name, id))
}

fn legacy_segment_path(anchor: &Path, id: u64) -> PathBuf {
    anchor
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(legacy_segment_file_name(anchor, id))
}

fn list_legacy_segment_ids(anchor: &Path) -> Vec<u64> {
    let Some(file_name) = anchor.file_name() else {
        return Vec::new();
    };
    let prefix = format!("{}.seg.", file_name.to_string_lossy());
    let mut ids = Vec::new();
    if let Ok(entries) = std::fs::read_dir(anchor.parent().unwrap_or_else(|| Path::new("."))) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(id_part) = name.strip_prefix(&prefix) {
                if let Ok(id) = id_part.parse::<u64>() {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids
}

fn migrate_legacy_anchor(anchor: &Path) -> std::io::Result<()> {
    let legacy_ids = list_legacy_segment_ids(anchor);
    let anchor_len = anchor.metadata().map(|m| m.len()).unwrap_or(0);
    let legacy_backup = anchor.with_file_name(format!(
        "{}.legacy",
        anchor
            .file_name()
            .expect("WAL anchor path must have a file name")
            .to_string_lossy()
    ));

    if anchor_len > 0 && legacy_ids.is_empty() {
        let _ = std::fs::remove_file(&legacy_backup);
        std::fs::rename(anchor, &legacy_backup)?;
        std::fs::create_dir_all(anchor)?;
        return Ok(());
    }

    std::fs::remove_file(anchor)?;
    std::fs::create_dir_all(anchor)?;

    for id in legacy_ids {
        let old_path = legacy_segment_path(anchor, id);
        let new_path = segment_path(anchor, id);
        std::fs::rename(old_path, new_path)?;
    }

    Ok(())
}

fn prepare_wal_dir(anchor: &Path) {
    if let Some(parent) = anchor.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    if anchor.is_dir() {
        return;
    }

    if anchor.exists() {
        if anchor.is_file() {
            migrate_legacy_anchor(anchor).expect("Failed to migrate WAL anchor to directory");
            return;
        }
    }

    std::fs::create_dir_all(anchor).expect("Failed to create WAL directory");
}

fn open_segment_file(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

fn create_mapped_segment(
    path: &Path,
    segment_file_size: usize,
) -> std::io::Result<(std::fs::File, MmapMut)> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.set_len(segment_file_size as u64)?;
    let mmap = unsafe {
        memmap2::MmapOptions::new()
            .len(segment_file_size)
            .map_mut(&file)?
    };
    Ok((file, mmap))
}

fn map_existing_segment(
    file: &std::fs::File,
    segment_file_size: usize,
) -> std::io::Result<MmapMut> {
    file.set_len(segment_file_size as u64)?;
    unsafe {
        memmap2::MmapOptions::new()
            .len(segment_file_size)
            .map_mut(file)
    }
}

fn write_end_sentinel(mmap: &mut MmapMut, active_len: usize) {
    let end = (active_len + LogHeader::size()).min(mmap.len());
    mmap[active_len..end].fill(0);
}

fn scan_segment_len(file: &mut std::fs::File, max_log_len: usize) -> usize {
    let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let scan_len = file_len.min(max_log_len);
    let mut offset = 0usize;

    while offset + LogHeader::size() <= scan_len {
        let mut header_bytes = [0u8; LogHeader::size()];
        if file.seek(SeekFrom::Start(offset as u64)).is_err()
            || file.read_exact(&mut header_bytes).is_err()
        {
            break;
        }

        let header = LogHeader::from_slice(&header_bytes);
        if header.log_len == 0
            || header.log_len < LogHeader::size()
            || header.log_len > max_log_len
            || offset + header.log_len > scan_len
        {
            break;
        }

        let data_len = header.log_len - LogHeader::size();
        let mut data = vec![0u8; data_len];
        if file.read_exact(&mut data).is_err() {
            break;
        }

        let computed = {
            use std::hash::Hasher;
            let mut h = rapidhash::fast::RapidHasher::default();
            h.write(&data);
            h.finish()
        };
        if computed != header.checksum {
            break;
        }

        offset += header.log_len;
    }

    offset
}

fn create_fresh_state(anchor: &Path, segment_file_size: usize) -> std::io::Result<WalState> {
    let active_id = 1;
    let active_path = segment_path(anchor, active_id);
    let (active_file, mut active_mmap) = create_mapped_segment(&active_path, segment_file_size)?;
    write_end_sentinel(&mut active_mmap, 0);
    let mut segments = BTreeMap::new();
    segments.insert(
        active_id,
        WalSegmentMeta {
            path: active_path,
            len: 0,
            sealed: false,
        },
    );
    Ok(WalState {
        active_id,
        active_file,
        active_mmap,
        active_len: 0,
        used_bytes: 0,
        segments,
        spare_segment: None,
    })
}

fn load_state(anchor: &Path, segment_file_size: usize) -> Option<WalState> {
    let ids = list_segment_ids(anchor);
    if ids.is_empty() {
        return None;
    }

    let mut segments = BTreeMap::new();
    let mut used_bytes = 0usize;
    let active_id = *ids.last().unwrap();
    let active_path = segment_path(anchor, active_id);
    let active_file = open_segment_file(&active_path).ok()?;
    let active_mmap = map_existing_segment(&active_file, segment_file_size).ok()?;
    let mut active_scan = active_file.try_clone().ok()?;
    let active_len = scan_segment_len(&mut active_scan, segment_file_size);

    for id in ids {
        let path = segment_path(anchor, id);
        let len = if id == active_id {
            active_len
        } else {
            let mut file = open_segment_file(&path).ok()?;
            scan_segment_len(&mut file, segment_file_size)
        };
        used_bytes += len;
        segments.insert(
            id,
            WalSegmentMeta {
                path,
                len,
                sealed: id != active_id,
            },
        );
    }

    Some(WalState {
        active_id,
        active_file,
        active_mmap,
        active_len,
        used_bytes,
        segments,
        spare_segment: None,
    })
}

fn rotate_locked(
    anchor: &Path,
    state: &mut WalState,
    segment_file_size: usize,
) -> std::io::Result<RotateResult> {
    if let Some(meta) = state.segments.get_mut(&state.active_id) {
        meta.sealed = true;
        meta.len = state.active_len;
    }

    let next_id = state.active_id + 1;
    let (next_path, next_file, next_mmap) = if let Some(prepared) = state.spare_segment.take() {
        if prepared.id == next_id {
            (prepared.path, prepared.file, prepared.mmap)
        } else {
            let _ = std::fs::remove_file(&prepared.path);
            let path = segment_path(anchor, next_id);
            let (file, mut mmap) = create_mapped_segment(&path, segment_file_size)?;
            write_end_sentinel(&mut mmap, 0);
            (path, file, mmap)
        }
    } else {
        let path = segment_path(anchor, next_id);
        let (file, mut mmap) = create_mapped_segment(&path, segment_file_size)?;
        write_end_sentinel(&mut mmap, 0);
        (path, file, mmap)
    };
    let old_len = state.active_len;
    let old_id = state.active_id;
    let old_path = state
        .segments
        .get(&old_id)
        .map(|meta| meta.path.clone())
        .expect("active WAL segment missing from segment map");
    let old_file = std::mem::replace(&mut state.active_file, next_file);
    let old_mmap = std::mem::replace(&mut state.active_mmap, next_mmap);
    state.active_id = next_id;
    state.active_len = 0;
    state.segments.insert(
        next_id,
        WalSegmentMeta {
            path: next_path,
            len: 0,
            sealed: false,
        },
    );
    Ok(RotateResult {
        pending_truncation: PendingSegmentTruncation {
            segment_id: old_id,
            path: old_path,
            len: old_len,
        },
        retired_segment: PendingRetiredSegment {
            segment_id: old_id,
            file: old_file,
            mmap: old_mmap,
        },
    })
}

fn detach_segment_locked(state: &mut WalState, id: u64) -> Option<WalSegmentMeta> {
    if id == state.active_id {
        return None;
    }
    let meta = state.segments.remove(&id)?;
    state.used_bytes = state.used_bytes.saturating_sub(meta.len);
    Some(meta)
}

fn reset_locked(anchor: &Path, state: &mut WalState) -> std::io::Result<()> {
    let ids: Vec<u64> = state.segments.keys().copied().collect();
    for id in ids {
        if let Some(meta) = state.segments.remove(&id) {
            let _ = std::fs::remove_file(meta.path);
        }
    }
    if let Some(prepared) = state.spare_segment.take() {
        let _ = std::fs::remove_file(prepared.path);
    }

    let fresh = create_fresh_state(anchor, state.active_mmap.len())?;
    *state = fresh;
    Ok(())
}

pub struct WalReader {
    paths: Vec<PathBuf>,
    segment_size: usize,
}

impl WalReader {
    pub fn new(path: impl AsRef<Path>, segment_size: usize) -> Self {
        WalReader {
            paths: list_segment_paths(path.as_ref()),
            segment_size,
        }
    }

    pub fn segment_iter(&self) -> WalSegmentIter<'_> {
        WalSegmentIter {
            reader: self,
            idx: 0,
        }
    }
}

pub struct WalSegmentIter<'a> {
    reader: &'a WalReader,
    idx: usize,
}

impl Iterator for WalSegmentIter<'_> {
    type Item = WalSegment;

    fn next(&mut self) -> Option<Self::Item> {
        let path = self.reader.paths.get(self.idx)?.clone();
        self.idx += 1;
        let data = std::fs::read(path).ok()?;
        let _ = self.reader.segment_size;
        Some(WalSegment { data })
    }
}

pub struct WalSegment {
    data: Vec<u8>,
}

impl WalSegment {
    pub fn entry_iter(&self) -> WalEntryIter<'_> {
        WalEntryIter {
            segment: self,
            cur_offset: 0,
        }
    }
}

pub struct WalEntryIter<'a> {
    segment: &'a WalSegment,
    cur_offset: u64,
}

impl<'a> Iterator for WalEntryIter<'a> {
    type Item = (LogHeader, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if (self.cur_offset as usize + LogHeader::size()) > self.segment.data.len() {
            return None;
        }

        let header = LogHeader::from_slice(&self.segment.data[self.cur_offset as usize..]);
        if header.log_len == 0
            || header.log_len < LogHeader::size()
            || self.cur_offset as usize + header.log_len > self.segment.data.len()
        {
            return None;
        }

        let data_start = self.cur_offset as usize + LogHeader::size();
        let data_end = data_start + header.log_len - LogHeader::size();
        let data = &self.segment.data[data_start..data_end];
        self.cur_offset += header.log_len as u64;
        Some((header, data))
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct LogHeader {
    pub log_len: usize,
    pub lsn: u64,
    pub checksum: u64,
}

impl LogHeader {
    fn new(lsn: u64, checksum: u64, log_len: usize) -> Self {
        LogHeader {
            log_len,
            lsn,
            checksum,
        }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self as *const _ as *const u8, std::mem::size_of::<Self>())
        }
    }

    fn from_slice(buffer: &[u8]) -> Self {
        let log_len = usize::from_le_bytes(buffer[0..8].try_into().unwrap());
        let lsn = u64::from_le_bytes(buffer[8..16].try_into().unwrap());
        let checksum = u64::from_le_bytes(buffer[16..24].try_into().unwrap());
        Self::new(lsn, checksum, log_len)
    }

    const fn size() -> usize {
        std::mem::size_of::<Self>()
    }
}

const _: () = assert!(LogHeader::size() == 24);

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::Path;
    use std::time::Duration;

    use crate::utils;
    use crate::{nodes::leaf_node::OpType, value_log::StoredValue, wal::operations::WriteOp};

    use super::*;

    struct TestLogEntry {
        val: usize,
    }

    impl TestLogEntry {
        fn new(val: usize) -> Self {
            TestLogEntry { val }
        }
    }

    impl LogEntryImpl<'_> for TestLogEntry {
        fn log_size(&self) -> usize {
            8
        }

        fn write_to_buffer(&self, buffer: &mut [u8]) {
            buffer.copy_from_slice(&self.val.to_le_bytes());
        }

        fn read_from_buffer(buffer: &[u8]) -> Self {
            let val = usize::from_le_bytes(buffer.try_into().unwrap());
            TestLogEntry { val }
        }
    }

    fn test_wal_config(path: &Path, segment_size: usize) -> Arc<WalConfig> {
        let mut wal_config = WalConfig::new(path);
        wal_config.segment_size(segment_size);
        wal_config.flush_interval(Duration::from_micros(1));
        Arc::new(wal_config)
    }

    fn make_test_wal(name: &str, segment_size: usize) -> Arc<WriteAheadLog> {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join(name);
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        WriteAheadLog::new(test_wal_config(&tmp_file, segment_size), None)
    }

    fn reopen_test_wal(path: &Path, segment_size: usize) -> Arc<WriteAheadLog> {
        WriteAheadLog::new(test_wal_config(path, segment_size), None)
    }

    #[test]
    fn simple_wal() {
        let log_entry_cnt = 4096;
        let entry_size = TestLogEntry::new(0).log_size() + LogHeader::size();
        let capacity = log_entry_cnt * entry_size + 1024;
        let wal = make_test_wal("wal_simple_test.log", capacity);
        let tmp_file = wal.config.file_path.clone();

        for i in 0..log_entry_cnt {
            let log = TestLogEntry::new(i);
            let (lsn, _wal_pos, _append_stats) = wal.append(&log);
            assert_eq!(lsn, i as u64);
        }

        wal.fsync();
        drop(wal);

        let reader = WalReader::new(&tmp_file, capacity);
        let mut cnt = 0;
        for segment in reader.segment_iter() {
            for (header, data) in segment.entry_iter() {
                let val = TestLogEntry::read_from_buffer(data);
                assert_eq!(header.log_len, entry_size);
                assert_eq!(header.lsn, cnt as u64);
                assert_eq!(val.val, cnt);
                cnt += 1;
            }
        }
        assert_eq!(cnt, log_entry_cnt);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_honors_explicit_segment_size_override() {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join("wal_segment_override_test");
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config.total_budget(128 * 1024 * 1024);
        wal_config.max_segment_size(64 * 1024 * 1024);

        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        assert_eq!(wal.capacity(), 128 * 1024 * 1024);
        assert_eq!(wal.segment_file_size, 64 * 1024 * 1024);

        drop(wal);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_budget_thresholds_use_full_total_budget() {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join("wal_budget_threshold_test");
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config.total_budget(256 * 1024 * 1024);
        wal_config.max_segment_size(64 * 1024 * 1024);

        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        assert_eq!(wal.append_budget_limit(), 256 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_start(), 192 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_severe_start(), 224 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_target(), 64 * 1024 * 1024);

        drop(wal);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_overcommit_moves_hard_limit_but_not_pressure_thresholds() {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join("wal_overcommit_threshold_test");
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config
            .total_budget(256 * 1024 * 1024)
            .overcommit_budget(32 * 1024 * 1024)
            .max_segment_size(64 * 1024 * 1024);

        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        assert_eq!(wal.capacity(), 256 * 1024 * 1024);
        assert_eq!(wal.append_limit(), 288 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_start(), 192 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_severe_start(), 224 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_target(), 64 * 1024 * 1024);

        drop(wal);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_unbounded_growth_removes_append_limit_but_keeps_pressure_thresholds() {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join("wal_unbounded_growth_threshold_test");
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config
            .total_budget(256 * 1024 * 1024)
            .allow_unbounded_growth(true)
            .max_segment_size(64 * 1024 * 1024);

        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        assert_eq!(wal.capacity(), 256 * 1024 * 1024);
        assert_eq!(wal.append_limit(), usize::MAX);
        assert_eq!(wal.checkpoint_pressure_start(), 192 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_severe_start(), 224 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_target(), 64 * 1024 * 1024);

        drop(wal);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_pressure_thresholds_floor_to_four_segments_when_segment_matches_budget() {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join("wal_budget_floor_threshold_test");
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config
            .total_budget(256 * 1024 * 1024)
            .allow_unbounded_growth(true)
            .max_segment_size(256 * 1024 * 1024);

        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        assert_eq!(wal.segment_file_size(), 256 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_start(), 768 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_severe_start(), 896 * 1024 * 1024);
        assert_eq!(wal.checkpoint_pressure_target(), 256 * 1024 * 1024);

        drop(wal);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn multi_thread_wal() {
        let log_entry_cnt = 4096;
        let thread_cnt = 4;
        let entry_size = TestLogEntry::new(0).log_size() + LogHeader::size();
        let capacity = log_entry_cnt * thread_cnt * entry_size + 1024;

        let pid = std::process::id();
        let tid = utils::thread_id_to_u64(std::thread::current().id());
        let wal = make_test_wal(
            &format!("wal_multi_thread_test_{}_{}.log", pid, tid),
            capacity,
        );
        let tmp_file = wal.config.file_path.clone();

        let join_handles = (0..thread_cnt)
            .map(|_| {
                let wal_t = wal.clone();
                crate::sync::thread::spawn(move || {
                    for i in 0..log_entry_cnt {
                        let log = TestLogEntry::new(i);
                        let _ = wal_t.append(&log);
                    }
                })
            })
            .collect::<Vec<_>>();

        for h in join_handles {
            h.join().unwrap();
        }

        let reader = WalReader::new(&tmp_file, capacity);
        let mut cnt = 0;
        for segment in reader.segment_iter() {
            for (_header, _data) in segment.entry_iter() {
                cnt += 1;
            }
        }
        assert_eq!(cnt, log_entry_cnt * thread_cnt);
        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn sealed_segment_file_cache_reuses_and_clears_handles() {
        let wal = make_test_wal("wal_segment_cache_test.log", 4096);
        let segment_path = wal.config.file_path.join(segment_file_name(42));
        std::fs::write(&segment_path, b"cached").unwrap();

        let first = wal.cached_sealed_segment_file(42, &segment_path).unwrap();
        let second = wal.cached_sealed_segment_file(42, &segment_path).unwrap();
        assert!(Arc::ptr_eq(&first, &second));

        wal.remove_cached_segment_file(42);
        let third = wal.cached_sealed_segment_file(42, &segment_path).unwrap();
        assert!(!Arc::ptr_eq(&first, &third));

        wal.clear_cached_segment_files();
        let _ = std::fs::remove_dir_all(&wal.config.file_path);
    }

    #[test]
    fn sealed_segment_file_cache_is_bounded() {
        let wal = make_test_wal("wal_segment_cache_bounded.log", 4096);

        let first_path = wal.config.file_path.join(segment_file_name(1));
        std::fs::write(&first_path, b"first").unwrap();
        let first = wal.cached_sealed_segment_file(1, &first_path).unwrap();

        for id in 2..=(MAX_CACHED_SEALED_SEGMENT_FILES as u64 + 8) {
            let path = wal.config.file_path.join(segment_file_name(id));
            std::fs::write(&path, b"cached").unwrap();
            let _ = wal.cached_sealed_segment_file(id, &path).unwrap();
        }

        assert_eq!(
            wal.cached_segment_file_count(),
            MAX_CACHED_SEALED_SEGMENT_FILES
        );

        let reopened = wal.cached_sealed_segment_file(1, &first_path).unwrap();
        assert!(!Arc::ptr_eq(&first, &reopened));

        wal.clear_cached_segment_files();
        let _ = std::fs::remove_dir_all(&wal.config.file_path);
    }

    #[test]
    fn first_live_wal_pos_does_not_trigger_no_live_reclaim() {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join("wal_first_live_pos_reclaim_test");
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config
            .total_budget(16 * 1024)
            .max_segment_size(4 * 1024);
        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        wal.set_oldest_live_pos(Some(FIRST_LIVE_WAL_POS));

        let mut appended = 0usize;
        while wal.segment_count() == 1 && appended < 4096 {
            let log = TestLogEntry::new(appended);
            let _ = wal.append(&log);
            appended += 1;
        }

        let segment_count_before = wal.segment_count();
        assert!(
            segment_count_before > 1,
            "test should create sealed segments before reclaim"
        );

        assert_eq!(
            wal.segment_count(),
            segment_count_before,
            "the first valid WAL position must keep sealed segments live"
        );

        wal.set_oldest_live_pos(None);
        assert!(
            wal.segment_count() < segment_count_before,
            "NO_LIVE_POS should still allow sealed segments to be reclaimed"
        );

        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_recovery_skips_corrupt_tail_entry() {
        let capacity = 64 * 1024;
        let wal = make_test_wal("wal_recover_corrupt_tail.log", capacity);
        let tmp_file = wal.config.file_path.clone();

        let _ = wal.append(&WriteOp::make_insert(b"alpha", b"one"));
        let _ = wal.append(&WriteOp::make_insert(b"beta", b"two"));
        wal.fsync();
        drop(wal);

        let segment_path = tmp_file.join(segment_file_name(1));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment_path)
            .unwrap();

        let mut first_header = [0u8; LogHeader::size()];
        file.read_exact(&mut first_header).unwrap();
        let first_header = LogHeader::from_slice(&first_header);
        let corrupt_pos = first_header.log_len + LogHeader::size();
        file.seek(SeekFrom::Start(corrupt_pos as u64)).unwrap();
        let mut byte = [0u8; 1];
        file.read_exact(&mut byte).unwrap();
        byte[0] ^= 0xFF;
        file.seek(SeekFrom::Start(corrupt_pos as u64)).unwrap();
        file.write_all(&byte).unwrap();
        file.sync_all().unwrap();

        let recovered = reopen_test_wal(&tmp_file, capacity).recover();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].0, b"alpha");
        assert_eq!(recovered[0].1, StoredValue::Inline(b"one".to_vec()));
        assert_eq!(recovered[0].2, OpType::Insert);

        let _ = std::fs::remove_dir_all(tmp_file);
    }

    #[test]
    fn wal_recovery_stops_at_truncated_tail_entry() {
        let capacity = 64 * 1024;
        let wal = make_test_wal("wal_recover_truncated_tail.log", capacity);
        let tmp_file = wal.config.file_path.clone();

        let _ = wal.append(&WriteOp::make_insert(b"alpha", b"one"));
        let _ = wal.append(&WriteOp::make_insert(b"beta", b"two"));
        wal.fsync();
        drop(wal);

        let segment_path = tmp_file.join(segment_file_name(1));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment_path)
            .unwrap();
        let mut first_header = [0u8; LogHeader::size()];
        file.read_exact(&mut first_header).unwrap();
        let first_header = LogHeader::from_slice(&first_header);
        let truncated_len = first_header.log_len + LogHeader::size() + 1;
        file.set_len(truncated_len as u64).unwrap();
        file.sync_all().unwrap();

        let recovered = reopen_test_wal(&tmp_file, capacity).recover();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].0, b"alpha");
        assert_eq!(recovered[0].1, StoredValue::Inline(b"one".to_vec()));
        assert_eq!(recovered[0].2, OpType::Insert);

        let _ = std::fs::remove_dir_all(tmp_file);
    }
}
