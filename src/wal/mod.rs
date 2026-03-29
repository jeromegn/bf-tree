// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::collections::BTreeMap;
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
const MIN_SEGMENT_FILE_SIZE: usize = 1024 * 1024;
const MAX_SEGMENT_FILE_SIZE: usize = 16 * 1024 * 1024;
const PAGE_DELTA_VALUE_BLOB_TAG: u8 = 0xFF;
const PAGE_DELTA_VALUE_BLOB_HEADER_LEN: usize = 9;

pub(crate) trait LogEntryImpl<'a> {
    fn log_size(&self) -> usize;
    fn write_to_buffer(&self, buffer: &mut [u8]);
    fn read_from_buffer(buffer: &'a [u8]) -> Self;
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AppendStats {
    pub wait_ns: u64,
    pub wait_loops: u64,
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
}

pub(crate) struct WriteAheadLog {
    state: Mutex<WalState>,
    sealed_segment_files: Mutex<BTreeMap<u64, Arc<std::fs::File>>>,
    space_available: Condvar,
    next_lsn: AtomicU64,
    total_appended_bytes: AtomicU64,
    oldest_live_pos: AtomicU64,
    total_budget: usize,
    overcommit_budget: usize,
    allow_unbounded_growth: bool,
    segment_file_size: usize,
    config: Arc<WalConfig>,
    metrics: Option<Arc<WalMetrics>>,
}

impl Drop for WriteAheadLog {
    fn drop(&mut self) {
        if let Ok(state) = self.state.lock() {
            let _ = state.active_mmap.flush();
            let _ = state.active_file.sync_data();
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
        Arc::new(Self {
            state: Mutex::new(state),
            sealed_segment_files: Mutex::new(BTreeMap::new()),
            space_available: Condvar::new(),
            next_lsn: AtomicU64::new(0),
            total_appended_bytes: AtomicU64::new(0),
            oldest_live_pos: AtomicU64::new(NO_LIVE_POS),
            total_budget,
            overcommit_budget,
            allow_unbounded_growth: config.allow_unbounded_growth,
            segment_file_size,
            config,
            metrics,
        })
    }

    pub(crate) fn dir_path(&self) -> &Path {
        &self.config.file_path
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
            let mut reclaimed_space = false;

            let reclaim_start = std::time::Instant::now();
            reclaimed_space |= self.reclaim_locked(&mut state, false);
            reclaim_ns += reclaim_start.elapsed().as_nanos() as u64;

            if state.active_len + required_bytes > self.segment_file_size {
                let rotate_start = std::time::Instant::now();
                rotate_locked(&self.config.file_path, &mut state, self.segment_file_size)
                    .expect("Failed to rotate WAL");
                rotate_ns += rotate_start.elapsed().as_nanos() as u64;
                let reclaim_start = std::time::Instant::now();
                reclaimed_space |= self.reclaim_locked(&mut state, false);
                reclaim_ns += reclaim_start.elapsed().as_nanos() as u64;
            }

            if state.used_bytes + required_bytes > self.append_budget_limit() {
                locked_ns += locked_start.elapsed().as_nanos() as u64;
                if reclaimed_space {
                    self.space_available.notify_all();
                }
                let wait_start = std::time::Instant::now();
                state = self.space_available.wait(state).unwrap();
                drop(state);
                let wait_elapsed = wait_start.elapsed().as_nanos() as u64;
                wait_ns += wait_elapsed;
                wait_max_ns = wait_max_ns.max(wait_elapsed);
                wait_loops += 1;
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
            write_ns += write_start.elapsed().as_nanos() as u64;
            locked_ns += locked_start.elapsed().as_nanos() as u64;
            if reclaimed_space {
                self.space_available.notify_all();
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
                    wait_ns,
                    wait_loops,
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

    pub(crate) fn checkpoint_pressure_start(&self) -> usize {
        self.total_budget.saturating_sub(self.segment_file_size)
    }

    pub(crate) fn checkpoint_pressure_severe_start(&self) -> usize {
        self.total_budget
            .saturating_sub((self.segment_file_size / 2).max(1))
    }

    pub(crate) fn checkpoint_pressure_target(&self) -> usize {
        self.total_budget
            .saturating_sub(self.segment_file_size.saturating_mul(3))
    }

    pub(crate) fn needs_checkpoint(&self) -> bool {
        self.used_bytes() > self.total_budget * 3 / 4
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
                    key_len,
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
            key_len,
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
                return read_page_delta_value_from_segment_slice(
                    &state.active_mmap,
                    offset,
                    state.active_len,
                    value_offset,
                    value_len,
                    out_buffer,
                );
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
    }

    pub(crate) fn set_oldest_live_pos(&self, pos: Option<u64>) {
        self.oldest_live_pos
            .store(pos.unwrap_or(NO_LIVE_POS), Ordering::Release);
        self.reclaim();
    }

    pub(crate) fn advance_safe_cursor(&self, new_safe_pos: usize) {
        self.set_oldest_live_pos(Some(new_safe_pos as u64));
    }

    pub(crate) fn checkpoint(&self, _safe_lsn: u64) {}

    fn reclaim(&self) {
        let mut state = self.state.lock().unwrap();
        let freed = self.reclaim_locked(&mut state, true);
        drop(state);
        if freed {
            self.space_available.notify_all();
        }
    }

    fn reclaim_locked(&self, state: &mut WalState, allow_active_reset: bool) -> bool {
        let used_before = state.used_bytes;
        let oldest_live = self.oldest_live_pos.load(Ordering::Acquire);
        if oldest_live == NO_LIVE_POS {
            let sealed_ids: Vec<u64> = state
                .segments
                .iter()
                .filter_map(|(id, meta)| meta.sealed.then_some(*id))
                .collect();
            for id in sealed_ids {
                self.remove_cached_segment_file(id);
                delete_segment_locked(state, id);
            }
            if allow_active_reset && state.active_len > 0 {
                state.used_bytes = state.used_bytes.saturating_sub(state.active_len);
                state.active_len = 0;
                if let Some(meta) = state.segments.get_mut(&state.active_id) {
                    meta.len = 0;
                }
                write_end_sentinel(&mut state.active_mmap, 0);
            }
            return state.used_bytes < used_before;
        }

        let live_segment_id = wal_segment_id(oldest_live);
        let reclaimable: Vec<u64> = state
            .segments
            .iter()
            .filter_map(|(id, meta)| (*id < live_segment_id && meta.sealed).then_some(*id))
            .collect();
        for id in reclaimable {
            self.remove_cached_segment_file(id);
            delete_segment_locked(state, id);
        }
        state.used_bytes < used_before
    }

    fn cached_sealed_segment_file(
        &self,
        segment_id: u64,
        path: &Path,
    ) -> std::io::Result<Arc<std::fs::File>> {
        if let Some(file) = self
            .sealed_segment_files
            .lock()
            .unwrap()
            .get(&segment_id)
            .cloned()
        {
            return Ok(file);
        }

        let opened = Arc::new(std::fs::OpenOptions::new().read(true).open(path)?);
        let mut cache = self.sealed_segment_files.lock().unwrap();
        Ok(cache
            .entry(segment_id)
            .or_insert_with(|| Arc::clone(&opened))
            .clone())
    }

    fn remove_cached_segment_file(&self, segment_id: u64) {
        self.sealed_segment_files
            .lock()
            .unwrap()
            .remove(&segment_id);
    }

    fn clear_cached_segment_files(&self) {
        self.sealed_segment_files.lock().unwrap().clear();
    }

    fn append_budget_limit(&self) -> usize {
        if self.allow_unbounded_growth {
            return usize::MAX;
        }
        self.total_budget.saturating_add(self.overcommit_budget)
    }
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

fn read_value_from_segment_slice(
    segment_data: &[u8],
    offset: usize,
    segment_len: usize,
    key_len: usize,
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
    key_len: usize,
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

    if stored_key_len != key_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "WAL point-overlay key length mismatch: expected {}, found {}",
                key_len, stored_key_len
            ),
        ));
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
    key_len: usize,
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

    if stored_key_len != key_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "WAL point-overlay key length mismatch: expected {}, found {}",
                key_len, stored_key_len
            ),
        ));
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
    })
}

fn rotate_locked(
    anchor: &Path,
    state: &mut WalState,
    segment_file_size: usize,
) -> std::io::Result<()> {
    if let Some(meta) = state.segments.get_mut(&state.active_id) {
        meta.sealed = true;
        meta.len = state.active_len;
    }

    let next_id = state.active_id + 1;
    let next_path = segment_path(anchor, next_id);
    let (next_file, mut next_mmap) = create_mapped_segment(&next_path, segment_file_size)?;
    write_end_sentinel(&mut next_mmap, 0);
    let old_len = state.active_len;
    let old_file = std::mem::replace(&mut state.active_file, next_file);
    let old_mmap = std::mem::replace(&mut state.active_mmap, next_mmap);
    drop(old_mmap);
    old_file.set_len(old_len as u64)?;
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
    Ok(())
}

fn delete_segment_locked(state: &mut WalState, id: u64) {
    if id == state.active_id {
        return;
    }
    if let Some(meta) = state.segments.remove(&id) {
        state.used_bytes = state.used_bytes.saturating_sub(meta.len);
        let _ = std::fs::remove_file(meta.path);
    }
}

fn reset_locked(anchor: &Path, state: &mut WalState) -> std::io::Result<()> {
    let ids: Vec<u64> = state.segments.keys().copied().collect();
    for id in ids {
        if let Some(meta) = state.segments.remove(&id) {
            let _ = std::fs::remove_file(meta.path);
        }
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
    use std::time::Duration;

    use crate::utils;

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

    fn make_test_wal(name: &str, segment_size: usize) -> Arc<WriteAheadLog> {
        let tmp_dir = std::env::temp_dir();
        let tmp_file = tmp_dir.join(name);
        let _ = std::fs::remove_dir_all(&tmp_file);
        let _ = std::fs::remove_file(&tmp_file);

        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config.segment_size(segment_size);
        wal_config.flush_interval(Duration::from_micros(1));
        WriteAheadLog::new(Arc::new(wal_config), None)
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
}
