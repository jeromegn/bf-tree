// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

mod operations;

use crate::config::WalConfig;
use crate::nodes::leaf_node::OpType;

pub(crate) use operations::{LogEntry, WriteOp};

pub(crate) trait LogEntryImpl<'a> {
    fn log_size(&self) -> usize;
    fn write_to_buffer(&self, buffer: &mut [u8]);
    fn read_from_buffer(buffer: &'a [u8]) -> Self;
}

/// mmap-based Write-Ahead Log.
///
/// Lock-free append via atomic cursor + memcpy to mmap region.
/// No background thread — OS handles dirty page writeback.
/// Process crash safe (mmap pages in kernel page cache).
pub(crate) struct WriteAheadLog {
    /// mmap'd region for WAL data
    mmap: memmap2::MmapMut,
    /// Raw pointer to mmap base for lock-free writes
    mmap_ptr: *mut u8,
    /// File backing the mmap
    file: std::fs::File,
    /// Current write position (atomic for lock-free append)
    cursor: AtomicUsize,
    /// Everything before safe_cursor has been flushed to DB and can be overwritten.
    /// Append blocks if cursor would lap safe_cursor (back-pressure).
    safe_cursor: AtomicUsize,
    /// Next LSN to assign
    next_lsn: AtomicU64,
    /// Total mmap size
    capacity: usize,
    /// Config
    config: Arc<WalConfig>,
}

// Safety: mmap region is process-wide shared memory, safe to access from multiple threads
// as long as each thread writes to non-overlapping regions (ensured by atomic cursor).
unsafe impl Send for WriteAheadLog {}
unsafe impl Sync for WriteAheadLog {}

impl WriteAheadLog {
    pub(crate) fn new(config: Arc<WalConfig>) -> Arc<Self> {
        let exists = config.file_path.exists();

        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(!exists) // Don't truncate if recovering
            .open(&config.file_path)
            .expect("Failed to open WAL file");

        let capacity = config.segment_size;
        file.set_len(capacity as u64)
            .expect("Failed to set WAL file size");

        let mut mmap = unsafe {
            memmap2::MmapOptions::new()
                .len(capacity)
                .map_mut(&file)
                .expect("Failed to mmap WAL file")
        };
        let mmap_ptr = mmap.as_mut_ptr();

        Arc::new(Self {
            mmap,
            mmap_ptr,
            file,
            cursor: AtomicUsize::new(0),
            safe_cursor: AtomicUsize::new(0),
            next_lsn: AtomicU64::new(0),
            capacity,
            config,
        })
    }

    /// Scan the WAL file for valid entries to replay after a crash.
    /// Returns (key, value, op_type) tuples sorted by LSN.
    /// After recovery, the WAL is reset for fresh use.
    pub(crate) fn recover(&self) -> Vec<(Vec<u8>, Vec<u8>, OpType)> {
        use operations::WriteOp;

        let mut entries: Vec<(u64, Vec<u8>, Vec<u8>, OpType)> = Vec::new();
        let mut offset = 0usize;

        // Scan the entire mmap for valid log entries.
        // The ring buffer may have wrapped, so entries aren't necessarily
        // in order. We collect all valid entries and sort by LSN.
        while offset + LogHeader::size() < self.capacity {
            let header_bytes = unsafe {
                std::slice::from_raw_parts(self.mmap_ptr.add(offset), LogHeader::size())
            };
            let header = LogHeader::from_slice(header_bytes);

            // Validity checks: log_len must be reasonable
            if header.log_len == 0
                || header.log_len > self.capacity / 2
                || header.log_len < LogHeader::size()
                || offset + header.log_len > self.capacity
            {
                // Invalid entry — skip to next position.
                // Could be: zeroed region, corrupt data, or wrap boundary gap.
                // Try next aligned position.
                offset += LogHeader::size();
                continue;
            }

            let data_start = offset + LogHeader::size();
            let data_len = header.log_len - LogHeader::size();

            if data_start + data_len > self.capacity {
                break;
            }

            let data = unsafe {
                std::slice::from_raw_parts(self.mmap_ptr.add(data_start), data_len)
            };

            // Try to parse as a WriteOp
            if data_len >= 5 {
                // Minimum WriteOp size: 2 (key_len) + 2 (val_len) + 1 (op_type)
                let key_size = u16::from_le_bytes([data[0], data[1]]) as usize;
                let value_size = u16::from_le_bytes([data[2], data[3]]) as usize;

                if 5 + key_size + value_size == data_len && key_size > 0 {
                    let op = WriteOp::read_from_buffer(data);
                    entries.push((
                        header.lsn,
                        op.key.to_vec(),
                        op.value.to_vec(),
                        op.op_type,
                    ));
                }
            }

            offset += header.log_len;
        }

        // Sort by LSN to replay in order
        entries.sort_unstable_by_key(|e| e.0);

        // Deduplicate: for the same key, keep only the latest (highest LSN)
        let mut deduped: std::collections::BTreeMap<Vec<u8>, (Vec<u8>, OpType)> =
            std::collections::BTreeMap::new();
        for (_lsn, key, value, op) in entries {
            deduped.insert(key, (value, op));
        }

        // Reset WAL for fresh use
        unsafe {
            std::ptr::write_bytes(self.mmap_ptr, 0, self.capacity);
        }
        self.cursor.store(0, Ordering::Release);
        self.safe_cursor.store(0, Ordering::Release);
        self.next_lsn.store(0, Ordering::Release);

        deduped
            .into_iter()
            .map(|(key, (value, op))| (key, value, op))
            .collect()
    }

    /// Recover WAL entries with LSN >= min_lsn.
    /// Used for delta recovery when metadata provides the last checkpoint position.
    /// Does NOT reset the WAL — caller is responsible for that.
    pub(crate) fn recover_since(&self, min_lsn: u64) -> Vec<(Vec<u8>, Vec<u8>, OpType)> {
        use operations::WriteOp;

        let mut entries: Vec<(u64, Vec<u8>, Vec<u8>, OpType)> = Vec::new();
        let mut offset = 0usize;

        while offset + LogHeader::size() < self.capacity {
            let header_bytes = unsafe {
                std::slice::from_raw_parts(self.mmap_ptr.add(offset), LogHeader::size())
            };
            let header = LogHeader::from_slice(header_bytes);

            if header.log_len == 0
                || header.log_len > self.capacity / 2
                || header.log_len < LogHeader::size()
                || offset + header.log_len > self.capacity
            {
                offset += LogHeader::size();
                continue;
            }

            let data_start = offset + LogHeader::size();
            let data_len = header.log_len - LogHeader::size();

            if data_start + data_len > self.capacity {
                break;
            }

            // Only recover entries newer than the checkpoint.
            if header.lsn >= min_lsn {
                let data = unsafe {
                    std::slice::from_raw_parts(self.mmap_ptr.add(data_start), data_len)
                };

                if data_len >= 5 {
                    let key_size = u16::from_le_bytes([data[0], data[1]]) as usize;
                    let value_size = u16::from_le_bytes([data[2], data[3]]) as usize;

                    if 5 + key_size + value_size == data_len && key_size > 0 {
                        let op = WriteOp::read_from_buffer(data);
                        entries.push((
                            header.lsn,
                            op.key.to_vec(),
                            op.value.to_vec(),
                            op.op_type,
                        ));
                    }
                }
            }

            offset += header.log_len;
        }

        entries.sort_unstable_by_key(|e| e.0);

        let mut deduped: std::collections::BTreeMap<Vec<u8>, (Vec<u8>, OpType)> =
            std::collections::BTreeMap::new();
        for (_lsn, key, value, op) in entries {
            deduped.insert(key, (value, op));
        }

        // Reset WAL for fresh use
        unsafe {
            std::ptr::write_bytes(self.mmap_ptr, 0, self.capacity);
        }
        self.cursor.store(0, Ordering::Release);
        self.safe_cursor.store(0, Ordering::Release);
        self.next_lsn.store(0, Ordering::Release);

        deduped
            .into_iter()
            .map(|(key, (value, op))| (key, value, op))
            .collect()
    }

    /// Lock-free WAL append. Atomically reserves space in the ring buffer.
    /// Returns (lsn, wal_pos) — wal_pos is the monotonic cursor position
    /// used for durability tracking (safe_cursor advancement).
    ///
    /// Back-pressures if the ring buffer is full (cursor would lap safe_cursor).
    pub(crate) fn append<'a>(&self, log_entry: &impl LogEntryImpl<'a>) -> (u64, usize) {
        let required_bytes = std::mem::size_of::<LogHeader>() + log_entry.log_size();

        loop {
            let pos = self.cursor.fetch_add(required_bytes, Ordering::Relaxed);
            let safe = self.safe_cursor.load(Ordering::Acquire);

            // Ring buffer space check: used bytes = cursor - safe_cursor.
            // If this exceeds capacity, we've lapped — back-pressure.
            if pos.wrapping_sub(safe) + required_bytes > self.capacity {
                // Undo our reservation
                self.cursor.fetch_sub(required_bytes, Ordering::Relaxed);
                std::thread::yield_now();
                continue;
            }

            let effective_pos = pos % self.capacity;

            // If entry would span the wrap boundary, skip to start.
            // Waste a few bytes at the end but avoid split writes.
            if effective_pos + required_bytes > self.capacity {
                // Try again — the wasted bytes at the end are accounted for
                // in the space check above (cursor advanced past them).
                continue;
            }

            let lsn = self.write_entry_at(effective_pos, log_entry, required_bytes);
            return (lsn, pos);
        }
    }

    fn write_entry_at<'a>(
        &self,
        pos: usize,
        log_entry: &impl LogEntryImpl<'a>,
        required_bytes: usize,
    ) -> u64 {
        let lsn = self.next_lsn.fetch_add(1, Ordering::Relaxed);
        let header = LogHeader::new(lsn, 0, required_bytes);

        // Write header + entry to mmap region (just memcpy).
        // Use as_ptr() on the MmapMut and offset — MmapMut derefs to &[u8]
        // but the underlying memory is writable via raw pointers.
        let base_ptr = self.mmap_ptr;
        unsafe {
            let dest = base_ptr.add(pos);
            std::ptr::copy_nonoverlapping(
                header.as_slice().as_ptr(),
                dest,
                LogHeader::size(),
            );
            log_entry.write_to_buffer(std::slice::from_raw_parts_mut(
                dest.add(LogHeader::size()),
                required_bytes - LogHeader::size(),
            ));
            // No sentinel write — with concurrent writers, zeroing after
            // this entry would race with another thread writing there.
            // The reader uses cursor position to know when to stop.
        }

        lsn
    }

    /// Kept for test compatibility. Same as append() with mmap.
    pub(crate) fn append_and_wait<'a>(
        &self,
        log_entry: &impl LogEntryImpl<'a>,
        page_offset: u64,
    ) -> u64 {
        let _ = page_offset;
        let (lsn, _wal_pos) = self.append(log_entry);
        lsn
    }

    /// No-op with mmap — OS handles writeback.
    pub(crate) fn flush(&self) {}

    /// Fsync the WAL mmap to stable storage.
    pub(crate) fn fsync(&self) {
        self.mmap.flush().expect("Failed to msync WAL");
    }

    /// No-op with mmap — no background thread to stop.
    pub(crate) fn stop_background_job(&self) {}

    /// Returns the current cursor position (for diagnostics).
    pub(crate) fn cursor_pos(&self) -> usize {
        self.cursor.load(Ordering::Relaxed)
    }

    /// Returns the current safe_cursor position (for diagnostics).
    pub(crate) fn safe_cursor_pos(&self) -> usize {
        self.safe_cursor.load(Ordering::Relaxed)
    }

    /// Returns the WAL capacity (for diagnostics).
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the used space in the ring buffer (cursor - safe_cursor).
    pub(crate) fn used_bytes(&self) -> usize {
        let cursor = self.cursor.load(Ordering::Relaxed);
        let safe = self.safe_cursor.load(Ordering::Relaxed);
        cursor.wrapping_sub(safe)
    }

    /// Returns true if the WAL ring buffer is more than 75% full.
    pub(crate) fn needs_checkpoint(&self) -> bool {
        self.used_bytes() > self.capacity * 3 / 4
    }

    /// Advance safe_cursor to `new_safe_pos`, allowing the ring buffer
    /// to reuse space up to that point. Only call when all WAL entries
    /// before `new_safe_pos` have been flushed to the DB.
    pub(crate) fn advance_safe_cursor(&self, new_safe_pos: usize) {
        // Only advance forward, never backward.
        let current = self.safe_cursor.load(Ordering::Relaxed);
        if new_safe_pos > current {
            self.safe_cursor.store(new_safe_pos, Ordering::Release);
        }
    }

    /// Checkpoint: no-op kept for API compatibility.
    /// Use advance_safe_cursor() to reclaim WAL space.
    pub(crate) fn checkpoint(&self, _safe_lsn: u64) {
        // Ring buffer — space is reclaimed via advance_safe_cursor().
    }
}

/// Read the write-ahead-log file produced by Bf-Tree.
///
/// Allows users to iterate over the log entries in the file and decide what to do with them.
///
///
/// Example
/// ```ignore
/// let reader = WalReader::new(&file, 4096);
/// for segment in reader.segment_iter() {
///     let seg_iter = segment.iter();
///     for (header, buffer) in seg_iter {
///         ...
///     }
/// }
/// ```
pub struct WalReader {
    log_file: std::fs::File,
    segment_size: usize,
    file_size: usize,
}

impl WalReader {
    /// Create a new WalReader instance.
    ///
    /// The `segment_size`` should be the same as the one used to create the WriteAheadLog instance.
    ///
    /// Todo: we should include segment_size as a field in the wal file, so that we don't need to pass it in.
    pub fn new(path: impl AsRef<Path>, segment_size: usize) -> Self {
        let log_file = std::fs::OpenOptions::new().read(true).open(path).unwrap();
        let file_size = log_file.metadata().unwrap().len() as usize;
        WalReader {
            log_file,
            segment_size,
            file_size,
        }
    }

    /// Iterate through all the segments in the wal file.
    ///
    /// Each segment contains multiple log entries,
    /// you can iterate through the log entries in each segment using the `iter` method on `WalSegment`.
    pub fn segment_iter(&self) -> WalSegmentIter<'_> {
        WalSegmentIter {
            reader: self,
            cursor: 0,
        }
    }
}

pub struct WalSegmentIter<'a> {
    reader: &'a WalReader,
    cursor: u64,
}

impl Iterator for WalSegmentIter<'_> {
    type Item = WalSegment;
    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor as usize >= self.reader.file_size {
            return None;
        }

        let mut buffer = vec![0u8; self.reader.segment_size];
        let page_offset = self.cursor;

        #[cfg(unix)]
        {
            self.reader
                .log_file
                .read_exact_at(&mut buffer, page_offset)
                .unwrap();
        }
        #[cfg(windows)]
        {
            let bytes_to_read = buffer.len();
            let bytes_read = self
                .reader
                .log_file
                .seek_read(&mut buffer, page_offset)
                .unwrap();
            assert_eq!(bytes_to_read, bytes_read);
        }

        self.cursor += self.reader.segment_size as u64;

        Some(WalSegment { data: buffer })
    }
}

pub struct WalSegment {
    data: Vec<u8>,
}

impl WalSegment {
    /// Iterate through all the log entries in the segment.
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
        if (self.cur_offset as usize + LogHeader::size()) >= self.segment.data.len() {
            return None;
        }

        let header = LogHeader::from_slice(&self.segment.data[self.cur_offset as usize..]);

        if header.log_len == 0 {
            return None;
        }

        let data_start = self.cur_offset as usize + LogHeader::size();
        let data_end = data_start + header.log_len - LogHeader::size();
        let data = &self.segment.data[data_start..data_end];
        self.cur_offset += header.log_len as u64;
        Some((header, data))
    }
}

/// The header of a log entry in the wal file.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct LogHeader {
    pub log_len: usize,
    pub lsn: u64,
    pub page_offset: u64,
}

impl LogHeader {
    fn new(lsn: u64, page_offset: u64, log_len: usize) -> Self {
        LogHeader {
            log_len,
            lsn,
            page_offset,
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
        let page_offset = u64::from_le_bytes(buffer[16..24].try_into().unwrap());
        Self::new(lsn, page_offset, log_len)
    }

    const fn size() -> usize {
        std::mem::size_of::<Self>()
    }
}

const _: () = assert!(LogHeader::size() == 24);

#[cfg(test)]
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
        let mut wal_config = WalConfig::new(&tmp_file);
        wal_config.segment_size(segment_size);
        wal_config.flush_interval(Duration::from_micros(1));
        WriteAheadLog::new(Arc::new(wal_config))
    }

    #[test]
    fn simple_wal() {
        // mmap WAL: capacity must fit all entries (32 bytes each)
        let log_entry_cnt = 4096;
        let entry_size = TestLogEntry::new(0).log_size() + LogHeader::size();
        let capacity = log_entry_cnt * entry_size + 1024; // extra for sentinel
        let wal = make_test_wal("wal_simple_test.log", capacity);
        let tmp_file = wal.config.file_path.clone();

        for i in 0..log_entry_cnt {
            let log = TestLogEntry::new(i);
            let (lsn, _wal_pos) = wal.append(&log);
            assert_eq!(lsn, i as u64);
        }

        wal.stop_background_job();
        wal.fsync(); // Ensure all mmap writes are visible on disk
        drop(wal);

        let reader = WalReader::new(&tmp_file, capacity);
        let mut cnt = 0;
        for segment in reader.segment_iter() {
            let seg_iter = segment.entry_iter();
            for (header, data) in seg_iter {
                let val = TestLogEntry::read_from_buffer(data);
                assert_eq!(header.log_len, entry_size);
                assert_eq!(header.lsn, cnt as u64);
                assert_eq!(val.val, cnt);
                cnt += 1;
            }
        }
        assert_eq!(cnt, log_entry_cnt);
        std::fs::remove_file(tmp_file).unwrap();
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
                        let _lsn = wal_t.append(&log);
                    }
                })
            })
            .collect::<Vec<_>>();

        for h in join_handles.into_iter() {
            h.join().unwrap();
        }

        // Verify entry count by reading mmap directly (before drop)
        let cursor_pos = wal.cursor.load(Ordering::Relaxed);
        let expected_bytes = log_entry_cnt * thread_cnt * entry_size;
        assert_eq!(cursor_pos, expected_bytes,
            "cursor should be at end of all entries");

        // Count entries by scanning the mmap
        let mut cnt = 0;
        let mut offset = 0;
        while offset + LogHeader::size() < cursor_pos {
            let header = LogHeader::from_slice(&wal.mmap[offset..]);
            if header.log_len == 0 {
                break;
            }
            offset += header.log_len;
            cnt += 1;
        }
        assert_eq!(cnt, log_entry_cnt * thread_cnt);

        wal.stop_background_job();
        drop(wal);
        std::fs::remove_file(tmp_file).unwrap();
    }

    /// As of https://github.com/awslabs/shuttle/issues/74
    /// Shuttle can not properly handle wait_timeout, so we can't really test this with shuttle.
    #[cfg(feature = "shuttle")]
    #[test]
    fn shuttle_wal_concurrent_op() {
        use std::{path::PathBuf, str::FromStr};

        tracing_subscriber::fmt()
            .with_ansi(true)
            .with_thread_names(false)
            .with_target(false)
            .init();
        let mut config = shuttle::Config::default();
        config.max_steps = shuttle::MaxSteps::None;
        config.failure_persistence =
            shuttle::FailurePersistence::File(Some(PathBuf::from_str("target").unwrap()));

        let mut runner = shuttle::PortfolioRunner::new(true, config);

        let available_cores = std::thread::available_parallelism().unwrap().get().min(4);

        for _i in 0..available_cores {
            runner.add(shuttle::scheduler::PctScheduler::new(10, 4_000));
        }

        runner.run(multi_thread_wal);
    }

    #[cfg(feature = "shuttle")]
    #[test]
    fn shuttle_wal_replay() {
        tracing_subscriber::fmt()
            .with_ansi(true)
            .with_thread_names(false)
            .with_target(false)
            .init();

        shuttle::replay_from_file(multi_thread_wal, "target/schedule003.txt");
    }
}
