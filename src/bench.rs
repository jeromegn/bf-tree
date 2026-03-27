use std::path::Path;
use std::sync::Arc;

use crate::config::WalConfig;
use crate::wal::{LogEntryImpl, WriteAheadLog, WriteOp};

/// Benchmark-only helper for direct WAL append microbenchmarks.
///
/// This is intentionally hidden from docs; it exists so Criterion benches in
/// `benches/` can exercise the WAL fast path without going through the full
/// tree insert pipeline.
#[derive(Clone)]
#[doc(hidden)]
pub struct WalAppendBench {
    wal: Arc<WriteAheadLog>,
}

#[derive(Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct WalAppendSample {
    pub wal_pos: usize,
    pub wait_ns: u64,
    pub wait_loops: u64,
}

impl WalAppendBench {
    pub fn new(
        file_path: impl AsRef<Path>,
        total_budget: usize,
        max_segment_size: Option<usize>,
    ) -> Self {
        Self::new_with_overcommit(file_path, total_budget, max_segment_size, 0)
    }

    pub fn new_with_overcommit(
        file_path: impl AsRef<Path>,
        total_budget: usize,
        max_segment_size: Option<usize>,
        overcommit_budget: usize,
    ) -> Self {
        let mut wal_config = WalConfig::new(file_path);
        wal_config.total_budget(total_budget);
        wal_config.overcommit_budget(overcommit_budget);
        if let Some(max_segment_size) = max_segment_size {
            wal_config.max_segment_size(max_segment_size);
        }

        let wal = WriteAheadLog::new(Arc::new(wal_config), None);
        Self { wal }
    }

    pub fn append_insert(&self, key: &[u8], value: &[u8]) {
        let _ = self.wal.append(&WriteOp::make_insert(key, value));
    }

    pub fn append_insert_sample(&self, key: &[u8], value: &[u8]) -> WalAppendSample {
        let (_lsn, wal_pos, stats) = self.wal.append(&WriteOp::make_insert(key, value));
        WalAppendSample {
            wal_pos,
            wait_ns: stats.wait_ns,
            wait_loops: stats.wait_loops,
        }
    }

    pub fn required_bytes_for_insert(&self, key: &[u8], value: &[u8]) -> usize {
        std::mem::size_of::<crate::wal::LogHeader>() + WriteOp::make_insert(key, value).log_size()
    }

    pub fn used_bytes(&self) -> usize {
        self.wal.used_bytes()
    }

    pub fn capacity(&self) -> usize {
        self.wal.capacity()
    }

    pub fn append_limit(&self) -> usize {
        self.wal.append_limit()
    }

    pub fn segment_file_size(&self) -> usize {
        self.wal.segment_file_size()
    }

    pub fn active_len(&self) -> usize {
        self.wal.active_len()
    }

    pub fn set_oldest_live_pos(&self, pos: Option<u64>) {
        self.wal.set_oldest_live_pos(pos);
    }

    pub fn current_wal_pos(&self) -> u64 {
        self.wal.current_wal_pos()
    }
}
