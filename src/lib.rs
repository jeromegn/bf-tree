// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#![doc = include_str!("../README.md")]
mod adaptive_hint;
mod bench;
mod blob_cache;
pub mod circular_buffer;
mod config;
mod error;
mod fs;
mod internal_metrics;
mod nodes;
mod packed_generation;
mod page_delta_log;
mod point_overlay;
mod sealed_overlay;
mod wal;

#[cfg(any(
    feature = "metrics",
    feature = "metrics-rt",
    feature = "metrics-rt-debug-all",
    feature = "metrics-rt-debug-timer"
))]
pub mod metric;

pub mod mem_page_store;
mod mini_page_op;
mod range_scan;
mod storage;
pub(crate) mod sync;
#[cfg(test)]
mod tests;

mod metadata;
mod snapshot;
mod tree;
mod utils;
mod value_log;

#[doc(hidden)]
pub use bench::WalAppendBench;
pub use blob_cache::BlobCacheStats;
pub use byteview::ByteView;
pub use config::{Config, StorageBackend, WalConfig};
pub use error::ConfigError;
pub use internal_metrics::INTERNAL_METRICS_ENABLED;
pub use mem_page_store::{MemPageResult, MemPageStore};
pub use nodes::leaf_node::{LeafReadResult, OpType};
pub use range_scan::{ScanIter, ScanReturnField};
pub use tree::{
    BfTree, DurableValueLogVacuumConfig, DurableValueLogVacuumHandle, LeafInsertResult,
    MaintenanceWorkerConfig, MaintenanceWorkerHandle, OwnedWriteBatch, PageDeltaLogPruneStats,
    PageDeltaLogStats, PointReadHitStats, ReadIoStats, ScanIterError, WalMetrics, WriteBatch,
    WriteBatchError,
};
pub use wal::WalReader;

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => {
        #[cfg(all(feature = "tracing", debug_assertions))]
        {
            tracing::info!($($arg)*);
        }

        #[cfg(not(all(feature = "tracing", debug_assertions)))]
        {
        }
    };
}

#[macro_export]
macro_rules! counter {
    ($event:ident) => {
        #[cfg(feature = "metrics-rt")]
        {
            $crate::metric::get_tls_recorder()
                .increment_counter($crate::metric::Counter::$event, 1);
        }
    };
    ($event:ident, $value:literal) => {
        #[cfg(feature = "metrics-rt")]
        {
            $crate::metric::get_tls_recorder()
                .increment_counter($crate::metric::Counter::$event, $value);
        }
    };
}

#[macro_export]
macro_rules! histogram {
    ($event:ident, $value:expr) => {
        #[cfg(feature = "metrics-rt")]
        {
            $crate::metric::get_tls_recorder()
                .hit_histogram($crate::metric::Histogram::$event, $value);
        }
    };
}

#[macro_export]
macro_rules! timer {
    ($event:expr) => {
        let _timer_guard = if cfg!(feature = "metrics-rt") {
            Some($crate::metric::get_tls_recorder().timer_guard($event))
        } else {
            None
        };
    };
}

#[macro_export]
macro_rules! check_parent {
    ($self:ident, $node:expr, $parent:expr) => {
        if let Some(ref p) = $parent {
            p.check_version()?;
        } else if $node != $self.get_root_page().0 {
            return Err(TreeError::Locked);
        }
    };
}
