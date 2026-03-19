use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use dashmap::DashMap;

use crate::nodes::leaf_node::OpType;

/// Type alias for page records: (key, value, op_type) tuples.
pub(crate) type PageRecords = Vec<(Vec<u8>, Vec<u8>, OpType)>;

/// Per-page in-memory record state.
/// Stores the latest value for each key, deduplicated and sorted.
struct MemPage {
    /// key → (value, op_type). Sorted by key (BTreeMap).
    records: BTreeMap<Vec<u8>, (Vec<u8>, OpType)>,
    /// LSN of the first record added to this page (oldest unflushed record)
    oldest_lsn: u64,
    /// PageID (as_id() value, without ID_MASK) for this page, used by flush to acquire write lock
    pid_id: u64,
}

/// In-memory page store keyed by disk offset.
/// Holds all pending (unflushed) record operations per page.
/// Deduplicates by key (latest op wins). Sorted for efficient merge.
pub(crate) struct MemPageStore {
    pages: DashMap<usize, MemPage>,
    total_bytes: AtomicUsize,
}

impl MemPageStore {
    pub(crate) fn new() -> Self {
        Self {
            pages: DashMap::new(),
            total_bytes: AtomicUsize::new(0),
        }
    }

    /// Insert or update a record for a page.
    /// If the key already exists, the old value is replaced (deduplication).
    pub(crate) fn upsert(
        &self,
        page_offset: usize,
        key: &[u8],
        value: &[u8],
        op_type: OpType,
        lsn: u64,
        pid_id: u64,
    ) {
        let new_bytes = key.len() + value.len();
        let mut entry = self.pages.entry(page_offset).or_insert_with(|| MemPage {
            records: BTreeMap::new(),
            oldest_lsn: lsn,
            pid_id,
        });
        let old_bytes = if let Some((old_val, _)) = entry.records.get(key) {
            key.len() + old_val.len()
        } else {
            0
        };
        entry
            .records
            .insert(key.to_vec(), (value.to_vec(), op_type));
        // Adjust total bytes: add new, subtract old
        if old_bytes > 0 {
            self.total_bytes.fetch_sub(old_bytes, Ordering::Relaxed);
        }
        self.total_bytes.fetch_add(new_bytes, Ordering::Relaxed);
    }

    /// Look up a key in a specific page. Returns the latest value/delete status.
    /// Used in Phase 3 (read path through MemPageStore).
    #[allow(dead_code)]
    pub(crate) fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        if let Some(page) = self.pages.get(&page_offset) {
            if let Some((value, op_type)) = page.records.get(key) {
                return match op_type {
                    OpType::Insert | OpType::Cache => {
                        Some(MemPageResult::Found(value.clone()))
                    }
                    OpType::Delete | OpType::Phantom => Some(MemPageResult::Deleted),
                };
            }
        }
        None
    }

    /// Returns total bytes accumulated in the store.
    /// Used in Phase 3 and later for monitoring.
    #[allow(dead_code)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Returns number of pages with pending records.
    /// Used in Phase 3 and later for monitoring.
    #[allow(dead_code)]
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Drain all pages, returning them with their sorted records.
    /// Used in Phase 4 (background flush) to batch-merge into the DB file.
    #[allow(dead_code)]
    pub(crate) fn drain_all(&self) -> Vec<(usize, PageRecords)> {
        let mut result = Vec::with_capacity(self.pages.len());
        self.pages.retain(|&page_offset, page| {
            let records: Vec<(Vec<u8>, Vec<u8>, OpType)> = page
                .records
                .iter()
                .map(|(k, (v, op))| (k.clone(), v.clone(), *op))
                .collect();
            result.push((page_offset, records));
            false // remove entry
        });
        self.total_bytes.store(0, Ordering::Relaxed);
        result
    }

    /// Remove a specific page (e.g., after merge-on-transition).
    /// Used in Phase 4 and later for cleanup after flush.
    #[allow(dead_code)]
    pub(crate) fn remove_page(&self, page_offset: usize) {
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            let bytes: usize = page
                .records
                .iter()
                .map(|(k, (v, _))| k.len() + v.len())
                .sum();
            self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Select the `max_pages` pages with the oldest LSNs.
    /// Returns Vec of (page_offset, pid_id, oldest_lsn) sorted by oldest_lsn.
    /// Does NOT remove pages from the store — use take_page() after acquiring locks.
    #[allow(dead_code)]
    pub(crate) fn select_oldest(
        &self,
        max_pages: usize,
    ) -> Vec<(usize, u64, u64)> {
        let mut candidates: Vec<(usize, u64, u64)> = self
            .pages
            .iter()
            .map(|entry| (*entry.key(), entry.value().pid_id, entry.value().oldest_lsn))
            .collect();

        candidates.sort_by_key(|&(_, _, lsn)| lsn);
        candidates.truncate(max_pages);
        candidates
    }

    /// Atomically take a page's records from the store.
    /// Call this while holding the page table write lock to prevent stale reads.
    /// Returns None if the page was already taken by another flush or removed.
    #[allow(dead_code)]
    pub(crate) fn take_page(
        &self,
        page_offset: usize,
    ) -> Option<PageRecords> {
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            let bytes: usize = page
                .records
                .iter()
                .map(|(k, (v, _))| k.len() + v.len())
                .sum();
            self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);

            let records: PageRecords = page
                .records
                .into_iter()
                .map(|(k, (v, op))| (k, v, op))
                .collect();
            Some(records)
        } else {
            None
        }
    }

    /// Returns the minimum oldest_lsn across all pages.
    /// Returns None if the store is empty.
    #[allow(dead_code)]
    pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
        self.pages
            .iter()
            .map(|entry| entry.value().oldest_lsn)
            .min()
    }
}

/// Result of a lookup in MemPageStore.
/// Used in Phase 3 (read path through MemPageStore).
#[allow(dead_code)]
pub(crate) enum MemPageResult {
    Found(Vec<u8>),
    Deleted,
}
