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
pub struct MemPageStore {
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
    pub fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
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
    pub fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Returns number of pages with pending records.
    /// Used in Phase 3 and later for monitoring.
    pub fn page_count(&self) -> usize {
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

    /// Select up to `max_pages` pages for flushing.
    /// Takes the first N entries (fast O(N) scan, no sort).
    /// Does NOT remove pages — use take_batch() after acquiring locks.
    #[allow(dead_code)]
    pub(crate) fn select_oldest(
        &self,
        max_pages: usize,
    ) -> Vec<(usize, u64, u64)> {
        // Fast bounded scan — O(max_pages) not O(total_pages).
        // DashMap iter holds one shard read lock at a time, released as
        // it advances. With small max_pages, locks are held very briefly.
        self.pages
            .iter()
            .take(max_pages)
            .map(|entry| (*entry.key(), entry.value().pid_id, entry.value().oldest_lsn))
            .collect()
    }

    /// Take up to `max_records` from a page. Returns the taken records.
    /// Remaining records stay in the page. If the page becomes empty, removes it.
    pub(crate) fn take_batch(
        &self,
        page_offset: usize,
        max_records: usize,
    ) -> Option<PageRecords> {
        let mut entry = self.pages.get_mut(&page_offset)?;
        if entry.records.is_empty() {
            drop(entry);
            self.pages.remove(&page_offset);
            return None;
        }

        let take_count = max_records.min(entry.records.len());
        let mut taken = Vec::with_capacity(take_count);
        let mut bytes_taken = 0usize;

        // BTreeMap: split_off takes the right half. We want the left (smallest keys).
        // Take the first N keys by collecting them.
        let keys_to_take: Vec<Vec<u8>> = entry
            .records
            .keys()
            .take(take_count)
            .cloned()
            .collect();

        for key in keys_to_take {
            if let Some((value, op)) = entry.records.remove(&key) {
                bytes_taken += key.len() + value.len();
                taken.push((key, value, op));
            }
        }

        self.total_bytes.fetch_sub(bytes_taken, Ordering::Relaxed);

        // If page is now empty, let it be cleaned up next time
        drop(entry);

        if taken.is_empty() {
            None
        } else {
            Some(taken)
        }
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
pub enum MemPageResult {
    Found(Vec<u8>),
    Deleted,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::leaf_node::OpType;

    #[test]
    fn test_mem_page_store_upsert_dedup() {
        // Insert same key twice, verify only latest value retained
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"key";
        let value1 = b"value1";
        let value2 = b"value2";

        store.upsert(page_offset, key, value1, OpType::Insert, 1, 100);
        store.upsert(page_offset, key, value2, OpType::Insert, 2, 100);

        let result = store.get(page_offset, key).expect("Key should exist");
        match result {
            MemPageResult::Found(v) => {
                assert_eq!(v, value2);
            }
            _ => panic!("Expected Found result"),
        }
    }

    #[test]
    fn test_mem_page_store_get_found() {
        // Insert key, verify get returns Found
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"test";
        let value = b"data";

        store.upsert(page_offset, key, value, OpType::Insert, 1, 100);

        let result = store.get(page_offset, key).expect("Key should exist");
        match result {
            MemPageResult::Found(v) => {
                assert_eq!(v, value);
            }
            _ => panic!("Expected Found result"),
        }
    }

    #[test]
    fn test_mem_page_store_get_deleted() {
        // Insert key with Delete op, verify get returns Deleted
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"delkey";
        let value = b"";

        store.upsert(page_offset, key, value, OpType::Delete, 1, 100);

        let result = store.get(page_offset, key).expect("Key should exist");
        match result {
            MemPageResult::Deleted => {
                // Expected
            }
            _ => panic!("Expected Deleted result"),
        }
    }

    #[test]
    fn test_mem_page_store_get_missing() {
        // Verify get on non-existent key returns None
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"missing";

        let result = store.get(page_offset, key);
        assert!(result.is_none(), "Missing key should return None");
    }

    #[test]
    fn test_mem_page_store_remove_page() {
        // Insert, remove_page, verify page_count is 0
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"k1";
        let value = b"v1";

        store.upsert(page_offset, key, value, OpType::Insert, 1, 100);
        assert_eq!(store.page_count(), 1);

        store.remove_page(page_offset);
        assert_eq!(store.page_count(), 0);
    }

    #[test]
    fn test_mem_page_store_select_oldest() {
        // Insert to multiple pages with different LSNs, verify select_oldest returns sorted by LSN
        let store = MemPageStore::new();

        // Insert to page 0 with LSN 50
        store.upsert(0, b"k0", b"v0", OpType::Insert, 50, 100);

        // Insert to page 1 with LSN 10
        store.upsert(1, b"k1", b"v1", OpType::Insert, 10, 101);

        // Insert to page 2 with LSN 30
        store.upsert(2, b"k2", b"v2", OpType::Insert, 30, 102);

        // Select oldest 2 pages
        let oldest = store.select_oldest(2);

        assert_eq!(oldest.len(), 2);
        // Should be sorted by LSN (10, 30)
        assert_eq!(oldest[0].2, 10); // page 1 with LSN 10
        assert_eq!(oldest[1].2, 30); // page 2 with LSN 30
    }

    #[test]
    fn test_mem_page_store_take_page() {
        // Insert, take_page, verify returns records and page is gone
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"key";
        let value = b"val";

        store.upsert(page_offset, key, value, OpType::Insert, 1, 100);
        assert_eq!(store.page_count(), 1);

        let records = store.take_page(page_offset).expect("Page should exist");

        assert_eq!(store.page_count(), 0);
        assert_eq!(records.len(), 1);
        assert_eq!(&records[0].0, key);
        assert_eq!(&records[0].1, value);
        assert_eq!(records[0].2, OpType::Insert);
    }

    #[test]
    fn test_mem_page_store_min_oldest_lsn() {
        // Insert to multiple pages, verify min_oldest_lsn returns the smallest
        let store = MemPageStore::new();

        // Insert with LSN 100
        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);

        // Insert with LSN 50
        store.upsert(1, b"k1", b"v1", OpType::Insert, 50, 101);

        // Insert with LSN 75
        store.upsert(2, b"k2", b"v2", OpType::Insert, 75, 102);

        let min_lsn = store.min_oldest_lsn().expect("Should have LSN values");
        assert_eq!(min_lsn, 50, "min_oldest_lsn should return the smallest LSN");
    }
}
