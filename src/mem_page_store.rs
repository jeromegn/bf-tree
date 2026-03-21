use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use dashmap::DashMap;

use crate::nodes::leaf_node::OpType;

/// Type alias for page records: (key, value, op_type) tuples.
pub(crate) type PageRecords = Vec<(Vec<u8>, Vec<u8>, OpType)>;

/// Per-page in-memory record state.
/// Stores the latest value for each key, deduplicated and sorted.
struct MemPage {
    /// key → (value, op_type, wal_pos). Sorted by key (BTreeMap).
    /// wal_pos tracks the WAL cursor position when this record was evicted,
    /// used for safe_cursor advancement in the ring buffer WAL.
    records: BTreeMap<Vec<u8>, (Vec<u8>, OpType, u64)>,
    /// PageID (as_id() value, without ID_MASK) for this page, used by flush to acquire write lock
    pid_id: u64,
}

impl MemPage {
    /// Returns the minimum WAL position across all records in this page.
    fn min_wal_pos(&self) -> Option<u64> {
        self.records.values().map(|(_, _, pos)| *pos).min()
    }
}

/// In-memory page store keyed by disk offset.
/// Holds all pending (unflushed) record operations per page.
/// Deduplicates by key (latest op wins). Sorted for efficient merge.
pub struct MemPageStore {
    pages: DashMap<usize, MemPage>,
    total_bytes: AtomicUsize,
}

impl MemPageStore {
    pub fn new() -> Self {
        Self {
            pages: DashMap::new(),
            total_bytes: AtomicUsize::new(0),
        }
    }

    /// Insert or update a record for a page.
    /// If the key already exists, the old value is replaced (deduplication).
    pub fn upsert(
        &self,
        page_offset: usize,
        key: &[u8],
        value: &[u8],
        op_type: OpType,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let new_bytes = key.len() + value.len();
        let mut entry = self.pages.entry(page_offset).or_insert_with(|| MemPage {
            records: BTreeMap::new(),
            pid_id,
        });
        let old_bytes = if let Some((old_val, _, _)) = entry.records.get(key) {
            key.len() + old_val.len()
        } else {
            0
        };
        entry
            .records
            .insert(key.to_vec(), (value.to_vec(), op_type, wal_pos));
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
            if let Some((value, op_type, _)) = page.records.get(key) {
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
    pub fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Returns number of pages with pending records.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Drain all pages, returning them with their sorted records.
    #[allow(dead_code)]
    pub(crate) fn drain_all(&self) -> Vec<(usize, PageRecords)> {
        let mut result = Vec::with_capacity(self.pages.len());
        self.pages.retain(|&page_offset, page| {
            let records: Vec<(Vec<u8>, Vec<u8>, OpType)> = page
                .records
                .iter()
                .map(|(k, (v, op, _))| (k.clone(), v.clone(), *op))
                .collect();
            result.push((page_offset, records));
            false // remove entry
        });
        self.total_bytes.store(0, Ordering::Relaxed);
        result
    }

    /// Search ALL pages for a key, returning the entry with the highest
    /// WAL position (most recent). Checks all pages because after splits,
    /// records may be on a different page than where traverse_to_leaf routes.
    /// O(N) where N = number of pages — only called on read miss.
    pub fn find_key(&self, key: &[u8]) -> Option<MemPageResult> {
        let mut best: Option<(u64, MemPageResult)> = None;
        for entry in self.pages.iter() {
            if let Some((value, op_type, wal_pos)) = entry.value().records.get(key) {
                let dominated = match &best {
                    Some((best_pos, _)) => *wal_pos <= *best_pos,
                    None => false,
                };
                if !dominated {
                    let result = match op_type {
                        OpType::Insert | OpType::Cache => MemPageResult::Found(value.clone()),
                        OpType::Delete | OpType::Phantom => MemPageResult::Deleted,
                    };
                    best = Some((*wal_pos, result));
                }
            }
        }
        best.map(|(_, r)| r)
    }

    /// Remove a specific key from a page in mem_pages.
    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) {
        if let Some(mut entry) = self.pages.get_mut(&page_offset) {
            if let Some((value, _, _)) = entry.records.remove(key) {
                let bytes = key.len() + value.len();
                self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
            }
        }
    }

    /// Remove a key from ALL pages. Used when a Delete is merged to the
    /// base page to clear any stale Inserts from prior eviction cycles.
    pub(crate) fn remove_key_all_pages(&self, key: &[u8]) {
        for mut entry in self.pages.iter_mut() {
            if let Some((value, _, _)) = entry.value_mut().records.remove(key) {
                let bytes = key.len() + value.len();
                self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
            }
        }
    }

    /// Remove a specific page (e.g., after merge-on-transition).
    #[allow(dead_code)]
    pub(crate) fn remove_page(&self, page_offset: usize) {
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            let bytes: usize = page
                .records
                .iter()
                .map(|(k, (v, _, _))| k.len() + v.len())
                .sum();
            self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Select up to `max_pages` pages for flushing, prioritizing pages
    /// with the lowest min WAL position. This ensures entries pinning
    /// the WAL safe_cursor get flushed first.
    ///
    /// Uses a bounded heap: O(N) scan with O(max_pages) heap, avoiding
    /// O(N log N) full sort. Total: O(N log K) where K = max_pages.
    /// Does NOT remove pages — use take_batch() after acquiring locks.
    #[allow(dead_code)]
    pub fn select_oldest(
        &self,
        max_pages: usize,
    ) -> Vec<(usize, u64, u64)> {
        use std::collections::BinaryHeap;

        // Max-heap of size max_pages. We keep the K smallest WAL positions
        // by evicting the largest whenever the heap exceeds K.
        let mut heap: BinaryHeap<(u64, usize, u64)> = BinaryHeap::with_capacity(max_pages.min(self.pages.len()).saturating_add(1));

        for entry in self.pages.iter() {
            let min_pos = entry.value().min_wal_pos().unwrap_or(0);
            let item = (min_pos, *entry.key(), entry.value().pid_id);
            if heap.len() < max_pages {
                heap.push(item);
            } else if let Some(&(top_pos, _, _)) = heap.peek() {
                if min_pos < top_pos {
                    heap.pop();
                    heap.push(item);
                }
            }
        }

        heap.into_iter()
            .map(|(wal_pos, page_offset, pid_id)| (page_offset, pid_id, wal_pos))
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

        // BTreeMap: take the first N keys (smallest).
        let keys_to_take: Vec<Vec<u8>> = entry
            .records
            .keys()
            .take(take_count)
            .cloned()
            .collect();

        for key in keys_to_take {
            if let Some((value, op, _wal_pos)) = entry.records.remove(&key) {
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
    #[allow(dead_code)]
    pub(crate) fn take_page(
        &self,
        page_offset: usize,
    ) -> Option<PageRecords> {
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            let bytes: usize = page
                .records
                .iter()
                .map(|(k, (v, _, _))| k.len() + v.len())
                .sum();
            self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);

            let records: PageRecords = page
                .records
                .into_iter()
                .map(|(k, (v, op, _))| (k, v, op))
                .collect();
            Some(records)
        } else {
            None
        }
    }

    /// Redistribute records from `old_page` to `new_page` based on a split key.
    /// Records with keys >= split_key are moved to new_page.
    /// Called after a page split to keep mem_pages consistent with the tree structure.
    pub(crate) fn redistribute(&self, old_page_offset: usize, new_page_offset: usize, new_pid_id: u64, split_key: &[u8]) {
        let mut entry = match self.pages.get_mut(&old_page_offset) {
            Some(e) => e,
            None => return, // No records for this page
        };

        // Collect keys that should move to the new page.
        let keys_to_move: Vec<Vec<u8>> = entry.records
            .range::<Vec<u8>, _>(split_key.to_vec()..)
            .map(|(k, _)| k.clone())
            .collect();

        if keys_to_move.is_empty() {
            return;
        }

        // Extract records to move.
        let mut to_move = Vec::with_capacity(keys_to_move.len());
        let mut bytes_moved = 0usize;
        for key in &keys_to_move {
            if let Some((value, op, wal_pos)) = entry.records.remove(key) {
                bytes_moved += key.len() + value.len();
                to_move.push((key.clone(), value, op, wal_pos));
            }
        }
        drop(entry);

        if bytes_moved > 0 {
            self.total_bytes.fetch_sub(bytes_moved, std::sync::atomic::Ordering::Relaxed);
        }

        // Insert into the new page.
        for (key, value, op, wal_pos) in to_move {
            self.upsert(new_page_offset, &key, &value, op, wal_pos, new_pid_id);
        }
    }

    /// Returns the minimum WAL position across all records in all pages.
    /// Returns None if the store is empty.
    /// Used by checkpoint to determine how far safe_cursor can advance.
    #[allow(dead_code)]
    pub fn min_oldest_lsn(&self) -> Option<u64> {
        self.pages
            .iter()
            .filter_map(|entry| entry.value().min_wal_pos())
            .min()
    }
}

/// Result of a lookup in MemPageStore.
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
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"delkey";
        let value = b"";

        store.upsert(page_offset, key, value, OpType::Delete, 1, 100);

        let result = store.get(page_offset, key).expect("Key should exist");
        match result {
            MemPageResult::Deleted => {}
            _ => panic!("Expected Deleted result"),
        }
    }

    #[test]
    fn test_mem_page_store_get_missing() {
        let store = MemPageStore::new();
        let page_offset = 0;
        let key = b"missing";

        let result = store.get(page_offset, key);
        assert!(result.is_none(), "Missing key should return None");
    }

    #[test]
    fn test_mem_page_store_remove_page() {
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
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 50, 100);
        store.upsert(1, b"k1", b"v1", OpType::Insert, 10, 101);
        store.upsert(2, b"k2", b"v2", OpType::Insert, 30, 102);

        let oldest = store.select_oldest(2);

        assert_eq!(oldest.len(), 2);
        // Should contain the 2 pages with lowest WAL positions (10, 30)
        let mut wal_positions: Vec<u64> = oldest.iter().map(|x| x.2).collect();
        wal_positions.sort();
        assert_eq!(wal_positions, vec![10, 30]);
    }

    #[test]
    fn test_mem_page_store_take_page() {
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
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);
        store.upsert(1, b"k1", b"v1", OpType::Insert, 50, 101);
        store.upsert(2, b"k2", b"v2", OpType::Insert, 75, 102);

        let min_lsn = store.min_oldest_lsn().expect("Should have values");
        assert_eq!(min_lsn, 50);
    }

    #[test]
    fn test_mem_page_store_min_oldest_lsn_advances_after_flush() {
        let store = MemPageStore::new();

        // Page 0: record at WAL pos 100
        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);
        // Page 1: record at WAL pos 50
        store.upsert(1, b"k1", b"v1", OpType::Insert, 50, 101);

        assert_eq!(store.min_oldest_lsn(), Some(50));

        // Flush page 1 (the oldest)
        store.take_page(1);

        // Now min should advance to 100
        assert_eq!(store.min_oldest_lsn(), Some(100));
    }

    #[test]
    fn test_mem_page_store_per_record_wal_pos() {
        let store = MemPageStore::new();

        // Add record with WAL pos 100
        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);
        // Add another record to same page with WAL pos 200
        store.upsert(0, b"k1", b"v1", OpType::Insert, 200, 100);

        // min should be 100 (oldest record)
        assert_eq!(store.min_oldest_lsn(), Some(100));

        // Take the oldest record (k0)
        let taken = store.take_batch(0, 1).unwrap();
        assert_eq!(taken.len(), 1);
        assert_eq!(&taken[0].0, b"k0");

        // Now min should advance to 200
        assert_eq!(store.min_oldest_lsn(), Some(200));
    }
}
