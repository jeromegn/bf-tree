use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use dashmap::mapref::entry::Entry;
use dashmap::DashMap;

use crate::{
    mem_page_store::{MemPageResult, PageFragment, PageRecords},
    nodes::leaf_node::OpType,
};

#[derive(Clone, Copy)]
pub(crate) struct PageDeltaCandidate {
    pub(crate) page_offset: usize,
    pub(crate) min_wal_pos: u64,
    pub(crate) buffered_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct OldestIndexEntry {
    min_wal_pos: u64,
    page_offset: usize,
    version: u64,
}

struct PageDeltaChain {
    pid_id: u64,
    fragments: VecDeque<PageFragment>,
    buffered_bytes: usize,
    min_wal_pos: u64,
    version: u64,
    flush_inflight: AtomicBool,
}

impl PageDeltaChain {
    fn new(pid_id: u64, fragment: PageFragment) -> Self {
        let buffered_bytes = fragment.buffered_bytes();
        let min_wal_pos = fragment.min_wal_pos();
        let mut fragments = VecDeque::new();
        fragments.push_back(fragment);
        Self {
            pid_id,
            fragments,
            buffered_bytes,
            min_wal_pos,
            version: 0,
            flush_inflight: AtomicBool::new(false),
        }
    }

    fn append(&mut self, pid_id: u64, fragment: PageFragment) {
        self.pid_id = pid_id;
        self.buffered_bytes = self
            .buffered_bytes
            .saturating_add(fragment.buffered_bytes());
        self.min_wal_pos = self.min_wal_pos.min(fragment.min_wal_pos());
        self.fragments.push_back(fragment);
        self.version = self.version.wrapping_add(1);
    }

    fn replace_with_records(&mut self, pid_id: u64, records: PageRecords) {
        self.pid_id = pid_id;
        self.fragments.clear();
        self.buffered_bytes = 0;
        self.min_wal_pos = u64::MAX;
        self.version = self.version.wrapping_add(1);
        if let Some(fragment) = PageFragment::from_page_records(records) {
            self.buffered_bytes = fragment.buffered_bytes();
            self.min_wal_pos = fragment.min_wal_pos();
            self.fragments.push_back(fragment);
        }
    }

    fn get(&self, key: &[u8]) -> Option<MemPageResult> {
        for fragment in self.fragments.iter().rev() {
            if let Some(result) = fragment.get(key) {
                return Some(result);
            }
        }
        None
    }

    fn snapshot_page(&self) -> PageRecords {
        let mut merged = BTreeMap::<Vec<u8>, (Vec<u8>, OpType, u64)>::new();
        for fragment in &self.fragments {
            for (key, value, op_type, wal_pos) in fragment.clone().into_page_records() {
                merged.insert(key, (value, op_type, wal_pos));
            }
        }
        merged
            .into_iter()
            .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
            .collect()
    }

    fn is_empty(&self) -> bool {
        self.fragments.is_empty()
    }
}

pub(crate) struct PageDeltaLog {
    pages: DashMap<usize, PageDeltaChain>,
    oldest_index: Mutex<BinaryHeap<Reverse<OldestIndexEntry>>>,
    total_bytes: AtomicUsize,
    total_pages: AtomicUsize,
}

impl PageDeltaLog {
    pub(crate) fn new() -> Self {
        Self {
            pages: DashMap::new(),
            oldest_index: Mutex::new(BinaryHeap::new()),
            total_bytes: AtomicUsize::new(0),
            total_pages: AtomicUsize::new(0),
        }
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn page_count(&self) -> usize {
        self.total_pages.load(Ordering::Relaxed)
    }

    pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
        self.oldest_index_candidate(true, true)
            .map(|candidate| candidate.min_wal_pos)
    }

    pub(crate) fn append_fragment(&self, page_offset: usize, pid_id: u64, fragment: PageFragment) {
        if fragment.is_empty() {
            return;
        }

        let bytes = fragment.buffered_bytes();
        let mut enqueue_oldest = None;
        match self.pages.entry(page_offset) {
            Entry::Occupied(mut entry) => {
                let chain = entry.get_mut();
                let old_min_wal = chain.min_wal_pos;
                chain.append(pid_id, fragment);
                if chain.min_wal_pos != old_min_wal {
                    enqueue_oldest = Some(OldestIndexEntry {
                        min_wal_pos: chain.min_wal_pos,
                        page_offset,
                        version: chain.version,
                    });
                }
                self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
            Entry::Vacant(entry) => {
                let min_wal_pos = fragment.min_wal_pos();
                entry.insert(PageDeltaChain::new(pid_id, fragment));
                self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
                self.total_pages.fetch_add(1, Ordering::Relaxed);
                enqueue_oldest = Some(OldestIndexEntry {
                    min_wal_pos,
                    page_offset,
                    version: 0,
                });
            }
        }
        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }
    }

    pub(crate) fn append_page_records(
        &self,
        page_offset: usize,
        pid_id: u64,
        records: PageRecords,
    ) -> usize {
        let count = records.len();
        if let Some(fragment) = PageFragment::from_page_records(records) {
            self.append_fragment(page_offset, pid_id, fragment);
        }
        count
    }

    pub(crate) fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        self.pages.get(&page_offset).and_then(|page| page.get(key))
    }

    pub(crate) fn snapshot_page(&self, page_offset: usize) -> Option<PageRecords> {
        self.pages.get(&page_offset).map(|page| page.snapshot_page())
    }

    pub(crate) fn try_acquire_page(&self, page_offset: usize) -> bool {
        self.pages
            .get(&page_offset)
            .map(|page| {
                page.flush_inflight
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            })
            .unwrap_or(false)
    }

    pub(crate) fn snapshot_page_for_flush(
        &self,
        page_offset: usize,
    ) -> Option<(u64, u64, u64, PageRecords)> {
        let page = self.pages.get(&page_offset)?;
        if !page.flush_inflight.load(Ordering::Acquire) {
            return None;
        }
        Some((page.pid_id, page.version, page.min_wal_pos, page.snapshot_page()))
    }

    pub(crate) fn finish_flush(
        &self,
        page_offset: usize,
        expected_version: u64,
        pid_id: u64,
        remaining: PageRecords,
    ) {
        let Some(mut entry) = self.pages.get_mut(&page_offset) else {
            return;
        };
        let mut enqueue_oldest = None;

        if entry.version != expected_version {
            if entry.is_empty() {
                entry.flush_inflight.store(false, Ordering::Release);
                drop(entry);
                self.remove_empty_page(page_offset);
                return;
            }
            if !remaining.is_empty() {
                let merged = Self::merge_records_prefer_newer(remaining, entry.snapshot_page());
                let old_bytes = entry.buffered_bytes;
                let current_pid_id = entry.pid_id;
                entry.replace_with_records(current_pid_id, merged);
                let new_bytes = entry.buffered_bytes;
                Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
            }
            entry.flush_inflight.store(false, Ordering::Release);
            if !entry.is_empty() {
                enqueue_oldest = Some(OldestIndexEntry {
                    min_wal_pos: entry.min_wal_pos,
                    page_offset,
                    version: entry.version,
                });
            }
            drop(entry);
            if let Some(oldest_entry) = enqueue_oldest {
                self.push_oldest_index(oldest_entry);
            }
            return;
        }

        let old_bytes = entry.buffered_bytes;
        entry.replace_with_records(pid_id, remaining);
        let new_bytes = entry.buffered_bytes;
        entry.flush_inflight.store(false, Ordering::Release);
        Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
        let should_remove = entry.is_empty();
        if !should_remove {
            enqueue_oldest = Some(OldestIndexEntry {
                min_wal_pos: entry.min_wal_pos,
                page_offset,
                version: entry.version,
            });
        }
        drop(entry);

        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }

        if should_remove {
            self.remove_empty_page(page_offset);
        }
    }

    pub(crate) fn replace_page_records(
        &self,
        page_offset: usize,
        pid_id: u64,
        records: PageRecords,
    ) {
        let mut enqueue_oldest = None;
        match self.pages.entry(page_offset) {
            Entry::Occupied(mut entry) => {
                let chain = entry.get_mut();
                let old_bytes = chain.buffered_bytes;
                chain.replace_with_records(pid_id, records);
                let new_bytes = chain.buffered_bytes;
                Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
                let should_remove =
                    chain.is_empty() && !chain.flush_inflight.load(Ordering::Acquire);
                if !should_remove {
                    enqueue_oldest = Some(OldestIndexEntry {
                        min_wal_pos: chain.min_wal_pos,
                        page_offset,
                        version: chain.version,
                    });
                }
                drop(entry);
                if should_remove {
                    self.remove_empty_page(page_offset);
                }
            }
            Entry::Vacant(entry) => {
                if let Some(fragment) = PageFragment::from_page_records(records) {
                    let bytes = fragment.buffered_bytes();
                    let min_wal_pos = fragment.min_wal_pos();
                    entry.insert(PageDeltaChain::new(pid_id, fragment));
                    self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
                    self.total_pages.fetch_add(1, Ordering::Relaxed);
                    enqueue_oldest = Some(OldestIndexEntry {
                        min_wal_pos,
                        page_offset,
                        version: 0,
                    });
                }
            }
        }
        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }
    }

    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let Some(mut entry) = self.pages.get_mut(&page_offset) else {
            return false;
        };
        let pid_id = entry.pid_id;
        let mut records = entry.snapshot_page();
        let before = records.len();
        records.retain(|(existing_key, _, _, _)| existing_key.as_slice() != key);
        if records.len() == before {
            return false;
        }
        let old_bytes = entry.buffered_bytes;
        entry.replace_with_records(pid_id, records);
        let new_bytes = entry.buffered_bytes;
        Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
        let should_remove =
            entry.is_empty() && !entry.flush_inflight.load(Ordering::Acquire);
        let enqueue_oldest = (!should_remove).then_some(OldestIndexEntry {
            min_wal_pos: entry.min_wal_pos,
            page_offset,
            version: entry.version,
        });
        drop(entry);
        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }
        if should_remove {
            self.remove_empty_page(page_offset);
        }
        true
    }

    pub(crate) fn redistribute(
        &self,
        old_page_offset: usize,
        new_page_offset: usize,
        new_pid_id: u64,
        split_key: &[u8],
    ) {
        let Some(old_records) = self.snapshot_page(old_page_offset) else {
            return;
        };

        let mut stay = Vec::new();
        let mut move_to_new = self.snapshot_page(new_page_offset).unwrap_or_default();
        for record in old_records {
            if record.0.as_slice() >= split_key {
                move_to_new.push(record);
            } else {
                stay.push(record);
            }
        }

        let old_pid_id = self.page_pid(old_page_offset).unwrap_or(old_page_offset as u64);
        self.replace_page_records(old_page_offset, old_pid_id, stay);
        self.replace_page_records(new_page_offset, new_pid_id, move_to_new);
    }

    pub(crate) fn select_oldest_candidate(&self) -> Option<PageDeltaCandidate> {
        self.oldest_index_candidate(false, false)
    }

    pub(crate) fn select_largest_candidate(&self) -> Option<PageDeltaCandidate> {
        self.pages
            .iter()
            .filter(|entry| !entry.value().flush_inflight.load(Ordering::Acquire))
            .map(|entry| PageDeltaCandidate {
                page_offset: *entry.key(),
                min_wal_pos: entry.value().min_wal_pos,
                buffered_bytes: entry.value().buffered_bytes,
            })
            .max_by(|a, b| {
                a.buffered_bytes
                    .cmp(&b.buffered_bytes)
                    .then_with(|| b.page_offset.cmp(&a.page_offset))
            })
    }

    pub(crate) fn select_smallest_candidate(&self) -> Option<PageDeltaCandidate> {
        self.pages
            .iter()
            .filter(|entry| !entry.value().flush_inflight.load(Ordering::Acquire))
            .map(|entry| PageDeltaCandidate {
                page_offset: *entry.key(),
                min_wal_pos: entry.value().min_wal_pos,
                buffered_bytes: entry.value().buffered_bytes,
            })
            .min_by(|a, b| {
                a.buffered_bytes
                    .cmp(&b.buffered_bytes)
                    .then_with(|| a.page_offset.cmp(&b.page_offset))
            })
    }

    fn page_pid(&self, page_offset: usize) -> Option<u64> {
        self.pages.get(&page_offset).map(|page| page.pid_id)
    }

    fn push_oldest_index(&self, entry: OldestIndexEntry) {
        let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
        oldest_index.push(Reverse(entry));
    }

    fn oldest_index_candidate(
        &self,
        include_inflight: bool,
        requeue_valid_entry: bool,
    ) -> Option<PageDeltaCandidate> {
        loop {
            let entry = {
                let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
                oldest_index.pop().map(|Reverse(entry)| entry)
            }?;

            let Some(chain) = self.pages.get(&entry.page_offset) else {
                continue;
            };
            if chain.is_empty()
                || chain.version != entry.version
                || chain.min_wal_pos != entry.min_wal_pos
            {
                continue;
            }
            if !include_inflight && chain.flush_inflight.load(Ordering::Acquire) {
                continue;
            }

            let candidate = PageDeltaCandidate {
                page_offset: entry.page_offset,
                min_wal_pos: chain.min_wal_pos,
                buffered_bytes: chain.buffered_bytes,
            };
            drop(chain);

            if requeue_valid_entry {
                self.push_oldest_index(entry);
            }

            return Some(candidate);
        }
    }

    fn remove_empty_page(&self, page_offset: usize) {
        let should_remove = self
            .pages
            .get(&page_offset)
            .map(|page| page.is_empty() && !page.flush_inflight.load(Ordering::Acquire))
            .unwrap_or(false);
        if should_remove && self.pages.remove(&page_offset).is_some() {
            self.total_pages.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn apply_total_bytes_delta(total_bytes: &AtomicUsize, old_bytes: usize, new_bytes: usize) {
        match new_bytes.cmp(&old_bytes) {
            std::cmp::Ordering::Less => {
                total_bytes.fetch_sub(old_bytes - new_bytes, Ordering::Relaxed);
            }
            std::cmp::Ordering::Greater => {
                total_bytes.fetch_add(new_bytes - old_bytes, Ordering::Relaxed);
            }
            std::cmp::Ordering::Equal => {}
        }
    }

    fn merge_records_prefer_newer(older: PageRecords, newer: PageRecords) -> PageRecords {
        let mut merged = BTreeMap::<Vec<u8>, (Vec<u8>, OpType, u64)>::new();
        for (key, value, op_type, wal_pos) in older {
            merged.insert(key, (value, op_type, wal_pos));
        }
        for (key, value, op_type, wal_pos) in newer {
            merged.insert(key, (value, op_type, wal_pos));
        }
        merged
            .into_iter()
            .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::PageDeltaLog;
    use crate::nodes::leaf_node::OpType;

    #[test]
    fn page_delta_log_get_prefers_newest_fragment() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            7,
            7,
            vec![(b"k".to_vec(), b"old".to_vec(), OpType::Insert, 10)],
        );
        log.append_page_records(
            7,
            7,
            vec![(b"k".to_vec(), b"new".to_vec(), OpType::Insert, 20)],
        );

        let result = log.get(7, b"k").expect("key should be present");
        match result {
            crate::mem_page_store::MemPageResult::Found(value) => {
                assert_eq!(value, b"new".to_vec());
            }
            _ => panic!("expected found value"),
        }
    }

    #[test]
    fn page_delta_log_redistribute_moves_split_keys() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            11,
            11,
            vec![
                (b"a".to_vec(), b"1".to_vec(), OpType::Insert, 1),
                (b"z".to_vec(), b"2".to_vec(), OpType::Insert, 2),
            ],
        );

        log.redistribute(11, 12, 12, b"m");

        let old_page = log.snapshot_page(11).expect("old page should remain");
        let new_page = log.snapshot_page(12).expect("new page should exist");
        assert_eq!(old_page.len(), 1);
        assert_eq!(old_page[0].0, b"a".to_vec());
        assert_eq!(new_page.len(), 1);
        assert_eq!(new_page[0].0, b"z".to_vec());
    }

    #[test]
    fn finish_flush_version_mismatch_keeps_newer_page_state() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            7,
            7,
            vec![
                (b"a".to_vec(), b"old-a".to_vec(), OpType::Insert, 10),
                (b"b".to_vec(), b"old-b".to_vec(), OpType::Insert, 11),
            ],
        );

        assert!(log.try_acquire_page(7));
        let (pid_id, version, _, _) = log
            .snapshot_page_for_flush(7)
            .expect("page should be snapshot-able");

        log.append_page_records(
            7,
            7,
            vec![
                (b"a".to_vec(), b"new-a".to_vec(), OpType::Insert, 20),
                (b"c".to_vec(), b"new-c".to_vec(), OpType::Insert, 21),
            ],
        );

        log.finish_flush(
            7,
            version,
            pid_id,
            vec![
                (b"a".to_vec(), b"old-a".to_vec(), OpType::Insert, 10),
                (b"b".to_vec(), b"old-b".to_vec(), OpType::Insert, 11),
            ],
        );

        let page = log.snapshot_page(7).expect("page should still exist");
        let mut by_key = BTreeMap::new();
        for (key, value, _, wal_pos) in page {
            by_key.insert(key, (value, wal_pos));
        }

        assert_eq!(by_key.len(), 3);
        assert_eq!(by_key.get(b"a".as_slice()).unwrap().0, b"new-a".to_vec());
        assert_eq!(by_key.get(b"b".as_slice()).unwrap().0, b"old-b".to_vec());
        assert_eq!(by_key.get(b"c".as_slice()).unwrap().0, b"new-c".to_vec());
    }

    #[test]
    fn finish_flush_version_mismatch_does_not_restore_removed_page() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            9,
            9,
            vec![(b"k".to_vec(), b"v".to_vec(), OpType::Insert, 10)],
        );

        assert!(log.try_acquire_page(9));
        let (pid_id, version, _, _) = log
            .snapshot_page_for_flush(9)
            .expect("page should be snapshot-able");

        log.replace_page_records(9, 9, Vec::new());
        log.finish_flush(
            9,
            version,
            pid_id,
            vec![(b"k".to_vec(), b"v".to_vec(), OpType::Insert, 10)],
        );

        assert!(log.snapshot_page(9).is_none());
        assert_eq!(log.page_count(), 0);
        assert!(log.min_oldest_lsn().is_none());
    }
}
