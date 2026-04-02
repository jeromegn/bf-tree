use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::nodes::leaf_node::OpType;
use crate::sync::{Mutex, RwLock};
use crate::utils::hash::{fx_hash_map, rapid_dash_map, FxHashMap, RapidDashMap};

#[derive(Clone)]
pub(crate) enum PointOverlayEntry {
    WalRef {
        wal_pos: u64,
        value_len: u32,
        op_type: OpType,
    },
    Inline {
        value: Vec<u8>,
        op_type: OpType,
    },
}

impl PointOverlayEntry {
    pub(crate) fn wal_pos(&self) -> Option<u64> {
        match self {
            Self::WalRef { wal_pos, .. } => Some(*wal_pos),
            Self::Inline { .. } => None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct PointOverlayQueuedWalRef {
    pub(crate) key: [u8; 8],
    pub(crate) wal_pos: u64,
    pub(crate) value_len: u32,
    pub(crate) op_type: OpType,
}

pub(crate) struct PointOverlayStore {
    inline_u64_entries: Vec<RwLock<FxHashMap<u64, PointOverlayEntry>>>,
    inline_u64_drain_queues: Vec<Mutex<VecDeque<PointOverlayQueuedWalRef>>>,
    inline_u64_drain_cursor: AtomicU64,
    entries: RapidDashMap<Vec<u8>, PointOverlayEntry>,
    entry_count: AtomicUsize,
    cached_min_wal_pos: AtomicU64,
    cached_min_dirty: AtomicBool,
}

const INLINE_U64_SHARD_COUNT: usize = 64;

impl PointOverlayStore {
    pub(crate) fn new() -> Self {
        Self {
            inline_u64_entries: (0..INLINE_U64_SHARD_COUNT)
                .map(|_| RwLock::new(fx_hash_map()))
                .collect(),
            inline_u64_drain_queues: (0..INLINE_U64_SHARD_COUNT)
                .map(|_| Mutex::new(VecDeque::new()))
                .collect(),
            inline_u64_drain_cursor: AtomicU64::new(0),
            entries: rapid_dash_map(),
            entry_count: AtomicUsize::new(0),
            cached_min_wal_pos: AtomicU64::new(u64::MAX),
            cached_min_dirty: AtomicBool::new(false),
        }
    }

    pub(crate) fn upsert_wal_ref(
        &self,
        key: &[u8],
        wal_pos: u64,
        value_len: usize,
        op_type: OpType,
    ) {
        if let Some(inline_key_bytes) = key_as_inline_bytes(key) {
            let inline_key = u64::from_le_bytes(inline_key_bytes);
            let shard_idx = inline_u64_shard(inline_key);
            let new_entry = PointOverlayEntry::WalRef {
                wal_pos,
                value_len: value_len as u32,
                op_type,
            };
            let old_wal_pos = {
                let mut shard = self.inline_u64_entries[shard_idx].write().unwrap();
                let old_entry = shard.insert(inline_key, new_entry);
                if old_entry.is_none() {
                    self.entry_count.fetch_add(1, Ordering::Relaxed);
                }
                old_entry.and_then(|entry| entry.wal_pos())
            };
            self.note_upsert(old_wal_pos, Some(wal_pos));
            self.inline_u64_drain_queues[shard_idx]
                .lock()
                .unwrap()
                .push_back(PointOverlayQueuedWalRef {
                    key: inline_key_bytes,
                    wal_pos,
                    value_len: value_len as u32,
                    op_type,
                });
            return;
        }

        let new_entry = PointOverlayEntry::WalRef {
            wal_pos,
            value_len: value_len as u32,
            op_type,
        };
        self.upsert_entry(key, new_entry);
    }

    pub(crate) fn upsert_inline(&self, key: &[u8], value: &[u8], op_type: OpType) {
        let new_entry = PointOverlayEntry::Inline {
            value: value.to_vec(),
            op_type,
        };
        self.upsert_entry(key, new_entry);
    }

    fn upsert_entry(&self, key: &[u8], new_entry: PointOverlayEntry) {
        if let Some(inline_key) = key_as_u64(key) {
            let new_wal_pos = new_entry.wal_pos();
            let mut shard = self.inline_u64_entries[inline_u64_shard(inline_key)]
                .write()
                .unwrap();
            let old_entry = shard.insert(inline_key, new_entry);
            if old_entry.is_none() {
                self.entry_count.fetch_add(1, Ordering::Relaxed);
            }
            let old_wal_pos = old_entry.and_then(|entry| entry.wal_pos());
            self.note_upsert(old_wal_pos, new_wal_pos);
            return;
        }

        match self.entries.entry(key.to_vec()) {
            dashmap::mapref::entry::Entry::Occupied(mut occupied) => {
                let old_wal_pos = occupied.get().wal_pos();
                occupied.insert(new_entry);
                self.note_upsert(old_wal_pos, occupied.get().wal_pos());
            }
            dashmap::mapref::entry::Entry::Vacant(vacant) => {
                self.entry_count.fetch_add(1, Ordering::Relaxed);
                self.note_upsert(None, new_entry.wal_pos());
                vacant.insert(new_entry);
            }
        }
    }

    pub(crate) fn get(&self, key: &[u8]) -> Option<PointOverlayEntry> {
        if let Some(inline_key) = key_as_u64(key) {
            let shard = self.inline_u64_entries[inline_u64_shard(inline_key)]
                .read()
                .unwrap();
            return shard.get(&inline_key).cloned();
        }

        Some(self.entries.get(key)?.clone())
    }

    pub(crate) fn entry_count(&self) -> usize {
        self.entry_count.load(Ordering::Acquire)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entry_count() == 0
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inline_u64_entries
            .iter()
            .map(|shard| {
                shard
                    .read()
                    .unwrap()
                    .values()
                    .map(|entry| resident_bytes(std::mem::size_of::<u64>(), entry))
                    .sum::<usize>()
            })
            .sum::<usize>()
            + self
                .entries
                .iter()
                .map(|entry| resident_bytes(entry.key().len(), entry.value()))
                .sum::<usize>()
    }

    pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
        if self.is_empty() {
            return None;
        }

        let cached = self.cached_min_wal_pos.load(Ordering::Relaxed);
        let dirty = self.cached_min_dirty.load(Ordering::Relaxed);
        if !dirty && cached != u64::MAX {
            return Some(cached);
        }

        let min = self
            .inline_u64_entries
            .iter()
            .flat_map(|shard| {
                let guard = shard.read().unwrap();
                guard
                    .values()
                    .filter_map(|entry| entry.wal_pos())
                    .collect::<Vec<_>>()
            })
            .chain(self.entries.iter().filter_map(|entry| entry.wal_pos()))
            .min()?;
        self.cached_min_wal_pos.store(min, Ordering::Relaxed);
        self.cached_min_dirty.store(false, Ordering::Relaxed);
        Some(min)
    }

    pub(crate) fn matches_wal_pos(&self, key: &[u8], wal_pos: u64) -> bool {
        if let Some(inline_key) = key_as_u64(key) {
            let shard = self.inline_u64_entries[inline_u64_shard(inline_key)]
                .read()
                .unwrap();
            return shard.get(&inline_key).and_then(|entry| entry.wal_pos()) == Some(wal_pos);
        }

        self.entries.get(key).and_then(|entry| entry.wal_pos()) == Some(wal_pos)
    }

    pub(crate) fn remove_if_wal_pos(&self, key: &[u8], wal_pos: u64) -> bool {
        if let Some(inline_key) = key_as_u64(key) {
            {
                let mut shard = self.inline_u64_entries[inline_u64_shard(inline_key)]
                    .write()
                    .unwrap();
                if shard.get(&inline_key).and_then(|entry| entry.wal_pos()) != Some(wal_pos) {
                    return false;
                }
                shard.remove(&inline_key);
            }
            self.entry_count.fetch_sub(1, Ordering::Relaxed);
            self.note_removed(wal_pos);
            return true;
        }

        match self.entries.entry(key.to_vec()) {
            dashmap::mapref::entry::Entry::Occupied(occupied) => {
                if occupied.get().wal_pos() != Some(wal_pos) {
                    return false;
                }
                occupied.remove();
                self.entry_count.fetch_sub(1, Ordering::Relaxed);
                self.note_removed(wal_pos);
                true
            }
            dashmap::mapref::entry::Entry::Vacant(_) => false,
        }
    }

    pub(crate) fn take_inline_wal_ref_batch(
        &self,
        max_records: usize,
    ) -> Vec<PointOverlayQueuedWalRef> {
        if max_records == 0 {
            return Vec::new();
        }

        let mut drained = Vec::with_capacity(max_records);
        let start = self.inline_u64_drain_cursor.fetch_add(1, Ordering::Relaxed) as usize;

        for offset in 0..INLINE_U64_SHARD_COUNT {
            let shard_idx = (start + offset) & (INLINE_U64_SHARD_COUNT - 1);
            let mut queue = self.inline_u64_drain_queues[shard_idx].lock().unwrap();
            while drained.len() < max_records {
                let Some(record) = queue.pop_front() else {
                    break;
                };
                drained.push(record);
            }
            if drained.len() >= max_records {
                break;
            }
        }

        drained
    }

    fn note_upsert(&self, old_wal_pos: Option<u64>, new_wal_pos: Option<u64>) {
        let cached = self.cached_min_wal_pos.load(Ordering::Relaxed);

        match (old_wal_pos, new_wal_pos) {
            (_, None) => {
                if old_wal_pos.is_some() && cached != u64::MAX {
                    self.cached_min_dirty.store(true, Ordering::Relaxed);
                }
            }
            (None, Some(new_wal_pos)) => {
                if cached == u64::MAX || new_wal_pos < cached {
                    self.cached_min_wal_pos
                        .store(new_wal_pos, Ordering::Relaxed);
                    self.cached_min_dirty.store(false, Ordering::Relaxed);
                }
            }
            (Some(old_wal_pos), Some(new_wal_pos)) => {
                if cached == u64::MAX || new_wal_pos < cached {
                    self.cached_min_wal_pos
                        .store(new_wal_pos, Ordering::Relaxed);
                    self.cached_min_dirty.store(false, Ordering::Relaxed);
                } else if old_wal_pos == cached && new_wal_pos > cached {
                    self.cached_min_dirty.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    fn note_removed(&self, removed_wal_pos: u64) {
        if self.is_empty() {
            self.cached_min_wal_pos.store(u64::MAX, Ordering::Relaxed);
            self.cached_min_dirty.store(false, Ordering::Relaxed);
            return;
        }

        if self.cached_min_wal_pos.load(Ordering::Relaxed) == removed_wal_pos {
            self.cached_min_dirty.store(true, Ordering::Relaxed);
        }
    }
}

fn key_as_u64(key: &[u8]) -> Option<u64> {
    let bytes = key_as_inline_bytes(key)?;
    Some(u64::from_le_bytes(bytes))
}

fn key_as_inline_bytes(key: &[u8]) -> Option<[u8; 8]> {
    key.try_into().ok()
}

fn inline_u64_shard(key: u64) -> usize {
    const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
    ((key.wrapping_mul(MIX)) as usize) & (INLINE_U64_SHARD_COUNT - 1)
}

const WAL_REF_ENTRY_BYTES: usize =
    std::mem::size_of::<u64>() + std::mem::size_of::<u32>() + std::mem::size_of::<OpType>();
const INLINE_ENTRY_BYTES: usize = std::mem::size_of::<Vec<u8>>() + std::mem::size_of::<OpType>();

fn resident_bytes(key_len: usize, entry: &PointOverlayEntry) -> usize {
    match entry {
        PointOverlayEntry::WalRef { .. } => key_len + WAL_REF_ENTRY_BYTES,
        PointOverlayEntry::Inline { value, .. } => key_len + value.len() + INLINE_ENTRY_BYTES,
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    #[test]
    fn point_overlay_returns_latest_value() {
        let overlay = PointOverlayStore::new();
        overlay.upsert_inline(b"k", b"v1", OpType::Insert);
        overlay.upsert_inline(b"k", b"v2", OpType::Insert);

        match overlay.get(b"k") {
            Some(PointOverlayEntry::Inline { value, op_type }) => {
                assert_eq!(value, b"v2");
                assert_eq!(op_type, OpType::Insert);
            }
            other => panic!("unexpected result: {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn point_overlay_preserves_delete_marker() {
        let overlay = PointOverlayStore::new();
        overlay.upsert_inline(b"k", b"v1", OpType::Insert);
        overlay.upsert_inline(b"k", b"", OpType::Delete);

        assert!(matches!(
            overlay.get(b"k"),
            Some(PointOverlayEntry::Inline {
                op_type: OpType::Delete,
                ..
            })
        ));
    }

    #[test]
    fn point_overlay_tracks_min_wal_pos_for_refs() {
        let overlay = PointOverlayStore::new();
        overlay.upsert_wal_ref(b"a", 40, 2, OpType::Insert);
        overlay.upsert_wal_ref(b"b", 12, 2, OpType::Insert);
        assert_eq!(overlay.min_oldest_lsn(), Some(12));
        overlay.upsert_wal_ref(b"b", 55, 2, OpType::Insert);
        assert_eq!(overlay.min_oldest_lsn(), Some(40));
    }

    #[test]
    fn point_overlay_inline_entries_do_not_pin_wal() {
        let overlay = PointOverlayStore::new();
        overlay.upsert_inline(b"k", b"v1", OpType::Insert);
        assert_eq!(overlay.min_oldest_lsn(), None);
    }

    #[test]
    fn point_overlay_remove_if_wal_pos_only_removes_matching_entry() {
        let overlay = PointOverlayStore::new();
        overlay.upsert_wal_ref(b"k", 10, 2, OpType::Insert);
        assert!(!overlay.remove_if_wal_pos(b"k", 9));
        assert!(overlay.matches_wal_pos(b"k", 10));
        assert!(overlay.remove_if_wal_pos(b"k", 10));
        assert!(overlay.get(b"k").is_none());
    }

    #[test]
    fn point_overlay_handles_u64_sized_keys_inline() {
        let overlay = PointOverlayStore::new();
        let key = 42u64.to_le_bytes();
        overlay.upsert_wal_ref(&key, 99, 4, OpType::Insert);

        match overlay.get(&key) {
            Some(PointOverlayEntry::WalRef {
                wal_pos,
                value_len,
                op_type,
            }) => {
                assert_eq!(wal_pos, 99);
                assert_eq!(value_len, 4);
                assert_eq!(op_type, OpType::Insert);
            }
            other => panic!("unexpected result: {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn point_overlay_tracks_min_wal_pos_for_u64_sized_keys() {
        let overlay = PointOverlayStore::new();
        let a = 1u64.to_le_bytes();
        let b = 2u64.to_le_bytes();
        overlay.upsert_wal_ref(&a, 40, 2, OpType::Insert);
        overlay.upsert_wal_ref(&b, 12, 2, OpType::Insert);
        assert_eq!(overlay.min_oldest_lsn(), Some(12));
        assert!(overlay.remove_if_wal_pos(&b, 12));
        assert_eq!(overlay.min_oldest_lsn(), Some(40));
    }
}
