use std::cmp::Reverse;
use std::collections::{hash_map::Entry, BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::Mutex;

use crate::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use crate::utils::hash::{fx_hash_map, FxHashMap, RapidHashSet};

use crate::{
    mem_page_store::{MemPageResult, PageFragment, PageFragmentPrune, PageRecords},
    nodes::leaf_node::OpType,
    value_log::ValueLog,
    wal::WriteAheadLog,
};

#[derive(Clone, Copy)]
pub(crate) struct PageDeltaCandidate {
    pub(crate) page_offset: usize,
    pub(crate) min_wal_pos: u64,
    pub(crate) max_wal_pos: u64,
    pub(crate) buffered_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct OldestIndexEntry {
    min_wal_pos: u64,
    page_offset: usize,
    version: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LargestBufferedIndexEntry {
    buffered_bytes: usize,
    page_offset: usize,
    version: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SmallestBufferedIndexEntry {
    buffered_bytes: usize,
    page_offset: usize,
    version: u64,
}

enum PageFragmentList {
    Empty,
    One([PageFragment; 1]),
    Two([PageFragment; 2]),
    Many(Vec<PageFragment>),
}

impl PageFragmentList {
    fn new(fragment: PageFragment) -> Self {
        Self::One([fragment])
    }

    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Two(_) => 2,
            Self::Many(fragments) => fragments.len(),
        }
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    fn as_slice(&self) -> &[PageFragment] {
        match self {
            Self::Empty => &[],
            Self::One(fragments) => &fragments[..],
            Self::Two(fragments) => &fragments[..],
            Self::Many(fragments) => fragments.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [PageFragment] {
        match self {
            Self::Empty => &mut [],
            Self::One(fragments) => &mut fragments[..],
            Self::Two(fragments) => &mut fragments[..],
            Self::Many(fragments) => fragments.as_mut_slice(),
        }
    }

    fn clear(&mut self) {
        *self = Self::Empty;
    }

    fn push_back(&mut self, fragment: PageFragment) {
        let next = match std::mem::replace(self, Self::Empty) {
            Self::Empty => Self::One([fragment]),
            Self::One([first]) => Self::Two([first, fragment]),
            Self::Two([first, second]) => Self::Many(vec![first, second, fragment]),
            Self::Many(mut fragments) => {
                fragments.push(fragment);
                Self::Many(fragments)
            }
        };
        *self = next;
    }

    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = PageFragment>,
    {
        let mut iter = iter.into_iter();
        match (iter.next(), iter.next(), iter.next()) {
            (None, _, _) => Self::Empty,
            (Some(first), None, _) => Self::One([first]),
            (Some(first), Some(second), None) => Self::Two([first, second]),
            (Some(first), Some(second), Some(third)) => {
                let mut fragments = Vec::with_capacity(4);
                fragments.push(first);
                fragments.push(second);
                fragments.push(third);
                fragments.extend(iter);
                Self::Many(fragments)
            }
        }
    }

    fn retain_non_empty(&mut self) {
        let old = std::mem::replace(self, Self::Empty);
        *self = Self::from_iter(
            old.into_vec()
                .into_iter()
                .filter(|fragment| !fragment.is_empty()),
        );
    }

    fn into_vec(self) -> Vec<PageFragment> {
        match self {
            Self::Empty => Vec::new(),
            Self::One([fragment]) => vec![fragment],
            Self::Two([first, second]) => vec![first, second],
            Self::Many(fragments) => fragments,
        }
    }
}

struct PageDeltaChain {
    pid_id: u64,
    fragments: PageFragmentList,
    buffered_bytes: usize,
    min_wal_pos: u64,
    max_wal_pos: u64,
    version: u64,
}

#[derive(Clone, Copy)]
struct PageDeltaEntrySnapshot {
    version: u64,
    min_wal_pos: u64,
    max_wal_pos: u64,
    buffered_bytes: usize,
}

struct PageDeltaEntry {
    chain: RwLock<PageDeltaChain>,
    flush_inflight: AtomicBool,
    candidate_seq: AtomicU64,
    candidate_present: AtomicBool,
    candidate_version: AtomicU64,
    candidate_min_wal_pos: AtomicU64,
    candidate_max_wal_pos: AtomicU64,
    candidate_buffered_bytes: AtomicUsize,
}

#[derive(Clone, Copy, Debug, Default)]
struct PageDeltaAppendStats {
    pruned_bytes: usize,
    pruned_records: usize,
    offloaded_value_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PageDeltaLogStatsSnapshot {
    pub(crate) total_bytes: usize,
    pub(crate) total_pages: usize,
    pub(crate) total_fragments: usize,
    pub(crate) oldest_index_entries: usize,
    pub(crate) stacked_pages: usize,
    pub(crate) max_fragments_per_page: usize,
    pub(crate) max_page_bytes: usize,
    pub(crate) max_page_fragments: usize,
    pub(crate) resident_key_bytes: usize,
    pub(crate) resident_value_bytes: usize,
    pub(crate) wal_backed_value_bytes: usize,
    pub(crate) wal_backed_fragments: usize,
    pub(crate) value_log_backed_value_bytes: usize,
    pub(crate) value_log_backed_fragments: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PageDeltaLogPruneWindow {
    pub(crate) pruned_bytes: u64,
    pub(crate) pruned_records: u64,
}

impl PageDeltaChain {
    const INLINE_FRAGMENT_WINDOW: usize = 2;

    fn new(pid_id: u64, fragment: PageFragment) -> Self {
        let buffered_bytes = fragment.buffered_bytes();
        let min_wal_pos = fragment.min_wal_pos();
        let max_wal_pos = fragment.max_wal_pos();
        Self {
            pid_id,
            fragments: PageFragmentList::new(fragment),
            buffered_bytes,
            min_wal_pos,
            max_wal_pos,
            version: 0,
        }
    }

    fn append(
        &mut self,
        pid_id: u64,
        fragment: PageFragment,
        wal: Option<&WriteAheadLog>,
        value_log: Option<&ValueLog>,
        value_log_threshold: usize,
    ) -> PageDeltaAppendStats {
        self.pid_id = pid_id;
        let old_resident_bytes = self.buffered_bytes;
        let shadowed_keys = fragment.key_set();
        let incoming_bytes = fragment.buffered_bytes();
        self.buffered_bytes = self.buffered_bytes.saturating_add(incoming_bytes);
        self.fragments.push_back(fragment);
        let mut pruned = PageFragmentPrune::default();
        if !shadowed_keys.is_empty() {
            pruned = self.prune_shadowed_from_older_fragments(&shadowed_keys);
        }
        self.offload_older_fragments(wal, value_log, value_log_threshold);
        self.recompute_buffered_bytes();
        self.recompute_min_wal_pos();
        self.recompute_max_wal_pos();
        self.version = self.version.wrapping_add(1);
        let offloaded_value_bytes = old_resident_bytes
            .saturating_add(incoming_bytes)
            .saturating_sub(pruned.removed_bytes)
            .saturating_sub(self.buffered_bytes);
        PageDeltaAppendStats {
            pruned_bytes: pruned.removed_bytes,
            pruned_records: pruned.removed_records,
            offloaded_value_bytes,
        }
    }

    fn replace_with_records(&mut self, pid_id: u64, records: PageRecords) {
        self.pid_id = pid_id;
        self.fragments.clear();
        self.buffered_bytes = 0;
        self.min_wal_pos = u64::MAX;
        self.max_wal_pos = 0;
        self.version = self.version.wrapping_add(1);
        if let Some(fragment) = PageFragment::from_page_records(records) {
            self.buffered_bytes = fragment.buffered_bytes();
            self.min_wal_pos = fragment.min_wal_pos();
            self.max_wal_pos = fragment.max_wal_pos();
            self.fragments.push_back(fragment);
        }
    }

    fn get(&self, key: &[u8]) -> Option<MemPageResult> {
        for fragment in self.fragments.as_slice().iter().rev() {
            if let Some(result) = fragment.get(key) {
                return Some(result);
            }
        }
        None
    }

    fn snapshot_page(
        &self,
        wal: Option<&WriteAheadLog>,
        value_log: Option<&ValueLog>,
    ) -> PageRecords {
        let mut merged = BTreeMap::<Vec<u8>, (crate::value_log::StoredValue, OpType, u64)>::new();
        for fragment in self.fragments.as_slice() {
            for (key, value, op_type, wal_pos) in fragment.materialize_records(wal, value_log) {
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

    fn recompute_min_wal_pos(&mut self) {
        self.min_wal_pos = self
            .fragments
            .as_slice()
            .iter()
            .map(PageFragment::min_wal_pos)
            .min()
            .unwrap_or(u64::MAX);
    }

    fn recompute_max_wal_pos(&mut self) {
        self.max_wal_pos = self
            .fragments
            .as_slice()
            .iter()
            .map(PageFragment::max_wal_pos)
            .max()
            .unwrap_or(0);
    }

    fn recompute_buffered_bytes(&mut self) {
        self.buffered_bytes = self
            .fragments
            .as_slice()
            .iter()
            .map(PageFragment::buffered_bytes)
            .sum();
    }

    fn prune_shadowed_from_older_fragments(
        &mut self,
        shadowed_keys: &RapidHashSet<Vec<u8>>,
    ) -> PageFragmentPrune {
        if self.fragments.len() <= 1 || shadowed_keys.is_empty() {
            return PageFragmentPrune::default();
        }

        let newest_index = self.fragments.len() - 1;
        let mut pruned = PageFragmentPrune::default();
        for (idx, fragment) in self.fragments.as_mut_slice().iter_mut().enumerate() {
            if idx == newest_index {
                continue;
            }
            let fragment_pruned = fragment.prune_shadowed(shadowed_keys);
            pruned.removed_bytes = pruned
                .removed_bytes
                .saturating_add(fragment_pruned.removed_bytes);
            pruned.removed_records = pruned
                .removed_records
                .saturating_add(fragment_pruned.removed_records);
        }
        self.buffered_bytes = self.buffered_bytes.saturating_sub(pruned.removed_bytes);
        self.fragments.retain_non_empty();
        pruned
    }

    fn offload_older_fragments(
        &mut self,
        wal: Option<&WriteAheadLog>,
        value_log: Option<&ValueLog>,
        value_log_threshold: usize,
    ) {
        if self.fragments.len() <= Self::INLINE_FRAGMENT_WINDOW {
            return;
        }
        let inline_start = self
            .fragments
            .len()
            .saturating_sub(Self::INLINE_FRAGMENT_WINDOW);
        for (idx, fragment) in self.fragments.as_mut_slice().iter_mut().enumerate() {
            if idx >= inline_start {
                continue;
            }
            if value_log_threshold != usize::MAX && fragment.max_value_len() >= value_log_threshold
            {
                if let Some(value_log) = value_log {
                    fragment.ensure_values_value_log_backed(value_log);
                    continue;
                }
            }
            if let Some(wal) = wal {
                // When WAL pressure is already high, writing page-delta value blobs
                // back into the WAL can deadlock foreground writers and background
                // checkpoint/eviction loops on the same full budget. Keep those
                // older fragments inline until checkpoint makes progress instead.
                if wal.used_bytes() >= wal.checkpoint_pressure_start() {
                    continue;
                }
                fragment.ensure_values_wal_backed(wal);
            }
        }
    }

    fn remove_key(&mut self, key: &[u8]) -> PageFragmentPrune {
        if self.fragments.is_empty() {
            return PageFragmentPrune::default();
        }

        let mut pruned = PageFragmentPrune::default();
        for fragment in self.fragments.as_mut_slice().iter_mut() {
            let fragment_pruned = fragment.remove_key(key);
            pruned.removed_bytes = pruned
                .removed_bytes
                .saturating_add(fragment_pruned.removed_bytes);
            pruned.removed_records = pruned
                .removed_records
                .saturating_add(fragment_pruned.removed_records);
        }

        if pruned.removed_records == 0 {
            return pruned;
        }

        self.fragments.retain_non_empty();
        self.buffered_bytes = self.buffered_bytes.saturating_sub(pruned.removed_bytes);
        self.recompute_buffered_bytes();
        self.recompute_min_wal_pos();
        self.recompute_max_wal_pos();
        self.version = self.version.wrapping_add(1);
        pruned
    }
}

impl PageDeltaEntrySnapshot {
    fn from_chain(chain: &PageDeltaChain) -> Option<Self> {
        (!chain.is_empty()).then_some(Self {
            version: chain.version,
            min_wal_pos: chain.min_wal_pos,
            max_wal_pos: chain.max_wal_pos,
            buffered_bytes: chain.buffered_bytes,
        })
    }

    fn candidate(self, page_offset: usize) -> PageDeltaCandidate {
        PageDeltaCandidate {
            page_offset,
            min_wal_pos: self.min_wal_pos,
            max_wal_pos: self.max_wal_pos,
            buffered_bytes: self.buffered_bytes,
        }
    }

    fn oldest_index_entry(self, page_offset: usize) -> OldestIndexEntry {
        OldestIndexEntry {
            min_wal_pos: self.min_wal_pos,
            page_offset,
            version: self.version,
        }
    }

    fn largest_buffered_index_entry(self, page_offset: usize) -> Option<LargestBufferedIndexEntry> {
        (self.buffered_bytes > 0).then_some(LargestBufferedIndexEntry {
            buffered_bytes: self.buffered_bytes,
            page_offset,
            version: self.version,
        })
    }

    fn smallest_buffered_index_entry(
        self,
        page_offset: usize,
    ) -> Option<SmallestBufferedIndexEntry> {
        (self.buffered_bytes > 0).then_some(SmallestBufferedIndexEntry {
            buffered_bytes: self.buffered_bytes,
            page_offset,
            version: self.version,
        })
    }
}

impl Ord for LargestBufferedIndexEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.buffered_bytes
            .cmp(&other.buffered_bytes)
            .then_with(|| other.page_offset.cmp(&self.page_offset))
            .then_with(|| self.version.cmp(&other.version))
    }
}

impl PartialOrd for LargestBufferedIndexEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SmallestBufferedIndexEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.buffered_bytes
            .cmp(&other.buffered_bytes)
            .then_with(|| self.page_offset.cmp(&other.page_offset))
            .then_with(|| self.version.cmp(&other.version))
    }
}

impl PartialOrd for SmallestBufferedIndexEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PageDeltaEntry {
    fn new(pid_id: u64, fragment: PageFragment) -> Self {
        let chain = PageDeltaChain::new(pid_id, fragment);
        let snapshot = PageDeltaEntrySnapshot::from_chain(&chain);
        Self {
            chain: RwLock::new(chain),
            flush_inflight: AtomicBool::new(false),
            candidate_seq: AtomicU64::new(0),
            candidate_present: AtomicBool::new(snapshot.is_some()),
            candidate_version: AtomicU64::new(snapshot.map_or(0, |snapshot| snapshot.version)),
            candidate_min_wal_pos: AtomicU64::new(
                snapshot.map_or(u64::MAX, |snapshot| snapshot.min_wal_pos),
            ),
            candidate_max_wal_pos: AtomicU64::new(
                snapshot.map_or(0, |snapshot| snapshot.max_wal_pos),
            ),
            candidate_buffered_bytes: AtomicUsize::new(
                snapshot.map_or(0, |snapshot| snapshot.buffered_bytes),
            ),
        }
    }

    fn get(&self, key: &[u8]) -> Option<MemPageResult> {
        self.chain
            .read()
            .expect("page-delta entry poisoned")
            .get(key)
    }

    fn snapshot_page(
        &self,
        wal: Option<&WriteAheadLog>,
        value_log: Option<&ValueLog>,
    ) -> PageRecords {
        self.chain
            .read()
            .expect("page-delta entry poisoned")
            .snapshot_page(wal, value_log)
    }

    fn try_acquire_flush(&self) -> bool {
        self.flush_inflight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn snapshot_page_for_flush(
        &self,
        wal: Option<&WriteAheadLog>,
        value_log: Option<&ValueLog>,
    ) -> Option<(u64, u64, u64, PageRecords)> {
        if !self.flush_inflight.load(Ordering::Acquire) {
            return None;
        }
        let chain = self.chain.read().expect("page-delta entry poisoned");
        Some((
            chain.pid_id,
            chain.version,
            chain.min_wal_pos,
            chain.snapshot_page(wal, value_log),
        ))
    }

    fn publish_candidate(&self, chain: &PageDeltaChain) {
        self.candidate_seq.fetch_add(1, Ordering::Relaxed);
        if let Some(snapshot) = PageDeltaEntrySnapshot::from_chain(chain) {
            self.candidate_version
                .store(snapshot.version, Ordering::Relaxed);
            self.candidate_min_wal_pos
                .store(snapshot.min_wal_pos, Ordering::Relaxed);
            self.candidate_max_wal_pos
                .store(snapshot.max_wal_pos, Ordering::Relaxed);
            self.candidate_present.store(true, Ordering::Relaxed);
            self.candidate_buffered_bytes
                .store(snapshot.buffered_bytes, Ordering::Release);
        } else {
            self.candidate_version
                .store(chain.version, Ordering::Relaxed);
            self.candidate_min_wal_pos
                .store(u64::MAX, Ordering::Relaxed);
            self.candidate_max_wal_pos.store(0, Ordering::Relaxed);
            self.candidate_present.store(false, Ordering::Relaxed);
            self.candidate_buffered_bytes.store(0, Ordering::Release);
        }
        self.candidate_seq.fetch_add(1, Ordering::Release);
    }

    fn snapshot_candidate(&self, include_inflight: bool) -> Option<PageDeltaEntrySnapshot> {
        if !include_inflight && self.flush_inflight.load(Ordering::Acquire) {
            return None;
        }
        loop {
            let seq_start = self.candidate_seq.load(Ordering::Acquire);
            if seq_start & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let present = self.candidate_present.load(Ordering::Relaxed);
            let snapshot = PageDeltaEntrySnapshot {
                version: self.candidate_version.load(Ordering::Relaxed),
                min_wal_pos: self.candidate_min_wal_pos.load(Ordering::Relaxed),
                max_wal_pos: self.candidate_max_wal_pos.load(Ordering::Relaxed),
                buffered_bytes: self.candidate_buffered_bytes.load(Ordering::Relaxed),
            };
            let seq_end = self.candidate_seq.load(Ordering::Acquire);
            if seq_start != seq_end {
                std::hint::spin_loop();
                continue;
            }
            return present.then_some(snapshot);
        }
    }

    fn candidate(&self, page_offset: usize, include_inflight: bool) -> Option<PageDeltaCandidate> {
        self.snapshot_candidate(include_inflight)
            .map(|snapshot| snapshot.candidate(page_offset))
    }
}

pub(crate) struct PageDeltaLog {
    shards: Box<[RwLock<FxHashMap<usize, Arc<PageDeltaEntry>>>]>,
    oldest_index: Mutex<BinaryHeap<Reverse<OldestIndexEntry>>>,
    largest_buffered_index: Mutex<BinaryHeap<LargestBufferedIndexEntry>>,
    smallest_buffered_index: Mutex<BinaryHeap<Reverse<SmallestBufferedIndexEntry>>>,
    total_bytes: AtomicUsize,
    total_pages: AtomicUsize,
    pruned_bytes: AtomicU64,
    pruned_records: AtomicU64,
    wal: Option<Arc<WriteAheadLog>>,
    value_log: Option<Arc<ValueLog>>,
    value_log_threshold: usize,
}

impl PageDeltaLog {
    const SHARD_COUNT: usize = 64;
    const OLDEST_INDEX_REBUILD_FACTOR: usize = 8;
    const OLDEST_INDEX_REBUILD_MIN_EXCESS: usize = 4_096;
    const BUFFERED_INDEX_REBUILD_FACTOR: usize = 8;
    const BUFFERED_INDEX_REBUILD_MIN_EXCESS: usize = 4_096;
    const RECENT_WAL_GRACE_CANDIDATE_SCAN_LIMIT: usize = 256;

    pub(crate) fn new() -> Self {
        Self {
            shards: (0..Self::SHARD_COUNT)
                .map(|_| RwLock::new(fx_hash_map()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            oldest_index: Mutex::new(BinaryHeap::new()),
            largest_buffered_index: Mutex::new(BinaryHeap::new()),
            smallest_buffered_index: Mutex::new(BinaryHeap::new()),
            total_bytes: AtomicUsize::new(0),
            total_pages: AtomicUsize::new(0),
            pruned_bytes: AtomicU64::new(0),
            pruned_records: AtomicU64::new(0),
            wal: None,
            value_log: None,
            value_log_threshold: usize::MAX,
        }
    }

    pub(crate) fn new_with_wal(wal: Arc<WriteAheadLog>) -> Self {
        Self::new_with_backing(wal, None, usize::MAX)
    }

    pub(crate) fn new_with_backing(
        wal: Arc<WriteAheadLog>,
        value_log: Option<Arc<ValueLog>>,
        value_log_threshold: usize,
    ) -> Self {
        let mut log = Self::new();
        log.wal = Some(wal);
        log.value_log = value_log;
        log.value_log_threshold = value_log_threshold;
        log
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn page_count(&self) -> usize {
        self.total_pages.load(Ordering::Relaxed)
    }

    pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
        self.oldest_index_candidate(true, true, &mut |_| false)
            .map(|candidate| candidate.min_wal_pos)
    }

    pub(crate) fn stats_snapshot(&self) -> PageDeltaLogStatsSnapshot {
        let mut snapshot = PageDeltaLogStatsSnapshot {
            total_bytes: self.total_bytes(),
            total_pages: self.page_count(),
            oldest_index_entries: self.oldest_index_len(),
            ..Default::default()
        };
        for shard in self.shards.iter() {
            let entries = {
                let pages = shard.read().expect("page-delta shard poisoned");
                pages.values().cloned().collect::<Vec<_>>()
            };
            for entry in entries {
                let chain = entry.chain.read().expect("page-delta entry poisoned");
                let fragment_count = chain.fragments.len();
                snapshot.total_fragments = snapshot.total_fragments.saturating_add(fragment_count);
                if fragment_count > 1 {
                    snapshot.stacked_pages = snapshot.stacked_pages.saturating_add(1);
                }
                if fragment_count > snapshot.max_fragments_per_page {
                    snapshot.max_fragments_per_page = fragment_count;
                }
                if chain.buffered_bytes > snapshot.max_page_bytes {
                    snapshot.max_page_bytes = chain.buffered_bytes;
                    snapshot.max_page_fragments = fragment_count;
                } else if chain.buffered_bytes == snapshot.max_page_bytes
                    && fragment_count > snapshot.max_page_fragments
                {
                    snapshot.max_page_fragments = fragment_count;
                }
                for fragment in chain.fragments.as_slice() {
                    snapshot.resident_key_bytes = snapshot
                        .resident_key_bytes
                        .saturating_add(fragment.key_bytes());
                    snapshot.resident_value_bytes = snapshot
                        .resident_value_bytes
                        .saturating_add(fragment.resident_value_bytes());
                    snapshot.wal_backed_value_bytes = snapshot
                        .wal_backed_value_bytes
                        .saturating_add(fragment.wal_backed_value_bytes());
                    snapshot.value_log_backed_value_bytes = snapshot
                        .value_log_backed_value_bytes
                        .saturating_add(fragment.value_log_backed_value_bytes());
                    if fragment.has_wal_backed_values() {
                        snapshot.wal_backed_fragments =
                            snapshot.wal_backed_fragments.saturating_add(1);
                    }
                    if fragment.has_value_log_backed_values() {
                        snapshot.value_log_backed_fragments =
                            snapshot.value_log_backed_fragments.saturating_add(1);
                    }
                }
            }
        }
        snapshot
    }

    pub(crate) fn take_prune_window(&self) -> PageDeltaLogPruneWindow {
        PageDeltaLogPruneWindow {
            pruned_bytes: self.pruned_bytes.swap(0, Ordering::Relaxed),
            pruned_records: self.pruned_records.swap(0, Ordering::Relaxed),
        }
    }

    pub(crate) fn append_fragment(&self, page_offset: usize, pid_id: u64, fragment: PageFragment) {
        if fragment.is_empty() {
            return;
        }

        let bytes = fragment.buffered_bytes();
        if let Some(entry) = self.page_entry(page_offset) {
            self.append_fragment_to_entry(page_offset, &entry, pid_id, fragment, bytes);
            return;
        }

        let mut fragment = Some(fragment);
        let mut enqueue_largest = None;
        let mut enqueue_smallest = None;
        let raced_entry = {
            let mut pages = self.shard_mut(page_offset);
            match pages.entry(page_offset) {
                Entry::Occupied(entry) => Some(Arc::clone(entry.get())),
                Entry::Vacant(entry) => {
                    let fragment = fragment.take().expect("fragment should be available");
                    let page = Arc::new(PageDeltaEntry::new(pid_id, fragment));
                    let snapshot = page.snapshot_candidate(true);
                    self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
                    self.total_pages.fetch_add(1, Ordering::Relaxed);
                    if let Some(snapshot) = snapshot {
                        self.push_oldest_index(snapshot.oldest_index_entry(page_offset));
                        enqueue_largest = snapshot.largest_buffered_index_entry(page_offset);
                        enqueue_smallest = snapshot.smallest_buffered_index_entry(page_offset);
                    }
                    entry.insert(page);
                    None
                }
            }
        };
        if let Some(entry) = enqueue_largest {
            self.push_largest_buffered_index(entry);
        }
        if let Some(entry) = enqueue_smallest {
            self.push_smallest_buffered_index(entry);
        }
        if let Some(entry) = raced_entry {
            self.append_fragment_to_entry(
                page_offset,
                &entry,
                pid_id,
                fragment.expect("fragment should be available"),
                bytes,
            );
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
        self.page_entry(page_offset).and_then(|page| page.get(key))
    }

    pub(crate) fn snapshot_page(&self, page_offset: usize) -> Option<PageRecords> {
        self.page_entry(page_offset)
            .map(|page| page.snapshot_page(self.wal.as_deref(), self.value_log.as_deref()))
    }

    pub(crate) fn try_acquire_page(&self, page_offset: usize) -> bool {
        self.page_entry(page_offset)
            .map(|page| page.try_acquire_flush())
            .unwrap_or(false)
    }

    pub(crate) fn snapshot_page_for_flush(
        &self,
        page_offset: usize,
    ) -> Option<(u64, u64, u64, PageRecords)> {
        self.page_entry(page_offset).and_then(|page| {
            page.snapshot_page_for_flush(self.wal.as_deref(), self.value_log.as_deref())
        })
    }

    pub(crate) fn finish_flush(
        &self,
        page_offset: usize,
        expected_version: u64,
        pid_id: u64,
        remaining: PageRecords,
    ) {
        let Some(entry) = self.page_entry(page_offset) else {
            return;
        };
        let mut enqueue_oldest = None;
        let mut enqueue_largest = None;
        let mut enqueue_smallest = None;
        {
            let mut chain = entry.chain.write().expect("page-delta entry poisoned");

            if chain.version != expected_version {
                if chain.is_empty() {
                    entry.flush_inflight.store(false, Ordering::Release);
                    self.remove_entry_if_same(page_offset, &entry);
                } else {
                    if !remaining.is_empty() {
                        let merged = Self::merge_records_prefer_newer(
                            remaining,
                            chain.snapshot_page(self.wal.as_deref(), self.value_log.as_deref()),
                        );
                        let old_bytes = chain.buffered_bytes;
                        let current_pid_id = chain.pid_id;
                        chain.replace_with_records(current_pid_id, merged);
                        entry.publish_candidate(&chain);
                        let new_bytes = chain.buffered_bytes;
                        Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
                    }
                    entry.flush_inflight.store(false, Ordering::Release);
                    if let Some(snapshot) = PageDeltaEntrySnapshot::from_chain(&chain) {
                        enqueue_oldest = Some(snapshot.oldest_index_entry(page_offset));
                        enqueue_largest = snapshot.largest_buffered_index_entry(page_offset);
                        enqueue_smallest = snapshot.smallest_buffered_index_entry(page_offset);
                    }
                }
            } else {
                let old_bytes = chain.buffered_bytes;
                chain.replace_with_records(pid_id, remaining);
                entry.publish_candidate(&chain);
                let new_bytes = chain.buffered_bytes;
                entry.flush_inflight.store(false, Ordering::Release);
                Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
                let should_remove = chain.is_empty();
                if !should_remove {
                    if let Some(snapshot) = PageDeltaEntrySnapshot::from_chain(&chain) {
                        enqueue_oldest = Some(snapshot.oldest_index_entry(page_offset));
                        enqueue_largest = snapshot.largest_buffered_index_entry(page_offset);
                        enqueue_smallest = snapshot.smallest_buffered_index_entry(page_offset);
                    }
                } else {
                    // Keep the page entry alive for subsequent reads and flushes.
                }
                if should_remove {
                    self.remove_entry_if_same(page_offset, &entry);
                }
            }
        }

        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }
        if let Some(entry) = enqueue_largest {
            self.push_largest_buffered_index(entry);
        }
        if let Some(entry) = enqueue_smallest {
            self.push_smallest_buffered_index(entry);
        }
    }

    pub(crate) fn replace_page_records(
        &self,
        page_offset: usize,
        pid_id: u64,
        records: PageRecords,
    ) {
        if let Some(entry) = self.page_entry(page_offset) {
            let mut enqueue_oldest = None;
            let mut enqueue_largest = None;
            let mut enqueue_smallest = None;
            {
                let mut chain = entry.chain.write().expect("page-delta entry poisoned");
                let old_bytes = chain.buffered_bytes;
                chain.replace_with_records(pid_id, records);
                entry.publish_candidate(&chain);
                let new_bytes = chain.buffered_bytes;
                Self::apply_total_bytes_delta(&self.total_bytes, old_bytes, new_bytes);
                let should_remove =
                    chain.is_empty() && !entry.flush_inflight.load(Ordering::Acquire);
                if !should_remove {
                    if let Some(snapshot) = PageDeltaEntrySnapshot::from_chain(&chain) {
                        enqueue_oldest = Some(snapshot.oldest_index_entry(page_offset));
                        enqueue_largest = snapshot.largest_buffered_index_entry(page_offset);
                        enqueue_smallest = snapshot.smallest_buffered_index_entry(page_offset);
                    }
                }
                if should_remove {
                    self.remove_entry_if_same(page_offset, &entry);
                }
            }
            if let Some(oldest_entry) = enqueue_oldest {
                self.push_oldest_index(oldest_entry);
            }
            if let Some(entry) = enqueue_largest {
                self.push_largest_buffered_index(entry);
            }
            if let Some(entry) = enqueue_smallest {
                self.push_smallest_buffered_index(entry);
            }
            return;
        }

        let mut records = Some(records);
        let mut enqueue_oldest = None;
        let mut enqueue_largest = None;
        let mut enqueue_smallest = None;
        let raced_entry = {
            let mut pages = self.shard_mut(page_offset);
            match pages.entry(page_offset) {
                Entry::Occupied(entry) => Some(Arc::clone(entry.get())),
                Entry::Vacant(entry) => {
                    if let Some(fragment) =
                        PageFragment::from_page_records(records.take().expect("records present"))
                    {
                        let bytes = fragment.buffered_bytes();
                        let page = Arc::new(PageDeltaEntry::new(pid_id, fragment));
                        let snapshot = page.snapshot_candidate(true);
                        entry.insert(page);
                        self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
                        self.total_pages.fetch_add(1, Ordering::Relaxed);
                        if let Some(snapshot) = snapshot {
                            enqueue_oldest = Some(snapshot.oldest_index_entry(page_offset));
                            enqueue_largest = snapshot.largest_buffered_index_entry(page_offset);
                            enqueue_smallest = snapshot.smallest_buffered_index_entry(page_offset);
                        }
                    }
                    None
                }
            }
        };
        if raced_entry.is_some() {
            return self.replace_page_records(
                page_offset,
                pid_id,
                records.expect("records should still be available"),
            );
        }
        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }
        if let Some(entry) = enqueue_largest {
            self.push_largest_buffered_index(entry);
        }
        if let Some(entry) = enqueue_smallest {
            self.push_smallest_buffered_index(entry);
        }
    }

    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let Some(entry) = self.page_entry(page_offset) else {
            return false;
        };

        let (enqueue_oldest, enqueue_largest, enqueue_smallest) = {
            let mut chain = entry.chain.write().expect("page-delta entry poisoned");
            let pruned = chain.remove_key(key);
            if pruned.removed_records == 0 {
                return false;
            }
            entry.publish_candidate(&chain);
            let should_remove = chain.is_empty() && !entry.flush_inflight.load(Ordering::Acquire);
            let snapshot = (!should_remove)
                .then(|| PageDeltaEntrySnapshot::from_chain(&chain))
                .flatten();
            let enqueue_oldest = snapshot.map(|snapshot| snapshot.oldest_index_entry(page_offset));
            let enqueue_largest =
                snapshot.and_then(|snapshot| snapshot.largest_buffered_index_entry(page_offset));
            let enqueue_smallest =
                snapshot.and_then(|snapshot| snapshot.smallest_buffered_index_entry(page_offset));
            if pruned.removed_bytes != 0 {
                self.total_bytes
                    .fetch_sub(pruned.removed_bytes, Ordering::Relaxed);
            }
            if should_remove {
                self.remove_entry_if_same(page_offset, &entry);
            }
            (enqueue_oldest, enqueue_largest, enqueue_smallest)
        };
        if let Some(oldest_entry) = enqueue_oldest {
            self.push_oldest_index(oldest_entry);
        }
        if let Some(entry) = enqueue_largest {
            self.push_largest_buffered_index(entry);
        }
        if let Some(entry) = enqueue_smallest {
            self.push_smallest_buffered_index(entry);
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

        let old_pid_id = self
            .page_pid(old_page_offset)
            .unwrap_or(old_page_offset as u64);
        self.replace_page_records(old_page_offset, old_pid_id, stay);
        self.replace_page_records(new_page_offset, new_pid_id, move_to_new);
    }

    pub(crate) fn select_oldest_candidate(&self) -> Option<PageDeltaCandidate> {
        self.select_oldest_candidate_with_skip(|_| false)
    }

    pub(crate) fn select_oldest_candidate_with_skip<F>(
        &self,
        mut skip: F,
    ) -> Option<PageDeltaCandidate>
    where
        F: FnMut(&PageDeltaCandidate) -> bool,
    {
        self.oldest_index_candidate(false, false, &mut skip)
    }

    pub(crate) fn select_oldest_candidate_with_min_wal_distance(
        &self,
        current_wal_pos: u64,
        min_distance_bytes: u64,
        segment_file_size: usize,
    ) -> Option<PageDeltaCandidate> {
        self.select_oldest_candidate_with_min_wal_distance_and_skip(
            current_wal_pos,
            min_distance_bytes,
            segment_file_size,
            |_| false,
        )
    }

    pub(crate) fn select_oldest_candidate_with_min_wal_distance_and_skip<F>(
        &self,
        current_wal_pos: u64,
        min_distance_bytes: u64,
        segment_file_size: usize,
        mut skip: F,
    ) -> Option<PageDeltaCandidate>
    where
        F: FnMut(&PageDeltaCandidate) -> bool,
    {
        if self.page_count() <= Self::RECENT_WAL_GRACE_CANDIDATE_SCAN_LIMIT {
            let mut best = None;
            for shard in self.shards.iter() {
                let pages = shard.read().expect("page-delta shard poisoned");
                for (&page_offset, entry) in pages.iter() {
                    let Some(candidate) = entry.candidate(page_offset, false) else {
                        continue;
                    };
                    if !crate::wal::wal_pos_is_at_least_bytes_behind(
                        current_wal_pos,
                        candidate.max_wal_pos,
                        min_distance_bytes,
                        segment_file_size,
                    ) {
                        continue;
                    }
                    if skip(&candidate) {
                        continue;
                    }
                    if best
                        .as_ref()
                        .map(|current: &PageDeltaCandidate| {
                            candidate.min_wal_pos < current.min_wal_pos
                                || (candidate.min_wal_pos == current.min_wal_pos
                                    && candidate.page_offset < current.page_offset)
                        })
                        .unwrap_or(true)
                    {
                        best = Some(candidate);
                    }
                }
            }
            return best;
        }

        let mut best = None;
        let mut requeue = Vec::with_capacity(Self::RECENT_WAL_GRACE_CANDIDATE_SCAN_LIMIT);

        for _ in 0..Self::RECENT_WAL_GRACE_CANDIDATE_SCAN_LIMIT {
            let Some(entry) = ({
                let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
                oldest_index.pop().map(|Reverse(entry)| entry)
            }) else {
                break;
            };

            let Some(page) = self.page_entry(entry.page_offset) else {
                continue;
            };
            if page.flush_inflight.load(Ordering::Acquire) {
                continue;
            }

            let Some(snapshot) = page.snapshot_candidate(true) else {
                continue;
            };
            if snapshot.version != entry.version || snapshot.min_wal_pos != entry.min_wal_pos {
                continue;
            }

            let candidate = snapshot.candidate(entry.page_offset);
            requeue.push(entry);

            if !crate::wal::wal_pos_is_at_least_bytes_behind(
                current_wal_pos,
                candidate.max_wal_pos,
                min_distance_bytes,
                segment_file_size,
            ) {
                continue;
            }
            if skip(&candidate) {
                continue;
            }

            if best
                .as_ref()
                .map(|current: &PageDeltaCandidate| {
                    candidate.min_wal_pos < current.min_wal_pos
                        || (candidate.min_wal_pos == current.min_wal_pos
                            && candidate.page_offset < current.page_offset)
                })
                .unwrap_or(true)
            {
                best = Some(candidate);
            }
        }

        if !requeue.is_empty() {
            let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
            oldest_index.extend(requeue.into_iter().map(Reverse));
        }

        best
    }

    pub(crate) fn select_largest_candidate(&self) -> Option<PageDeltaCandidate> {
        self.select_largest_candidates(1).into_iter().next()
    }

    pub(crate) fn select_smallest_candidate(&self) -> Option<PageDeltaCandidate> {
        self.select_smallest_candidates(1).into_iter().next()
    }

    pub(crate) fn select_largest_candidates(
        &self,
        max_candidates: usize,
    ) -> Vec<PageDeltaCandidate> {
        self.maybe_compact_buffered_indexes();
        self.select_largest_candidates_from_index(max_candidates)
    }

    pub(crate) fn select_smallest_candidates(
        &self,
        max_candidates: usize,
    ) -> Vec<PageDeltaCandidate> {
        self.maybe_compact_buffered_indexes();
        self.select_smallest_candidates_from_index(max_candidates)
    }

    fn page_pid(&self, page_offset: usize) -> Option<u64> {
        self.page_entry(page_offset).map(|entry| {
            entry
                .chain
                .read()
                .expect("page-delta entry poisoned")
                .pid_id
        })
    }

    fn push_oldest_index(&self, entry: OldestIndexEntry) {
        let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
        oldest_index.push(Reverse(entry));
    }

    fn oldest_index_len(&self) -> usize {
        self.oldest_index
            .lock()
            .expect("oldest index poisoned")
            .len()
    }

    pub(crate) fn maybe_compact_oldest_index(&self) {
        let page_count = self.page_count();
        let threshold = page_count
            .saturating_mul(Self::OLDEST_INDEX_REBUILD_FACTOR)
            .saturating_add(Self::OLDEST_INDEX_REBUILD_MIN_EXCESS);
        let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
        if oldest_index.len() <= threshold {
            return;
        }
        self.rebuild_oldest_index_locked(&mut oldest_index, page_count);
    }

    pub(crate) fn maybe_compact_buffered_indexes(&self) {
        let page_count = self.page_count();
        let threshold = page_count
            .saturating_mul(Self::BUFFERED_INDEX_REBUILD_FACTOR)
            .saturating_add(Self::BUFFERED_INDEX_REBUILD_MIN_EXCESS);
        let largest_len = self
            .largest_buffered_index
            .lock()
            .expect("largest buffered index poisoned")
            .len();
        let smallest_len = self
            .smallest_buffered_index
            .lock()
            .expect("smallest buffered index poisoned")
            .len();
        if largest_len <= threshold && smallest_len <= threshold {
            return;
        }
        let (largest, smallest) = self.rebuild_buffered_indexes(page_count);
        *self
            .largest_buffered_index
            .lock()
            .expect("largest buffered index poisoned") = largest;
        *self
            .smallest_buffered_index
            .lock()
            .expect("smallest buffered index poisoned") = smallest;
    }

    fn oldest_index_candidate(
        &self,
        include_inflight: bool,
        requeue_valid_entry: bool,
        skip: &mut dyn FnMut(&PageDeltaCandidate) -> bool,
    ) -> Option<PageDeltaCandidate> {
        loop {
            let entry = {
                let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
                oldest_index.pop().map(|Reverse(entry)| entry)
            }?;

            let Some(page) = self.page_entry(entry.page_offset) else {
                continue;
            };
            let Some(snapshot) = page.snapshot_candidate(include_inflight) else {
                continue;
            };
            if snapshot.version != entry.version || snapshot.min_wal_pos != entry.min_wal_pos {
                continue;
            }
            let candidate = snapshot.candidate(entry.page_offset);

            if requeue_valid_entry {
                self.push_oldest_index(entry);
            }

            if skip(&candidate) {
                continue;
            }

            return Some(candidate);
        }
    }

    fn shard_index(&self, page_offset: usize) -> usize {
        page_offset % self.shards.len()
    }

    fn shard(
        &self,
        page_offset: usize,
    ) -> RwLockReadGuard<'_, FxHashMap<usize, Arc<PageDeltaEntry>>> {
        self.shards[self.shard_index(page_offset)]
            .read()
            .expect("page-delta shard poisoned")
    }

    fn shard_mut(
        &self,
        page_offset: usize,
    ) -> RwLockWriteGuard<'_, FxHashMap<usize, Arc<PageDeltaEntry>>> {
        self.shards[self.shard_index(page_offset)]
            .write()
            .expect("page-delta shard poisoned")
    }

    fn page_entry(&self, page_offset: usize) -> Option<Arc<PageDeltaEntry>> {
        self.shard(page_offset).get(&page_offset).cloned()
    }

    fn select_largest_candidates_from_index(
        &self,
        max_candidates: usize,
    ) -> Vec<PageDeltaCandidate> {
        let max_candidates = max_candidates.min(self.page_count());
        if max_candidates == 0 {
            return Vec::new();
        }

        let mut selected = Vec::with_capacity(max_candidates);
        let mut selected_pages = RapidHashSet::default();
        let mut requeue = Vec::with_capacity(max_candidates);

        while selected.len() < max_candidates {
            let entry = {
                self.largest_buffered_index
                    .lock()
                    .expect("largest buffered index poisoned")
                    .pop()
            };
            let Some(entry) = entry else {
                break;
            };

            let Some(page) = self.page_entry(entry.page_offset) else {
                continue;
            };

            match page.snapshot_candidate(false) {
                Some(snapshot)
                    if snapshot.version == entry.version
                        && snapshot.buffered_bytes == entry.buffered_bytes =>
                {
                    requeue.push(entry);
                    if selected_pages.insert(entry.page_offset) {
                        selected.push(snapshot.candidate(entry.page_offset));
                    }
                }
                Some(_) => {}
                None => {
                    if page.snapshot_candidate(true).is_some_and(|snapshot| {
                        snapshot.version == entry.version
                            && snapshot.buffered_bytes == entry.buffered_bytes
                            && snapshot.buffered_bytes > 0
                    }) {
                        requeue.push(entry);
                    }
                }
            }
        }

        if !requeue.is_empty() {
            let mut index = self
                .largest_buffered_index
                .lock()
                .expect("largest buffered index poisoned");
            for entry in requeue {
                index.push(entry);
            }
        }

        selected
    }

    fn select_smallest_candidates_from_index(
        &self,
        max_candidates: usize,
    ) -> Vec<PageDeltaCandidate> {
        let max_candidates = max_candidates.min(self.page_count());
        if max_candidates == 0 {
            return Vec::new();
        }

        let mut selected = Vec::with_capacity(max_candidates);
        let mut selected_pages = RapidHashSet::default();
        let mut requeue = Vec::with_capacity(max_candidates);

        while selected.len() < max_candidates {
            let entry = {
                self.smallest_buffered_index
                    .lock()
                    .expect("smallest buffered index poisoned")
                    .pop()
                    .map(|Reverse(entry)| entry)
            };
            let Some(entry) = entry else {
                break;
            };

            let Some(page) = self.page_entry(entry.page_offset) else {
                continue;
            };

            match page.snapshot_candidate(false) {
                Some(snapshot)
                    if snapshot.version == entry.version
                        && snapshot.buffered_bytes == entry.buffered_bytes =>
                {
                    requeue.push(entry);
                    if selected_pages.insert(entry.page_offset) {
                        selected.push(snapshot.candidate(entry.page_offset));
                    }
                }
                Some(_) => {}
                None => {
                    if page.snapshot_candidate(true).is_some_and(|snapshot| {
                        snapshot.version == entry.version
                            && snapshot.buffered_bytes == entry.buffered_bytes
                            && snapshot.buffered_bytes > 0
                    }) {
                        requeue.push(entry);
                    }
                }
            }
        }

        if !requeue.is_empty() {
            let mut index = self
                .smallest_buffered_index
                .lock()
                .expect("smallest buffered index poisoned");
            for entry in requeue {
                index.push(Reverse(entry));
            }
        }

        selected
    }

    fn append_fragment_to_entry(
        &self,
        page_offset: usize,
        entry: &Arc<PageDeltaEntry>,
        pid_id: u64,
        fragment: PageFragment,
        bytes: usize,
    ) {
        let (append_stats, oldest_entry, largest_entry, smallest_entry) = {
            let mut chain = entry.chain.write().expect("page-delta entry poisoned");
            let append_stats = chain.append(
                pid_id,
                fragment,
                self.wal.as_deref(),
                self.value_log.as_deref(),
                self.value_log_threshold,
            );
            entry.publish_candidate(&chain);
            let snapshot = PageDeltaEntrySnapshot::from_chain(&chain);
            let oldest_entry = snapshot.map(|snapshot| snapshot.oldest_index_entry(page_offset));
            let largest_entry =
                snapshot.and_then(|snapshot| snapshot.largest_buffered_index_entry(page_offset));
            let smallest_entry =
                snapshot.and_then(|snapshot| snapshot.smallest_buffered_index_entry(page_offset));
            (append_stats, oldest_entry, largest_entry, smallest_entry)
        };
        self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
        let removed_resident_bytes = append_stats
            .pruned_bytes
            .saturating_add(append_stats.offloaded_value_bytes);
        if removed_resident_bytes != 0 {
            self.total_bytes
                .fetch_sub(removed_resident_bytes, Ordering::Relaxed);
        }
        if append_stats.pruned_bytes != 0 {
            self.pruned_bytes
                .fetch_add(append_stats.pruned_bytes as u64, Ordering::Relaxed);
        }
        if append_stats.pruned_records != 0 {
            self.pruned_records
                .fetch_add(append_stats.pruned_records as u64, Ordering::Relaxed);
        }
        if let Some(oldest_entry) = oldest_entry {
            self.push_oldest_index(oldest_entry);
        }
        if let Some(largest_entry) = largest_entry {
            self.push_largest_buffered_index(largest_entry);
        }
        if let Some(smallest_entry) = smallest_entry {
            self.push_smallest_buffered_index(smallest_entry);
        }
    }

    fn remove_entry_if_same(&self, page_offset: usize, entry: &Arc<PageDeltaEntry>) -> bool {
        let mut pages = self.shard_mut(page_offset);
        let should_remove = pages
            .get(&page_offset)
            .map(|current| Arc::ptr_eq(current, entry))
            .unwrap_or(false);
        if should_remove && pages.remove(&page_offset).is_some() {
            self.total_pages.fetch_sub(1, Ordering::Relaxed);
            return true;
        }
        false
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
        let mut merged = BTreeMap::<Vec<u8>, (crate::value_log::StoredValue, OpType, u64)>::new();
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

    #[cfg(test)]
    fn rebuild_oldest_index(&self) {
        let page_count = self.page_count();
        let mut oldest_index = self.oldest_index.lock().expect("oldest index poisoned");
        self.rebuild_oldest_index_locked(&mut oldest_index, page_count);
    }

    fn rebuild_oldest_index_locked(
        &self,
        oldest_index: &mut BinaryHeap<Reverse<OldestIndexEntry>>,
        page_count: usize,
    ) {
        let mut rebuilt = BinaryHeap::with_capacity(page_count);
        for shard in self.shards.iter() {
            let pages = shard.read().expect("page-delta shard poisoned");
            for (&page_offset, entry) in pages.iter() {
                let Some(snapshot) = entry.snapshot_candidate(true) else {
                    continue;
                };
                rebuilt.push(Reverse(snapshot.oldest_index_entry(page_offset)));
            }
        }
        *oldest_index = rebuilt;
    }

    fn push_largest_buffered_index(&self, entry: LargestBufferedIndexEntry) {
        let mut largest_index = self
            .largest_buffered_index
            .lock()
            .expect("largest buffered index poisoned");
        largest_index.push(entry);
    }

    fn push_smallest_buffered_index(&self, entry: SmallestBufferedIndexEntry) {
        let mut smallest_index = self
            .smallest_buffered_index
            .lock()
            .expect("smallest buffered index poisoned");
        smallest_index.push(Reverse(entry));
    }

    fn rebuild_buffered_indexes(
        &self,
        page_count: usize,
    ) -> (
        BinaryHeap<LargestBufferedIndexEntry>,
        BinaryHeap<Reverse<SmallestBufferedIndexEntry>>,
    ) {
        let mut largest = BinaryHeap::with_capacity(page_count);
        let mut smallest = BinaryHeap::with_capacity(page_count);
        for shard in self.shards.iter() {
            let pages = shard.read().expect("page-delta shard poisoned");
            for (&page_offset, entry) in pages.iter() {
                let Some(snapshot) = entry.snapshot_candidate(true) else {
                    continue;
                };
                if let Some(largest_entry) = snapshot.largest_buffered_index_entry(page_offset) {
                    largest.push(largest_entry);
                }
                if let Some(smallest_entry) = snapshot.smallest_buffered_index_entry(page_offset) {
                    smallest.push(Reverse(smallest_entry));
                }
            }
        }
        (largest, smallest)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use std::collections::BTreeMap;

    use super::PageDeltaLog;
    use crate::config::WalConfig;
    use crate::nodes::leaf_node::OpType;
    use crate::value_log::StoredValue;
    use crate::wal::WriteAheadLog;

    fn inline(value: impl Into<Vec<u8>>) -> StoredValue {
        StoredValue::inline(value)
    }

    #[test]
    fn page_delta_log_get_prefers_newest_fragment() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            7,
            7,
            vec![(b"k".to_vec(), inline(b"old".to_vec()), OpType::Insert, 10)],
        );
        log.append_page_records(
            7,
            7,
            vec![(b"k".to_vec(), inline(b"new".to_vec()), OpType::Insert, 20)],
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
    fn page_delta_log_can_read_older_values_from_wal_backed_fragments() {
        let dir = tempfile::tempdir().unwrap();
        let wal = WriteAheadLog::new(Arc::new(WalConfig::new(dir.path().join("wal"))), None);
        let log = PageDeltaLog::new_with_wal(wal);
        log.append_page_records(
            7,
            7,
            vec![
                (b"a".to_vec(), inline(b"old-a".to_vec()), OpType::Insert, 10),
                (b"b".to_vec(), inline(b"old-b".to_vec()), OpType::Insert, 11),
            ],
        );
        log.append_page_records(
            7,
            7,
            vec![(b"c".to_vec(), inline(b"new-c".to_vec()), OpType::Insert, 20)],
        );
        log.append_page_records(
            7,
            7,
            vec![(b"d".to_vec(), inline(b"new-d".to_vec()), OpType::Insert, 30)],
        );

        let stats = log.stats_snapshot();
        assert!(stats.wal_backed_fragments >= 1);
        assert!(stats.wal_backed_value_bytes >= b"old-a".len() + b"old-b".len());

        match log.get(7, b"a").expect("a should still be readable") {
            crate::mem_page_store::MemPageResult::WalRef { .. } => {}
            other => panic!(
                "expected WAL-backed lookup, got {:?}",
                std::mem::discriminant(&other)
            ),
        }

        let page = log.snapshot_page(7).expect("page should materialize");
        let mut by_key = BTreeMap::new();
        for (key, value, _, wal_pos) in page {
            by_key.insert(key, (value, wal_pos));
        }
        assert_eq!(
            by_key.get(b"a".as_slice()).unwrap().0,
            inline(b"old-a".to_vec())
        );
        assert_eq!(
            by_key.get(b"b".as_slice()).unwrap().0,
            inline(b"old-b".to_vec())
        );
        assert_eq!(
            by_key.get(b"c".as_slice()).unwrap().0,
            inline(b"new-c".to_vec())
        );
        assert_eq!(
            by_key.get(b"d".as_slice()).unwrap().0,
            inline(b"new-d".to_vec())
        );
    }

    #[test]
    fn page_delta_log_can_read_older_large_values_from_value_log_backed_fragments() {
        let dir = tempfile::tempdir().unwrap();
        let wal = WriteAheadLog::new(Arc::new(WalConfig::new(dir.path().join("wal"))), None);
        let value_log =
            Arc::new(crate::value_log::ValueLog::new(dir.path().join("values.log")).unwrap());
        let log = PageDeltaLog::new_with_backing(wal, Some(value_log), 64);
        log.append_page_records(
            9,
            9,
            vec![
                (b"a".to_vec(), inline(vec![b'x'; 96]), OpType::Insert, 10),
                (b"b".to_vec(), inline(vec![b'y'; 96]), OpType::Insert, 11),
            ],
        );
        log.append_page_records(
            9,
            9,
            vec![(b"c".to_vec(), inline(b"new-c".to_vec()), OpType::Insert, 20)],
        );
        log.append_page_records(
            9,
            9,
            vec![(b"d".to_vec(), inline(b"new-d".to_vec()), OpType::Insert, 30)],
        );

        let stats = log.stats_snapshot();
        assert!(stats.value_log_backed_fragments >= 1);
        assert!(stats.value_log_backed_value_bytes >= 192);

        match log.get(9, b"a").expect("a should still be readable") {
            crate::mem_page_store::MemPageResult::ValueLogRef { .. } => {}
            other => panic!(
                "expected value-log-backed lookup, got {:?}",
                std::mem::discriminant(&other)
            ),
        }

        let page = log.snapshot_page(9).expect("page should materialize");
        let mut by_key = BTreeMap::new();
        for (key, value, _, wal_pos) in page {
            by_key.insert(key, (value, wal_pos));
        }
        assert_eq!(
            by_key.get(b"a".as_slice()).unwrap().0,
            inline(vec![b'x'; 96])
        );
        assert_eq!(
            by_key.get(b"b".as_slice()).unwrap().0,
            inline(vec![b'y'; 96])
        );
        assert_eq!(
            by_key.get(b"c".as_slice()).unwrap().0,
            inline(b"new-c".to_vec())
        );
        assert_eq!(
            by_key.get(b"d".as_slice()).unwrap().0,
            inline(b"new-d".to_vec())
        );
    }

    #[test]
    fn page_delta_log_remove_key_does_not_materialize_wal_backed_values() {
        let dir = tempfile::tempdir().unwrap();
        let wal = WriteAheadLog::new(Arc::new(WalConfig::new(dir.path().join("wal"))), None);
        let log = PageDeltaLog::new_with_wal(wal);
        log.append_page_records(
            17,
            17,
            vec![
                (b"a".to_vec(), inline(b"old-a".to_vec()), OpType::Insert, 10),
                (b"b".to_vec(), inline(b"old-b".to_vec()), OpType::Insert, 11),
            ],
        );
        log.append_page_records(
            17,
            17,
            vec![(b"c".to_vec(), inline(b"new-c".to_vec()), OpType::Insert, 20)],
        );
        log.append_page_records(
            17,
            17,
            vec![(b"d".to_vec(), inline(b"new-d".to_vec()), OpType::Insert, 30)],
        );

        assert!(log.remove_key(17, b"a"));
        assert!(log.get(17, b"a").is_none());

        let page = log.snapshot_page(17).expect("page should still exist");
        let keys = page
            .into_iter()
            .map(|(key, _, _, _)| key)
            .collect::<Vec<_>>();
        assert_eq!(keys, vec![b"b".to_vec(), b"c".to_vec(), b"d".to_vec()]);
    }

    #[test]
    fn page_delta_log_recent_wal_grace_skips_pages_with_recent_updates() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            1,
            1,
            vec![(
                b"older".to_vec(),
                inline(b"v".to_vec()),
                OpType::Insert,
                (1u64 << 32) | 64,
            )],
        );
        log.append_page_records(
            2,
            2,
            vec![(
                b"cold".to_vec(),
                inline(b"v".to_vec()),
                OpType::Insert,
                (1u64 << 32) | 128,
            )],
        );
        log.append_page_records(
            1,
            1,
            vec![(
                b"recent".to_vec(),
                inline(b"v".to_vec()),
                OpType::Insert,
                (3u64 << 32) | 512,
            )],
        );

        let candidate = log
            .select_oldest_candidate_with_min_wal_distance((3u64 << 32) | 1024, 4096, 4096)
            .expect("a cold page should still be eligible");
        assert_eq!(candidate.page_offset, 2);
        assert_eq!(candidate.min_wal_pos, (1u64 << 32) | 128);
        assert_eq!(candidate.max_wal_pos, (1u64 << 32) | 128);
    }

    #[test]
    fn page_delta_log_prunes_shadowed_keys_from_older_fragments() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            13,
            13,
            vec![
                (b"a".to_vec(), inline(b"old-a".to_vec()), OpType::Insert, 10),
                (
                    b"b".to_vec(),
                    inline(b"keep-b".to_vec()),
                    OpType::Insert,
                    11,
                ),
            ],
        );
        let bytes_after_first = log.total_bytes();

        log.append_page_records(
            13,
            13,
            vec![(b"a".to_vec(), inline(b"new-a".to_vec()), OpType::Insert, 20)],
        );

        let page = log.snapshot_page(13).expect("page should exist");
        let mut by_key = BTreeMap::new();
        for (key, value, _, wal_pos) in page {
            by_key.insert(key, (value, wal_pos));
        }

        assert_eq!(by_key.len(), 2);
        assert_eq!(
            by_key.get(b"a".as_slice()).unwrap().0,
            inline(b"new-a".to_vec())
        );
        assert_eq!(
            by_key.get(b"b".as_slice()).unwrap().0,
            inline(b"keep-b".to_vec())
        );
        assert_eq!(by_key.get(b"a".as_slice()).unwrap().1, 20);
        assert_eq!(by_key.get(b"b".as_slice()).unwrap().1, 11);

        let expected_bytes = b"a".len() + b"new-a".len() + b"b".len() + b"keep-b".len();
        assert_eq!(log.total_bytes(), expected_bytes);
        assert_eq!(bytes_after_first, expected_bytes);
    }

    #[test]
    fn page_delta_log_candidate_selection_tracks_replacement_and_removal() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            1,
            1,
            vec![(b"a".to_vec(), inline(b"tiny".to_vec()), OpType::Insert, 10)],
        );
        log.append_page_records(
            2,
            2,
            vec![(
                b"b".to_vec(),
                inline(b"much-larger-value".to_vec()),
                OpType::Insert,
                20,
            )],
        );

        assert_eq!(log.min_oldest_lsn(), Some(10));
        assert_eq!(
            log.select_smallest_candidate()
                .expect("smallest candidate")
                .page_offset,
            1
        );
        assert_eq!(
            log.select_largest_candidate()
                .expect("largest candidate")
                .page_offset,
            2
        );

        log.replace_page_records(
            2,
            2,
            vec![(b"b".to_vec(), inline(b"v".to_vec()), OpType::Insert, 30)],
        );

        assert_eq!(log.min_oldest_lsn(), Some(10));
        assert_eq!(
            log.select_smallest_candidate()
                .expect("smallest candidate after replacement")
                .page_offset,
            2
        );
        assert_eq!(
            log.select_largest_candidate()
                .expect("largest candidate after replacement")
                .page_offset,
            1
        );

        assert!(log.remove_key(1, b"a"));
        assert_eq!(log.min_oldest_lsn(), Some(30));
        assert_eq!(
            log.select_smallest_candidate()
                .expect("remaining candidate")
                .page_offset,
            2
        );
        assert_eq!(
            log.select_largest_candidate()
                .expect("remaining candidate")
                .page_offset,
            2
        );
    }

    #[test]
    fn page_delta_log_buffered_candidate_batches_are_ordered() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            3,
            3,
            vec![(b"ccc".to_vec(), inline(b"3".to_vec()), OpType::Insert, 30)],
        );
        log.append_page_records(
            1,
            1,
            vec![(
                b"a".to_vec(),
                inline(b"111111".to_vec()),
                OpType::Insert,
                10,
            )],
        );
        log.append_page_records(
            2,
            2,
            vec![(b"bb".to_vec(), inline(b"22".to_vec()), OpType::Insert, 20)],
        );

        let largest = log.select_largest_candidates(3);
        assert_eq!(
            largest
                .iter()
                .map(|candidate| candidate.page_offset)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );

        let smallest = log.select_smallest_candidates(3);
        assert_eq!(
            smallest
                .iter()
                .map(|candidate| candidate.page_offset)
                .collect::<Vec<_>>(),
            vec![2, 3, 1]
        );
    }

    #[test]
    fn page_delta_log_redistribute_moves_split_keys() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            11,
            11,
            vec![
                (b"a".to_vec(), inline(b"1".to_vec()), OpType::Insert, 1),
                (b"z".to_vec(), inline(b"2".to_vec()), OpType::Insert, 2),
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
                (b"a".to_vec(), inline(b"old-a".to_vec()), OpType::Insert, 10),
                (b"b".to_vec(), inline(b"old-b".to_vec()), OpType::Insert, 11),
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
                (b"a".to_vec(), inline(b"new-a".to_vec()), OpType::Insert, 20),
                (b"c".to_vec(), inline(b"new-c".to_vec()), OpType::Insert, 21),
            ],
        );

        log.finish_flush(
            7,
            version,
            pid_id,
            vec![
                (b"a".to_vec(), inline(b"old-a".to_vec()), OpType::Insert, 10),
                (b"b".to_vec(), inline(b"old-b".to_vec()), OpType::Insert, 11),
            ],
        );

        let page = log.snapshot_page(7).expect("page should still exist");
        let mut by_key = BTreeMap::new();
        for (key, value, _, wal_pos) in page {
            by_key.insert(key, (value, wal_pos));
        }

        assert_eq!(by_key.len(), 3);
        assert_eq!(
            by_key.get(b"a".as_slice()).unwrap().0,
            inline(b"new-a".to_vec())
        );
        assert_eq!(
            by_key.get(b"b".as_slice()).unwrap().0,
            inline(b"old-b".to_vec())
        );
        assert_eq!(
            by_key.get(b"c".as_slice()).unwrap().0,
            inline(b"new-c".to_vec())
        );
    }

    #[test]
    fn finish_flush_version_mismatch_does_not_restore_removed_page() {
        let log = PageDeltaLog::new();
        log.append_page_records(
            9,
            9,
            vec![(b"k".to_vec(), inline(b"v".to_vec()), OpType::Insert, 10)],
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
            vec![(b"k".to_vec(), inline(b"v".to_vec()), OpType::Insert, 10)],
        );

        assert!(log.snapshot_page(9).is_none());
        assert_eq!(log.page_count(), 0);
        assert!(log.min_oldest_lsn().is_none());
    }

    #[test]
    fn page_delta_log_compacts_oldest_index_to_live_pages() {
        let log = PageDeltaLog::new();
        for wal_pos in 0..32u64 {
            log.append_page_records(
                7,
                7,
                vec![(
                    format!("k{wal_pos}").into_bytes(),
                    inline(b"v".to_vec()),
                    OpType::Insert,
                    wal_pos,
                )],
            );
        }

        let before = log.stats_snapshot();
        assert!(before.oldest_index_entries > before.total_pages);

        log.rebuild_oldest_index();

        let after = log.stats_snapshot();
        assert_eq!(after.total_pages, 1);
        assert_eq!(after.oldest_index_entries, after.total_pages);
        assert!(after.total_fragments >= 1);
    }
}
