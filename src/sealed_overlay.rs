use std::cmp::Ordering as CmpOrdering;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::mem_page_store::{MemPageResult, PageRecords};
use crate::nodes::leaf_node::OpType;
use crate::sync::RwLock;
use crate::utils::hash::{
    fx_dash_map, fx_hash_map, rapid_hash_set_with_capacity, FxDashMap, FxHashMap,
};
use crate::value_log::{DurableValueRef, StoredValue};

#[derive(Clone)]
enum SealedKey {
    Inline([u8; 8]),
    Owned(Vec<u8>),
}

impl SealedKey {
    fn from_vec(key: Vec<u8>) -> Self {
        match <[u8; 8]>::try_from(key.as_slice()) {
            Ok(inline) => Self::Inline(inline),
            Err(_) => Self::Owned(key),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline(_) => 8,
            Self::Owned(key) => key.len(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(key) => key.as_slice(),
            Self::Owned(key) => key.as_slice(),
        }
    }

    fn cmp_bytes(&self, other: &[u8]) -> CmpOrdering {
        self.as_slice().cmp(other)
    }

    fn to_vec(&self) -> Vec<u8> {
        self.as_slice().to_vec()
    }
}

#[derive(Clone)]
struct SealedRecord {
    key: SealedKey,
    value_offset: u32,
    value_len: u32,
    external_value_ref: bool,
    op_type: OpType,
    wal_pos: u64,
}

struct SealedBatch {
    records: Vec<SealedRecord>,
    value_buffer: Vec<u8>,
    buffered_bytes: usize,
    min_wal_pos: u64,
}

impl SealedBatch {
    fn from_page_records(records: PageRecords) -> Option<Self> {
        if records.is_empty() {
            return None;
        }

        let mut latest = BTreeMap::new();
        let mut buffered_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;

        for (key, value, op_type, wal_pos) in records {
            let new_bytes = key.len() + value.len();
            let old_bytes = latest
                .get(&key)
                .map(|old: &(StoredValue, bool, OpType, u64)| key.len() + old.0.len())
                .unwrap_or(0);
            latest.insert(
                key,
                (
                    value.clone(),
                    matches!(value, StoredValue::DurableRef(_)),
                    op_type,
                    wal_pos,
                ),
            );
            buffered_bytes = buffered_bytes + new_bytes - old_bytes;
            min_wal_pos = min_wal_pos.min(wal_pos);
        }

        if latest.is_empty() {
            return None;
        }

        let mut value_buffer = Vec::new();
        let mut compact_records = Vec::with_capacity(latest.len());
        for (key, (value, external_value_ref, op_type, wal_pos)) in latest {
            let value_offset = value_buffer.len() as u32;
            let value_len = value.len() as u32;
            value_buffer.extend_from_slice(&value.to_physical_bytes());
            compact_records.push(SealedRecord {
                key: SealedKey::from_vec(key),
                value_offset,
                value_len,
                external_value_ref,
                op_type,
                wal_pos,
            });
        }

        Some(Self {
            records: compact_records,
            value_buffer,
            buffered_bytes,
            min_wal_pos,
        })
    }

    fn get(&self, key: &[u8]) -> Option<MemPageResult> {
        let record = self.records.get(self.find_key(key)?)?;
        match record.op_type {
            OpType::Insert | OpType::Cache => Some(if record.external_value_ref {
                MemPageResult::DurableValueRef(
                    DurableValueRef::decode(self.value_slice(record))
                        .expect("invalid sealed durable value ref"),
                )
            } else {
                MemPageResult::Found(self.value_slice(record).to_vec())
            }),
            OpType::Delete | OpType::Phantom => Some(MemPageResult::Deleted),
        }
    }

    fn remove_key(&mut self, key: &[u8]) -> usize {
        let Some(index) = self.find_key(key) else {
            return 0;
        };

        let removed = self.records.remove(index);
        let removed_bytes = removed.key.len() + removed.value_len as usize;
        self.buffered_bytes = self.buffered_bytes.saturating_sub(removed_bytes);
        self.recompute_min_wal_pos();
        removed_bytes
    }

    fn split(self, split_key: &[u8]) -> (Option<Self>, Option<Self>) {
        let SealedBatch {
            records,
            value_buffer,
            ..
        } = self;
        let mut left = Vec::new();
        let mut right = Vec::new();

        for record in records {
            let page_records = if record.key.cmp_bytes(split_key).is_lt() {
                &mut left
            } else {
                &mut right
            };
            let start = record.value_offset as usize;
            let end = start + record.value_len as usize;
            page_records.push((
                record.key.to_vec(),
                StoredValue::from_physical_bytes(
                    &value_buffer[start..end],
                    record.external_value_ref,
                )
                .expect("invalid sealed stored value"),
                record.op_type,
                record.wal_pos,
            ));
        }

        (
            Self::from_page_records(left),
            Self::from_page_records(right),
        )
    }

    fn min_wal_pos(&self) -> Option<u64> {
        (!self.records.is_empty()).then_some(self.min_wal_pos)
    }

    fn value_slice<'a>(&'a self, record: &SealedRecord) -> &'a [u8] {
        let start = record.value_offset as usize;
        let end = start + record.value_len as usize;
        &self.value_buffer[start..end]
    }

    fn find_key(&self, key: &[u8]) -> Option<usize> {
        self.records
            .binary_search_by(|record| record.key.cmp_bytes(key))
            .ok()
    }

    fn recompute_min_wal_pos(&mut self) {
        self.min_wal_pos = self
            .records
            .iter()
            .map(|record| record.wal_pos)
            .min()
            .unwrap_or(u64::MAX);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SealedWalRefLookup {
    pub(crate) wal_pos: u64,
    pub(crate) value_len: u32,
    pub(crate) op_type: OpType,
}

#[derive(Clone)]
pub(crate) struct SealedWalRefCandidate {
    pub(crate) key: Vec<u8>,
    pub(crate) value_len: u32,
    pub(crate) op_type: OpType,
    pub(crate) wal_pos: u64,
}

#[derive(Clone)]
struct SealedWalRefRecord {
    key: SealedKey,
    value_len: u32,
    op_type: OpType,
    wal_pos: u64,
}

struct SealedWalRefBatch {
    records: Vec<SealedWalRefRecord>,
    buffered_bytes: usize,
    min_wal_pos: u64,
}

impl SealedWalRefBatch {
    fn from_records(records: PageRecords) -> Option<Self> {
        if records.is_empty() {
            return None;
        }

        let mut latest = BTreeMap::new();
        let mut buffered_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;

        for (key, value, op_type, wal_pos) in records {
            let new_bytes = key.len() + WAL_REF_RECORD_BYTES;
            let old_bytes = latest
                .get(&key)
                .map(|_: &(u32, OpType, u64)| key.len() + WAL_REF_RECORD_BYTES)
                .unwrap_or(0);
            latest.insert(key, (value.logical_len() as u32, op_type, wal_pos));
            buffered_bytes = buffered_bytes + new_bytes - old_bytes;
            min_wal_pos = min_wal_pos.min(wal_pos);
        }

        if latest.is_empty() {
            return None;
        }

        let mut compact_records = Vec::with_capacity(latest.len());
        for (key, (value_len, op_type, wal_pos)) in latest {
            compact_records.push(SealedWalRefRecord {
                key: SealedKey::from_vec(key),
                value_len,
                op_type,
                wal_pos,
            });
        }

        Some(Self {
            records: compact_records,
            buffered_bytes,
            min_wal_pos,
        })
    }

    fn from_inline_records(records: Vec<([u8; 8], u32, OpType, u64)>) -> Option<Self> {
        if records.is_empty() {
            return None;
        }

        let mut latest = BTreeMap::new();
        let mut buffered_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;

        for (key, value_len, op_type, wal_pos) in records {
            let new_bytes = key.len() + WAL_REF_RECORD_BYTES;
            let old_bytes = latest
                .get(&key)
                .map(|_: &(u32, OpType, u64)| key.len() + WAL_REF_RECORD_BYTES)
                .unwrap_or(0);
            latest.insert(key, (value_len, op_type, wal_pos));
            buffered_bytes = buffered_bytes + new_bytes - old_bytes;
            min_wal_pos = min_wal_pos.min(wal_pos);
        }

        if latest.is_empty() {
            return None;
        }

        let mut compact_records = Vec::with_capacity(latest.len());
        for (key, (value_len, op_type, wal_pos)) in latest {
            compact_records.push(SealedWalRefRecord {
                key: SealedKey::Inline(key),
                value_len,
                op_type,
                wal_pos,
            });
        }

        Some(Self {
            records: compact_records,
            buffered_bytes,
            min_wal_pos,
        })
    }

    fn from_merged_batches(batches: Vec<SealedWalRefBatch>) -> Option<Self> {
        if batches.is_empty() {
            return None;
        }

        let mut latest = BTreeMap::new();
        let mut buffered_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;

        for batch in batches {
            for record in batch.records {
                let key = record.key.to_vec();
                let new_bytes = key.len() + WAL_REF_RECORD_BYTES;
                let old_bytes = latest
                    .get(&key)
                    .map(|_: &(u32, OpType, u64)| key.len() + WAL_REF_RECORD_BYTES)
                    .unwrap_or(0);
                latest.insert(key, (record.value_len, record.op_type, record.wal_pos));
                buffered_bytes = buffered_bytes + new_bytes - old_bytes;
                min_wal_pos = min_wal_pos.min(record.wal_pos);
            }
        }

        if latest.is_empty() {
            return None;
        }

        let mut compact_records = Vec::with_capacity(latest.len());
        for (key, (value_len, op_type, wal_pos)) in latest {
            compact_records.push(SealedWalRefRecord {
                key: SealedKey::from_vec(key),
                value_len,
                op_type,
                wal_pos,
            });
        }

        Some(Self {
            records: compact_records,
            buffered_bytes,
            min_wal_pos,
        })
    }

    fn get(&self, key: &[u8]) -> Option<SealedWalRefLookup> {
        let record = self.records.get(self.find_key(key)?)?;
        Some(SealedWalRefLookup {
            wal_pos: record.wal_pos,
            value_len: record.value_len,
            op_type: record.op_type,
        })
    }

    fn remove_key(&mut self, key: &[u8]) -> usize {
        let Some(index) = self.find_key(key) else {
            return 0;
        };

        let removed = self.records.remove(index);
        let removed_bytes = removed.key.len() + WAL_REF_RECORD_BYTES;
        self.buffered_bytes = self.buffered_bytes.saturating_sub(removed_bytes);
        self.recompute_min_wal_pos();
        removed_bytes
    }

    fn remove_wal_pos(&mut self, key: &[u8], wal_pos: u64) -> usize {
        let before = self.records.len();
        self.records
            .retain(|record| !(record.wal_pos == wal_pos && record.key.cmp_bytes(key).is_eq()));
        let removed = before.saturating_sub(self.records.len());
        if removed == 0 {
            return 0;
        }

        let removed_bytes = removed.saturating_mul(key.len() + WAL_REF_RECORD_BYTES);
        self.buffered_bytes = self.buffered_bytes.saturating_sub(removed_bytes);
        self.recompute_min_wal_pos();
        removed_bytes
    }

    fn min_wal_pos(&self) -> Option<u64> {
        (!self.records.is_empty()).then_some(self.min_wal_pos)
    }

    fn find_key(&self, key: &[u8]) -> Option<usize> {
        self.records
            .binary_search_by(|record| record.key.cmp_bytes(key))
            .ok()
    }

    fn recompute_min_wal_pos(&mut self) {
        self.min_wal_pos = self
            .records
            .iter()
            .map(|record| record.wal_pos)
            .min()
            .unwrap_or(u64::MAX);
    }
}

#[derive(Clone, Copy)]
struct InlineSealedWalRefRecord {
    key: u64,
    value_len: u32,
    op_type: OpType,
    wal_pos: u64,
}

struct InlineSealedWalRefBatch {
    records: Vec<InlineSealedWalRefRecord>,
    buffered_bytes: usize,
    min_wal_pos: u64,
}

impl InlineSealedWalRefBatch {
    fn from_records(records: Vec<([u8; 8], u32, OpType, u64)>) -> Option<Self> {
        if records.is_empty() {
            return None;
        }

        let mut latest = BTreeMap::new();
        let mut buffered_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;

        for (key, value_len, op_type, wal_pos) in records {
            let inline_key = u64::from_le_bytes(key);
            let new_bytes = std::mem::size_of::<u64>() + WAL_REF_RECORD_BYTES;
            let old_bytes = latest
                .get(&inline_key)
                .map(|_: &(u32, OpType, u64)| std::mem::size_of::<u64>() + WAL_REF_RECORD_BYTES)
                .unwrap_or(0);
            latest.insert(inline_key, (value_len, op_type, wal_pos));
            buffered_bytes = buffered_bytes + new_bytes - old_bytes;
            min_wal_pos = min_wal_pos.min(wal_pos);
        }

        if latest.is_empty() {
            return None;
        }

        let mut compact_records = Vec::with_capacity(latest.len());
        for (key, (value_len, op_type, wal_pos)) in latest {
            compact_records.push(InlineSealedWalRefRecord {
                key,
                value_len,
                op_type,
                wal_pos,
            });
        }

        Some(Self {
            records: compact_records,
            buffered_bytes,
            min_wal_pos,
        })
    }

    fn from_merged_batches(batches: Vec<InlineSealedWalRefBatch>) -> Option<Self> {
        if batches.is_empty() {
            return None;
        }

        let mut latest = BTreeMap::new();
        let mut buffered_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;

        for batch in batches {
            for record in batch.records {
                let new_bytes = std::mem::size_of::<u64>() + WAL_REF_RECORD_BYTES;
                let old_bytes = latest
                    .get(&record.key)
                    .map(|_: &(u32, OpType, u64)| std::mem::size_of::<u64>() + WAL_REF_RECORD_BYTES)
                    .unwrap_or(0);
                latest.insert(
                    record.key,
                    (record.value_len, record.op_type, record.wal_pos),
                );
                buffered_bytes = buffered_bytes + new_bytes - old_bytes;
                min_wal_pos = min_wal_pos.min(record.wal_pos);
            }
        }

        if latest.is_empty() {
            return None;
        }

        let mut compact_records = Vec::with_capacity(latest.len());
        for (key, (value_len, op_type, wal_pos)) in latest {
            compact_records.push(InlineSealedWalRefRecord {
                key,
                value_len,
                op_type,
                wal_pos,
            });
        }

        Some(Self {
            records: compact_records,
            buffered_bytes,
            min_wal_pos,
        })
    }

    fn get(&self, key: u64) -> Option<SealedWalRefLookup> {
        let record = self.records.get(self.find_key(key)?)?;
        Some(SealedWalRefLookup {
            wal_pos: record.wal_pos,
            value_len: record.value_len,
            op_type: record.op_type,
        })
    }

    fn remove_key(&mut self, key: u64) -> usize {
        let Some(index) = self.find_key(key) else {
            return 0;
        };

        self.records.remove(index);
        let removed_bytes = std::mem::size_of::<u64>() + WAL_REF_RECORD_BYTES;
        self.buffered_bytes = self.buffered_bytes.saturating_sub(removed_bytes);
        self.recompute_min_wal_pos();
        removed_bytes
    }

    fn remove_wal_pos(&mut self, key: u64, wal_pos: u64) -> usize {
        let before = self.records.len();
        self.records
            .retain(|record| !(record.wal_pos == wal_pos && record.key == key));
        let removed = before.saturating_sub(self.records.len());
        if removed == 0 {
            return 0;
        }

        let removed_bytes =
            removed.saturating_mul(std::mem::size_of::<u64>() + WAL_REF_RECORD_BYTES);
        self.buffered_bytes = self.buffered_bytes.saturating_sub(removed_bytes);
        self.recompute_min_wal_pos();
        removed_bytes
    }

    fn min_wal_pos(&self) -> Option<u64> {
        (!self.records.is_empty()).then_some(self.min_wal_pos)
    }

    fn find_key(&self, key: u64) -> Option<usize> {
        self.records
            .binary_search_by_key(&key, |record| record.key)
            .ok()
    }

    fn recompute_min_wal_pos(&mut self) {
        self.min_wal_pos = self
            .records
            .iter()
            .map(|record| record.wal_pos)
            .min()
            .unwrap_or(u64::MAX);
    }
}

struct SealedPage {
    batches: Vec<SealedBatch>,
    buffered_bytes: usize,
}

impl SealedPage {
    fn new() -> Self {
        Self {
            batches: Vec::new(),
            buffered_bytes: 0,
        }
    }

    fn append_batch(&mut self, batch: SealedBatch) {
        self.buffered_bytes += batch.buffered_bytes;
        self.batches.push(batch);
    }

    fn min_wal_pos(&self) -> Option<u64> {
        self.batches
            .iter()
            .filter_map(|batch| batch.min_wal_pos())
            .min()
    }
}

struct SealedWalRefBucket {
    batches: Vec<SealedWalRefBatch>,
    buffered_bytes: usize,
}

impl SealedWalRefBucket {
    fn new() -> Self {
        Self {
            batches: Vec::new(),
            buffered_bytes: 0,
        }
    }

    fn append_batch(&mut self, batch: SealedWalRefBatch) {
        self.buffered_bytes += batch.buffered_bytes;
        self.batches.push(batch);
    }

    fn min_wal_pos(&self) -> Option<u64> {
        self.batches
            .iter()
            .filter_map(|batch| batch.min_wal_pos())
            .min()
    }
}

struct InlineSealedWalRefBucket {
    batches: Vec<InlineSealedWalRefBatch>,
    buffered_bytes: usize,
}

impl InlineSealedWalRefBucket {
    fn new() -> Self {
        Self {
            batches: Vec::new(),
            buffered_bytes: 0,
        }
    }

    fn append_batch(&mut self, batch: InlineSealedWalRefBatch) {
        self.buffered_bytes += batch.buffered_bytes;
        self.batches.push(batch);
    }

    fn min_wal_pos(&self) -> Option<u64> {
        self.batches
            .iter()
            .filter_map(|batch| batch.min_wal_pos())
            .min()
    }
}

pub(crate) struct SealedOverlayStore {
    pages: FxDashMap<usize, SealedPage>,
    inline_hashed_buckets: Vec<RwLock<InlineSealedWalRefBucket>>,
    inline_hashed_bucket_count: AtomicUsize,
    hashed_buckets: Vec<RwLock<SealedWalRefBucket>>,
    hashed_bucket_count: AtomicUsize,
    hashed_drain_cursor: AtomicUsize,
    total_bytes: AtomicUsize,
}

impl SealedOverlayStore {
    pub(crate) fn new() -> Self {
        Self {
            pages: fx_dash_map(),
            inline_hashed_buckets: (0..HASHED_BUCKET_COUNT)
                .map(|_| RwLock::new(InlineSealedWalRefBucket::new()))
                .collect(),
            inline_hashed_bucket_count: AtomicUsize::new(0),
            hashed_buckets: (0..HASHED_BUCKET_COUNT)
                .map(|_| RwLock::new(SealedWalRefBucket::new()))
                .collect(),
            hashed_bucket_count: AtomicUsize::new(0),
            hashed_drain_cursor: AtomicUsize::new(0),
            total_bytes: AtomicUsize::new(0),
        }
    }

    pub(crate) fn append_page_records(&self, page_offset: usize, records: PageRecords) -> usize {
        let Some(batch) = SealedBatch::from_page_records(records) else {
            return 0;
        };
        let count = batch.records.len();
        let buffered_bytes = batch.buffered_bytes;
        let mut page = self
            .pages
            .entry(page_offset)
            .or_insert_with(SealedPage::new);
        page.append_batch(batch);
        self.total_bytes
            .fetch_add(buffered_bytes, Ordering::Relaxed);
        count
    }

    pub(crate) fn append_hashed_wal_refs(&self, records: PageRecords) -> usize {
        if records.is_empty() {
            return 0;
        }

        let mut bucketed_inline: FxHashMap<usize, Vec<([u8; 8], u32, OpType, u64)>> = fx_hash_map();
        let mut bucketed: FxHashMap<usize, PageRecords> = fx_hash_map();
        for (key, value, op_type, wal_pos) in records {
            if let Some(inline_key) = key_as_inline_bytes(&key) {
                bucketed_inline
                    .entry(hashed_bucket_index(&key))
                    .or_default()
                    .push((inline_key, value.logical_len() as u32, op_type, wal_pos));
            } else {
                bucketed
                    .entry(hashed_bucket_index(&key))
                    .or_default()
                    .push((key, value, op_type, wal_pos));
            }
        }

        let mut appended = 0usize;
        for (bucket_idx, bucket_records) in bucketed_inline {
            let Some(batch) = InlineSealedWalRefBatch::from_records(bucket_records) else {
                continue;
            };
            let count = batch.records.len();
            let buffered_bytes = batch.buffered_bytes;
            let mut bucket = self.inline_hashed_buckets[bucket_idx].write().unwrap();
            let was_empty = bucket.batches.is_empty();
            bucket.append_batch(batch);
            if was_empty {
                self.inline_hashed_bucket_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.total_bytes
                .fetch_add(buffered_bytes, Ordering::Relaxed);
            appended += count;
        }
        for (bucket_idx, bucket_records) in bucketed {
            let Some(batch) = SealedWalRefBatch::from_records(bucket_records) else {
                continue;
            };
            let count = batch.records.len();
            let buffered_bytes = batch.buffered_bytes;
            let mut bucket = self.hashed_buckets[bucket_idx].write().unwrap();
            let was_empty = bucket.batches.is_empty();
            bucket.append_batch(batch);
            if was_empty {
                self.hashed_bucket_count.fetch_add(1, Ordering::Relaxed);
            }
            self.total_bytes
                .fetch_add(buffered_bytes, Ordering::Relaxed);
            appended += count;
        }

        appended
    }

    pub(crate) fn append_inline_wal_refs(
        &self,
        records: Vec<([u8; 8], u32, OpType, u64)>,
    ) -> usize {
        if records.is_empty() {
            return 0;
        }

        let mut bucketed: FxHashMap<usize, Vec<([u8; 8], u32, OpType, u64)>> = fx_hash_map();
        for record @ (key, _value_len, _op_type, _wal_pos) in records {
            bucketed
                .entry(hashed_bucket_index(&key))
                .or_default()
                .push(record);
        }

        let mut appended = 0usize;
        for (bucket_idx, bucket_records) in bucketed {
            let Some(batch) = InlineSealedWalRefBatch::from_records(bucket_records) else {
                continue;
            };
            let count = batch.records.len();
            let buffered_bytes = batch.buffered_bytes;
            let mut bucket = self.inline_hashed_buckets[bucket_idx].write().unwrap();
            let was_empty = bucket.batches.is_empty();
            bucket.append_batch(batch);
            if was_empty {
                self.inline_hashed_bucket_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.total_bytes
                .fetch_add(buffered_bytes, Ordering::Relaxed);
            appended += count;
        }

        appended
    }

    pub(crate) fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        let page = self.pages.get(&page_offset)?;
        for batch in page.batches.iter().rev() {
            if let Some(result) = batch.get(key) {
                return Some(result);
            }
        }
        None
    }

    pub(crate) fn get_hashed_wal_ref(&self, key: &[u8]) -> Option<SealedWalRefLookup> {
        if let Some(inline_key) = key_as_u64(key) {
            let bucket = self.inline_hashed_buckets[hashed_bucket_index(key)]
                .read()
                .unwrap();
            for batch in bucket.batches.iter().rev() {
                if let Some(result) = batch.get(inline_key) {
                    return Some(result);
                }
            }
            return None;
        }

        let bucket = self.hashed_buckets[hashed_bucket_index(key)]
            .read()
            .unwrap();
        for batch in bucket.batches.iter().rev() {
            if let Some(result) = batch.get(key) {
                return Some(result);
            }
        }
        None
    }

    pub(crate) fn matches_hashed_wal_pos(&self, key: &[u8], wal_pos: u64) -> bool {
        self.get_hashed_wal_ref(key)
            .is_some_and(|lookup| lookup.wal_pos == wal_pos)
    }

    pub(crate) fn collect_hashed_wal_ref_batch(
        &self,
        max_records: usize,
    ) -> Vec<SealedWalRefCandidate> {
        if max_records == 0 {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(max_records);
        let start = self.hashed_drain_cursor.fetch_add(1, Ordering::Relaxed);

        for offset in 0..HASHED_BUCKET_COUNT {
            let bucket_idx = (start + offset) & (HASHED_BUCKET_COUNT - 1);
            self.maybe_compact_inline_hashed_bucket(bucket_idx);
            self.maybe_compact_hashed_bucket(bucket_idx);
            let inline_bucket = self.inline_hashed_buckets[bucket_idx].read().unwrap();
            for batch in inline_bucket.batches.iter() {
                for record in &batch.records {
                    out.push(SealedWalRefCandidate {
                        key: record.key.to_le_bytes().to_vec(),
                        value_len: record.value_len,
                        op_type: record.op_type,
                        wal_pos: record.wal_pos,
                    });
                    if out.len() >= max_records {
                        return out;
                    }
                }
            }
            let bucket = self.hashed_buckets[bucket_idx].read().unwrap();
            for batch in bucket.batches.iter() {
                for record in &batch.records {
                    out.push(SealedWalRefCandidate {
                        key: record.key.to_vec(),
                        value_len: record.value_len,
                        op_type: record.op_type,
                        wal_pos: record.wal_pos,
                    });
                    if out.len() >= max_records {
                        return out;
                    }
                }
            }
        }

        out
    }

    pub(crate) fn collect_latest_hashed_wal_ref_batch(
        &self,
        max_records: usize,
    ) -> Vec<SealedWalRefCandidate> {
        if max_records == 0 {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(max_records);
        let mut seen_inline = rapid_hash_set_with_capacity(max_records.min(65_536));
        let mut seen_owned = rapid_hash_set_with_capacity(max_records.min(8_192));
        let start = self.hashed_drain_cursor.fetch_add(1, Ordering::Relaxed);

        for offset in 0..HASHED_BUCKET_COUNT {
            let bucket_idx = (start + offset) & (HASHED_BUCKET_COUNT - 1);
            self.maybe_compact_inline_hashed_bucket(bucket_idx);
            self.maybe_compact_hashed_bucket(bucket_idx);

            let inline_bucket = self.inline_hashed_buckets[bucket_idx].read().unwrap();
            for batch in inline_bucket.batches.iter().rev() {
                for record in batch.records.iter().rev() {
                    if !seen_inline.insert(record.key) {
                        continue;
                    }
                    out.push(SealedWalRefCandidate {
                        key: record.key.to_le_bytes().to_vec(),
                        value_len: record.value_len,
                        op_type: record.op_type,
                        wal_pos: record.wal_pos,
                    });
                    if out.len() >= max_records {
                        return out;
                    }
                }
            }
            drop(inline_bucket);

            let bucket = self.hashed_buckets[bucket_idx].read().unwrap();
            for batch in bucket.batches.iter().rev() {
                for record in batch.records.iter().rev() {
                    let key = record.key.to_vec();
                    if !seen_owned.insert(key.clone()) {
                        continue;
                    }
                    out.push(SealedWalRefCandidate {
                        key,
                        value_len: record.value_len,
                        op_type: record.op_type,
                        wal_pos: record.wal_pos,
                    });
                    if out.len() >= max_records {
                        return out;
                    }
                }
            }
        }

        out
    }

    fn maybe_compact_inline_hashed_bucket(&self, bucket_idx: usize) {
        let mut bucket = self.inline_hashed_buckets[bucket_idx].write().unwrap();
        if bucket.batches.len() <= HASHED_BUCKET_COMPACT_THRESHOLD {
            return;
        }

        let split_at = bucket
            .batches
            .len()
            .saturating_sub(HASHED_BUCKET_COMPACT_KEEP_NEWEST);
        if split_at <= 1 {
            return;
        }

        let old_total = bucket.buffered_bytes;
        let oldest_batches: Vec<_> = bucket.batches.drain(..split_at).collect();
        let Some(compacted) = InlineSealedWalRefBatch::from_merged_batches(oldest_batches) else {
            bucket.buffered_bytes = bucket
                .batches
                .iter()
                .map(|batch| batch.buffered_bytes)
                .sum();
            return;
        };

        let mut rebuilt = Vec::with_capacity(bucket.batches.len() + 1);
        rebuilt.push(compacted);
        rebuilt.append(&mut bucket.batches);
        bucket.batches = rebuilt;
        bucket.buffered_bytes = bucket
            .batches
            .iter()
            .map(|batch| batch.buffered_bytes)
            .sum();
        let new_total = bucket.buffered_bytes;
        drop(bucket);

        match new_total.cmp(&old_total) {
            CmpOrdering::Less => {
                self.total_bytes
                    .fetch_sub(old_total - new_total, Ordering::Relaxed);
            }
            CmpOrdering::Greater => {
                self.total_bytes
                    .fetch_add(new_total - old_total, Ordering::Relaxed);
            }
            CmpOrdering::Equal => {}
        }
    }

    fn maybe_compact_hashed_bucket(&self, bucket_idx: usize) {
        let mut bucket = self.hashed_buckets[bucket_idx].write().unwrap();
        if bucket.batches.len() <= HASHED_BUCKET_COMPACT_THRESHOLD {
            return;
        }

        let split_at = bucket
            .batches
            .len()
            .saturating_sub(HASHED_BUCKET_COMPACT_KEEP_NEWEST);
        if split_at <= 1 {
            return;
        }

        let old_total = bucket.buffered_bytes;
        let oldest_batches: Vec<_> = bucket.batches.drain(..split_at).collect();
        let Some(compacted) = SealedWalRefBatch::from_merged_batches(oldest_batches) else {
            bucket.buffered_bytes = bucket
                .batches
                .iter()
                .map(|batch| batch.buffered_bytes)
                .sum();
            return;
        };

        let mut rebuilt = Vec::with_capacity(bucket.batches.len() + 1);
        rebuilt.push(compacted);
        rebuilt.append(&mut bucket.batches);
        bucket.batches = rebuilt;
        bucket.buffered_bytes = bucket
            .batches
            .iter()
            .map(|batch| batch.buffered_bytes)
            .sum();
        let new_total = bucket.buffered_bytes;
        drop(bucket);

        match new_total.cmp(&old_total) {
            CmpOrdering::Less => {
                self.total_bytes
                    .fetch_sub(old_total - new_total, Ordering::Relaxed);
            }
            CmpOrdering::Greater => {
                self.total_bytes
                    .fetch_add(new_total - old_total, Ordering::Relaxed);
            }
            CmpOrdering::Equal => {}
        }
    }

    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let removed_page = self.remove_page_key(page_offset, key);
        let removed_hashed = self.remove_hashed_key(key);
        removed_page || removed_hashed
    }

    pub(crate) fn remove_hashed_wal_pos(&self, key: &[u8], wal_pos: u64) -> bool {
        if let Some(inline_key) = key_as_u64(key) {
            let bucket_idx = hashed_bucket_index(key);
            let mut bucket = self.inline_hashed_buckets[bucket_idx].write().unwrap();
            let was_non_empty = !bucket.batches.is_empty();

            let mut removed_bytes = 0usize;
            for batch in &mut bucket.batches {
                removed_bytes += batch.remove_wal_pos(inline_key, wal_pos);
            }
            bucket.batches.retain(|batch| !batch.records.is_empty());
            bucket.buffered_bytes = bucket
                .batches
                .iter()
                .map(|batch| batch.buffered_bytes)
                .sum();
            let became_empty = bucket.batches.is_empty();
            drop(bucket);

            if removed_bytes > 0 {
                self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
            }
            if was_non_empty && became_empty {
                self.inline_hashed_bucket_count
                    .fetch_sub(1, Ordering::Relaxed);
            }

            return removed_bytes > 0;
        }

        let bucket_idx = hashed_bucket_index(key);
        let mut bucket = self.hashed_buckets[bucket_idx].write().unwrap();
        let was_non_empty = !bucket.batches.is_empty();

        let mut removed_bytes = 0usize;
        for batch in &mut bucket.batches {
            removed_bytes += batch.remove_wal_pos(key, wal_pos);
        }
        bucket.batches.retain(|batch| !batch.records.is_empty());
        bucket.buffered_bytes = bucket
            .batches
            .iter()
            .map(|batch| batch.buffered_bytes)
            .sum();
        let became_empty = bucket.batches.is_empty();
        drop(bucket);

        if removed_bytes > 0 {
            self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
        }
        if was_non_empty && became_empty {
            self.hashed_bucket_count.fetch_sub(1, Ordering::Relaxed);
        }

        removed_bytes > 0
    }

    pub(crate) fn remove_hashed_key_if_latest_wal_pos(&self, key: &[u8], wal_pos: u64) -> bool {
        if let Some(inline_key) = key_as_u64(key) {
            let bucket_idx = hashed_bucket_index(key);
            let mut bucket = self.inline_hashed_buckets[bucket_idx].write().unwrap();
            let was_non_empty = !bucket.batches.is_empty();

            let latest = bucket
                .batches
                .iter()
                .rev()
                .find_map(|batch| batch.get(inline_key))
                .is_some_and(|lookup| lookup.wal_pos == wal_pos);
            if !latest {
                return false;
            }

            let mut removed_bytes = 0usize;
            for batch in &mut bucket.batches {
                removed_bytes += batch.remove_key(inline_key);
            }
            bucket.batches.retain(|batch| !batch.records.is_empty());
            bucket.buffered_bytes = bucket
                .batches
                .iter()
                .map(|batch| batch.buffered_bytes)
                .sum();
            let became_empty = bucket.batches.is_empty();
            drop(bucket);

            if removed_bytes > 0 {
                self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
            }
            if was_non_empty && became_empty {
                self.inline_hashed_bucket_count
                    .fetch_sub(1, Ordering::Relaxed);
            }

            return removed_bytes > 0;
        }

        let bucket_idx = hashed_bucket_index(key);
        let mut bucket = self.hashed_buckets[bucket_idx].write().unwrap();
        let was_non_empty = !bucket.batches.is_empty();

        let latest = bucket
            .batches
            .iter()
            .rev()
            .find_map(|batch| batch.get(key))
            .is_some_and(|lookup| lookup.wal_pos == wal_pos);
        if !latest {
            return false;
        }

        let mut removed_bytes = 0usize;
        for batch in &mut bucket.batches {
            removed_bytes += batch.remove_key(key);
        }
        bucket.batches.retain(|batch| !batch.records.is_empty());
        bucket.buffered_bytes = bucket
            .batches
            .iter()
            .map(|batch| batch.buffered_bytes)
            .sum();
        let became_empty = bucket.batches.is_empty();
        drop(bucket);

        if removed_bytes > 0 {
            self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
        }
        if was_non_empty && became_empty {
            self.hashed_bucket_count.fetch_sub(1, Ordering::Relaxed);
        }

        removed_bytes > 0
    }

    pub(crate) fn redistribute(
        &self,
        old_page_offset: usize,
        new_page_offset: usize,
        split_key: &[u8],
    ) {
        let Some((_, old_page)) = self.pages.remove(&old_page_offset) else {
            return;
        };

        let mut old_rebuilt = SealedPage::new();
        let mut new_batches = Vec::new();

        for batch in old_page.batches {
            let (left, right) = batch.split(split_key);
            if let Some(left) = left {
                old_rebuilt.append_batch(left);
            }
            if let Some(right) = right {
                new_batches.push(right);
            }
        }

        if !old_rebuilt.batches.is_empty() {
            self.pages.insert(old_page_offset, old_rebuilt);
        }

        if !new_batches.is_empty() {
            let mut new_page = self
                .pages
                .entry(new_page_offset)
                .or_insert_with(SealedPage::new);
            for batch in new_batches {
                new_page.append_batch(batch);
            }
        }
    }

    pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
        let page_min = self
            .pages
            .iter()
            .filter_map(|entry| entry.value().min_wal_pos())
            .min();
        let inline_hashed_min = self
            .inline_hashed_buckets
            .iter()
            .filter_map(|bucket| bucket.read().unwrap().min_wal_pos())
            .min();
        let hashed_min = self
            .hashed_buckets
            .iter()
            .filter_map(|bucket| bucket.read().unwrap().min_wal_pos())
            .min();

        [page_min, inline_hashed_min, hashed_min]
            .into_iter()
            .flatten()
            .min()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
            + self.inline_hashed_bucket_count.load(Ordering::Relaxed)
            + self.hashed_bucket_count.load(Ordering::Relaxed)
    }

    fn remove_page_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let mut page = match self.pages.get_mut(&page_offset) {
            Some(page) => page,
            None => return false,
        };

        let mut removed_bytes = 0usize;
        for batch in &mut page.batches {
            removed_bytes += batch.remove_key(key);
        }
        page.batches.retain(|batch| !batch.records.is_empty());
        page.buffered_bytes = page.batches.iter().map(|batch| batch.buffered_bytes).sum();
        let became_empty = page.batches.is_empty();
        drop(page);

        if removed_bytes > 0 {
            self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
        }
        if became_empty {
            self.pages.remove(&page_offset);
        }

        removed_bytes > 0
    }

    fn remove_hashed_key(&self, key: &[u8]) -> bool {
        if let Some(inline_key) = key_as_u64(key) {
            let bucket_idx = hashed_bucket_index(key);
            let mut bucket = self.inline_hashed_buckets[bucket_idx].write().unwrap();
            let was_non_empty = !bucket.batches.is_empty();

            let mut removed_bytes = 0usize;
            for batch in &mut bucket.batches {
                removed_bytes += batch.remove_key(inline_key);
            }
            bucket.batches.retain(|batch| !batch.records.is_empty());
            bucket.buffered_bytes = bucket
                .batches
                .iter()
                .map(|batch| batch.buffered_bytes)
                .sum();
            let became_empty = bucket.batches.is_empty();
            drop(bucket);

            if removed_bytes > 0 {
                self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
            }
            if was_non_empty && became_empty {
                self.inline_hashed_bucket_count
                    .fetch_sub(1, Ordering::Relaxed);
            }

            return removed_bytes > 0;
        }

        let bucket_idx = hashed_bucket_index(key);
        let mut bucket = self.hashed_buckets[bucket_idx].write().unwrap();
        let was_non_empty = !bucket.batches.is_empty();

        let mut removed_bytes = 0usize;
        for batch in &mut bucket.batches {
            removed_bytes += batch.remove_key(key);
        }
        bucket.batches.retain(|batch| !batch.records.is_empty());
        bucket.buffered_bytes = bucket
            .batches
            .iter()
            .map(|batch| batch.buffered_bytes)
            .sum();
        let became_empty = bucket.batches.is_empty();
        drop(bucket);

        if removed_bytes > 0 {
            self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
        }
        if was_non_empty && became_empty {
            self.hashed_bucket_count.fetch_sub(1, Ordering::Relaxed);
        }

        removed_bytes > 0
    }
}

const HASHED_BUCKET_COUNT: usize = 64;
const HASHED_BUCKET_COMPACT_THRESHOLD: usize = 6;
// Once a hashed bucket gets fragmented enough, fully compact it down to the
// latest version per key so stale historical WAL refs stop pinning memory/WAL.
const HASHED_BUCKET_COMPACT_KEEP_NEWEST: usize = 0;
const WAL_REF_RECORD_BYTES: usize =
    std::mem::size_of::<u64>() + std::mem::size_of::<u32>() + std::mem::size_of::<OpType>();

fn key_as_u64(key: &[u8]) -> Option<u64> {
    let bytes = key_as_inline_bytes(key)?;
    Some(u64::from_le_bytes(bytes))
}

fn key_as_inline_bytes(key: &[u8]) -> Option<[u8; 8]> {
    key.try_into().ok()
}

fn hashed_bucket_index(key: &[u8]) -> usize {
    const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
    let hash = match <[u8; 8]>::try_from(key) {
        Ok(bytes) => u64::from_le_bytes(bytes).wrapping_mul(MIX),
        Err(_) => {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for &byte in key {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            hash
        }
    };
    (hash as usize) & (HASHED_BUCKET_COUNT - 1)
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    fn inline(value: impl Into<Vec<u8>>) -> StoredValue {
        StoredValue::inline(value)
    }

    #[test]
    fn sealed_overlay_reads_latest_batch_first() {
        let overlay = SealedOverlayStore::new();
        overlay.append_page_records(
            7,
            vec![(b"k".to_vec(), inline(b"v1".to_vec()), OpType::Insert, 10)],
        );
        overlay.append_page_records(
            7,
            vec![(b"k".to_vec(), inline(b"v2".to_vec()), OpType::Insert, 20)],
        );

        match overlay.get(7, b"k") {
            Some(MemPageResult::Found(v)) => assert_eq!(v, b"v2"),
            other => panic!("unexpected result: {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn sealed_overlay_redistributes_batches() {
        let overlay = SealedOverlayStore::new();
        overlay.append_page_records(
            1,
            vec![
                (b"a".to_vec(), inline(b"1".to_vec()), OpType::Insert, 10),
                (b"z".to_vec(), inline(b"2".to_vec()), OpType::Insert, 11),
            ],
        );

        overlay.redistribute(1, 2, b"m");

        assert!(matches!(
            overlay.get(1, b"a"),
            Some(MemPageResult::Found(_))
        ));
        assert!(matches!(
            overlay.get(2, b"z"),
            Some(MemPageResult::Found(_))
        ));
    }

    #[test]
    fn sealed_overlay_reads_latest_hashed_batch_first() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            1u64.to_le_bytes().to_vec(),
            inline(b"v1".to_vec()),
            OpType::Insert,
            10,
        )]);
        overlay.append_hashed_wal_refs(vec![(
            1u64.to_le_bytes().to_vec(),
            inline(b"v2".to_vec()),
            OpType::Insert,
            20,
        )]);

        let lookup = overlay
            .get_hashed_wal_ref(&1u64.to_le_bytes())
            .expect("missing hashed lookup");
        assert_eq!(lookup.wal_pos, 20);
        assert_eq!(lookup.value_len, 2);
        assert_eq!(lookup.op_type, OpType::Insert);
    }

    #[test]
    fn sealed_overlay_collect_hashed_wal_ref_batch_prefers_oldest_batches() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            5u64.to_le_bytes().to_vec(),
            inline(b"v1".to_vec()),
            OpType::Insert,
            10,
        )]);
        overlay.append_hashed_wal_refs(vec![(
            5u64.to_le_bytes().to_vec(),
            inline(b"v2".to_vec()),
            OpType::Insert,
            20,
        )]);

        let batch = overlay.collect_hashed_wal_ref_batch(1);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].wal_pos, 10);
    }

    #[test]
    fn sealed_overlay_collect_hashed_wal_ref_batch_includes_older_versions_for_reclaim() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            13u64.to_le_bytes().to_vec(),
            inline(b"v1".to_vec()),
            OpType::Insert,
            10,
        )]);
        overlay.append_hashed_wal_refs(vec![
            (
                13u64.to_le_bytes().to_vec(),
                inline(b"v2".to_vec()),
                OpType::Insert,
                20,
            ),
            (
                14u64.to_le_bytes().to_vec(),
                inline(b"v3".to_vec()),
                OpType::Insert,
                30,
            ),
        ]);

        let batch = overlay.collect_hashed_wal_ref_batch(3);
        assert_eq!(batch.len(), 3);
        assert!(batch
            .iter()
            .any(|record| record.key == 13u64.to_le_bytes().to_vec() && record.wal_pos == 10));
        assert!(batch
            .iter()
            .any(|record| record.key == 13u64.to_le_bytes().to_vec() && record.wal_pos == 20));
        assert!(batch
            .iter()
            .any(|record| record.key == 14u64.to_le_bytes().to_vec() && record.wal_pos == 30));
    }

    #[test]
    fn sealed_overlay_remove_key_clears_hashed_batches() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            7u64.to_le_bytes().to_vec(),
            inline(b"value".to_vec()),
            OpType::Insert,
            44,
        )]);

        assert!(overlay.remove_key(999, &7u64.to_le_bytes()));
        assert!(overlay.get_hashed_wal_ref(&7u64.to_le_bytes()).is_none());
    }

    #[test]
    fn sealed_overlay_remove_hashed_key_if_latest_wal_pos_prunes_stale_versions() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            9u64.to_le_bytes().to_vec(),
            inline(b"v1".to_vec()),
            OpType::Insert,
            10,
        )]);
        overlay.append_hashed_wal_refs(vec![(
            9u64.to_le_bytes().to_vec(),
            inline(b"v2".to_vec()),
            OpType::Insert,
            20,
        )]);

        assert!(overlay.remove_hashed_key_if_latest_wal_pos(&9u64.to_le_bytes(), 20));
        assert!(overlay.get_hashed_wal_ref(&9u64.to_le_bytes()).is_none());
    }

    #[test]
    fn sealed_overlay_remove_hashed_key_if_latest_wal_pos_rejects_stale_ref() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            11u64.to_le_bytes().to_vec(),
            inline(b"v1".to_vec()),
            OpType::Insert,
            10,
        )]);
        overlay.append_hashed_wal_refs(vec![(
            11u64.to_le_bytes().to_vec(),
            inline(b"v2".to_vec()),
            OpType::Insert,
            20,
        )]);

        assert!(!overlay.remove_hashed_key_if_latest_wal_pos(&11u64.to_le_bytes(), 10));
        let lookup = overlay
            .get_hashed_wal_ref(&11u64.to_le_bytes())
            .expect("missing hashed lookup");
        assert_eq!(lookup.wal_pos, 20);
    }

    #[test]
    fn sealed_overlay_collect_hashed_wal_ref_batch_compacts_old_batches() {
        let overlay = SealedOverlayStore::new();
        let key = b"key-21---".to_vec();
        let bucket_idx = hashed_bucket_index(&key);

        for wal_pos in 1u64..=16 {
            overlay.append_hashed_wal_refs(vec![(
                key.clone(),
                inline(wal_pos.to_le_bytes().to_vec()),
                OpType::Insert,
                wal_pos,
            )]);
        }

        let bucket_batch_count_before = {
            let bucket = overlay.hashed_buckets[bucket_idx].read().unwrap();
            bucket.batches.len()
        };
        assert!(bucket_batch_count_before > HASHED_BUCKET_COMPACT_THRESHOLD);

        let batch = overlay.collect_hashed_wal_ref_batch(1);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].wal_pos, 16);

        let bucket_batch_count_after = {
            let bucket = overlay.hashed_buckets[bucket_idx].read().unwrap();
            bucket.batches.len()
        };
        assert!(bucket_batch_count_after < bucket_batch_count_before);
        assert!(bucket_batch_count_after <= HASHED_BUCKET_COMPACT_KEEP_NEWEST + 1);
    }

    #[test]
    fn sealed_overlay_collect_hashed_wal_ref_batch_compacts_old_inline_batches() {
        let overlay = SealedOverlayStore::new();
        let key = 21u64.to_le_bytes().to_vec();
        let bucket_idx = hashed_bucket_index(&key);

        for wal_pos in 1u64..=16 {
            overlay.append_hashed_wal_refs(vec![(
                key.clone(),
                inline(wal_pos.to_le_bytes().to_vec()),
                OpType::Insert,
                wal_pos,
            )]);
        }

        let bucket_batch_count_before = {
            let bucket = overlay.inline_hashed_buckets[bucket_idx].read().unwrap();
            bucket.batches.len()
        };
        assert!(bucket_batch_count_before > HASHED_BUCKET_COMPACT_THRESHOLD);

        let batch = overlay.collect_hashed_wal_ref_batch(1);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].wal_pos, 16);

        let bucket_batch_count_after = {
            let bucket = overlay.inline_hashed_buckets[bucket_idx].read().unwrap();
            bucket.batches.len()
        };
        assert!(bucket_batch_count_after < bucket_batch_count_before);
        assert!(bucket_batch_count_after <= HASHED_BUCKET_COMPACT_KEEP_NEWEST + 1);
    }

    #[test]
    fn sealed_overlay_collect_latest_hashed_wal_ref_batch_prefers_latest_unique_key() {
        let overlay = SealedOverlayStore::new();
        overlay.append_hashed_wal_refs(vec![(
            31u64.to_le_bytes().to_vec(),
            inline(b"v1".to_vec()),
            OpType::Insert,
            10,
        )]);
        overlay.append_hashed_wal_refs(vec![
            (
                31u64.to_le_bytes().to_vec(),
                inline(b"v2".to_vec()),
                OpType::Insert,
                20,
            ),
            (
                32u64.to_le_bytes().to_vec(),
                inline(b"v3".to_vec()),
                OpType::Insert,
                30,
            ),
        ]);

        let batch = overlay.collect_latest_hashed_wal_ref_batch(2);
        assert_eq!(batch.len(), 2);
        assert!(batch
            .iter()
            .any(|record| record.key == 31u64.to_le_bytes().to_vec() && record.wal_pos == 20));
        assert!(batch
            .iter()
            .any(|record| record.key == 32u64.to_le_bytes().to_vec() && record.wal_pos == 30));
        assert!(!batch
            .iter()
            .any(|record| record.key == 31u64.to_le_bytes().to_vec() && record.wal_pos == 10));
    }
}
