use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::{
    nodes::leaf_node::{LeafNode, OpType},
    packed_generation::PackedSealedGeneration,
    utils::hash::{
        fx_dash_map, fx_dash_set, rapid_hash_set, rapid_hash_set_with_capacity, FxDashMap,
        FxDashSet, RapidHashSet,
    },
    value_log::{DurableValueRef, StoredValue, ValueLog},
    wal::{LogEntryImpl, WriteAheadLog},
};

/// Type alias for page records: (key, stored_value, op_type, wal_pos) tuples.
pub(crate) type PageRecords = Vec<(Vec<u8>, StoredValue, OpType, u64)>;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PageFragmentPrune {
    pub(crate) removed_bytes: usize,
    pub(crate) removed_records: usize,
}

#[derive(Clone)]
struct PageRecordMeta {
    suffix_offset: u32,
    suffix_len: u32,
    value_offset: u32,
    value_len: u32,
    external_value_ref: bool,
    op_type: OpType,
    wal_pos: u64,
}

impl PageRecordMeta {
    fn suffix<'a>(&self, buffer: &'a [u8], prefix_len: usize) -> &'a [u8] {
        let start = prefix_len + self.suffix_offset as usize;
        let end = start + self.suffix_len as usize;
        &buffer[start..end]
    }

    fn value<'a>(&self, buffer: &'a [u8], value_data_offset: usize) -> &'a [u8] {
        let start = value_data_offset + self.value_offset as usize;
        let end = start + self.value_len as usize;
        &buffer[start..end]
    }

    fn value_bounds(&self) -> (usize, usize) {
        let start = self.value_offset as usize;
        let end = start + self.value_len as usize;
        (start, end)
    }
}

const PAGE_DELTA_VALUE_BLOB_TAG: u8 = 0xFF;

struct PageDeltaValueBlob<'a> {
    values: &'a [u8],
}

impl<'a> LogEntryImpl<'a> for PageDeltaValueBlob<'a> {
    fn log_size(&self) -> usize {
        std::mem::size_of::<u16>()
            + std::mem::size_of::<u16>()
            + std::mem::size_of::<u8>()
            + std::mem::size_of::<u32>()
            + self.values.len()
    }

    fn write_to_buffer(&self, buffer: &mut [u8]) {
        debug_assert_eq!(buffer.len(), self.log_size());
        buffer[0..2].copy_from_slice(0u16.to_le_bytes().as_ref());
        buffer[2..4].copy_from_slice(0u16.to_le_bytes().as_ref());
        buffer[4] = PAGE_DELTA_VALUE_BLOB_TAG;
        buffer[5..9].copy_from_slice(&(self.values.len() as u32).to_le_bytes());
        buffer[9..].copy_from_slice(self.values);
    }

    fn read_from_buffer(buffer: &'a [u8]) -> Self {
        let len = u32::from_le_bytes(buffer[5..9].try_into().unwrap()) as usize;
        Self {
            values: &buffer[9..9 + len],
        }
    }
}

#[derive(Clone)]
enum PageFragmentValueBacking {
    Inline,
    WalBlob { wal_pos: u64 },
    ValueLogBlob { blob_pos: u64 },
}

#[derive(Clone)]
pub(crate) struct PageFragment {
    records: Vec<PageRecordMeta>,
    data: Vec<u8>,
    prefix_len: u32,
    value_data_offset: u32,
    value_bytes: usize,
    value_backing: PageFragmentValueBacking,
    buffered_bytes: usize,
    min_wal_pos: u64,
    max_wal_pos: u64,
}

impl PageFragment {
    pub(crate) fn from_page_records(records: PageRecords) -> Option<Self> {
        if records.is_empty() {
            return None;
        }

        let prefix_len = common_prefix_len(records.iter().map(|(key, _, _, _)| key.as_slice()));
        let prefix = records[0].0[..prefix_len].to_vec();
        let mut suffix_bytes = 0usize;
        let mut value_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;
        let mut max_wal_pos = 0u64;
        for (key, value, _, wal_pos) in &records {
            suffix_bytes += key.len().saturating_sub(prefix_len);
            value_bytes += value.physical_len();
            min_wal_pos = min_wal_pos.min(*wal_pos);
            max_wal_pos = max_wal_pos.max(*wal_pos);
        }

        Self::from_records_with_prefix(
            records,
            &prefix,
            suffix_bytes,
            value_bytes,
            min_wal_pos,
            max_wal_pos,
        )
    }

    fn from_records_with_prefix(
        records: PageRecords,
        prefix: &[u8],
        suffix_len: usize,
        value_bytes: usize,
        min_wal_pos: u64,
        max_wal_pos: u64,
    ) -> Option<Self> {
        if records.is_empty() {
            return None;
        }

        let mut packed_records = Vec::with_capacity(records.len());
        let mut data = Vec::with_capacity(prefix.len() + suffix_len + value_bytes);
        data.extend_from_slice(prefix);
        for (key, _value, op_type, wal_pos) in &records {
            let suffix = &key[prefix.len()..];
            let suffix_offset = (data.len() - prefix.len()) as u32;
            data.extend_from_slice(suffix);
            packed_records.push(PageRecordMeta {
                suffix_offset,
                suffix_len: suffix.len() as u32,
                value_offset: 0,
                value_len: 0,
                external_value_ref: false,
                op_type: *op_type,
                wal_pos: *wal_pos,
            });
        }
        let value_data_offset = data.len() as u32;
        for ((_, value, _, _), record) in records.into_iter().zip(packed_records.iter_mut()) {
            record.value_offset = (data.len() - value_data_offset as usize) as u32;
            match value {
                StoredValue::Inline(value) => {
                    record.value_len = value.len() as u32;
                    record.external_value_ref = false;
                    data.extend_from_slice(&value);
                }
                StoredValue::DurableRef(value_ref) => {
                    let encoded = value_ref.encode();
                    record.value_len = encoded.len() as u32;
                    record.external_value_ref = true;
                    data.extend_from_slice(&encoded);
                }
            }
        }

        Some(Self {
            records: packed_records,
            data,
            prefix_len: prefix.len() as u32,
            value_data_offset,
            value_bytes,
            value_backing: PageFragmentValueBacking::Inline,
            buffered_bytes: prefix.len() + suffix_len + value_bytes,
            min_wal_pos,
            max_wal_pos,
        })
    }

    pub(crate) fn from_dirty_leaf(node: &LeafNode, wal_pos: u64) -> Option<Self> {
        let prefix = node.get_prefix();
        let mut record_count = 0usize;
        let mut suffix_bytes = 0usize;
        let mut value_bytes = 0usize;

        for meta in node.meta_iter() {
            let op_type = meta.op_type();
            if !op_type.is_dirty() {
                continue;
            }
            let remaining_key = node.get_remaining_key(meta);
            suffix_bytes += remaining_key.len();
            value_bytes += if meta.has_external_value_ref() {
                DurableValueRef::STORED_LEN
            } else {
                node.get_value(meta).len()
            };
            record_count += 1;
        }

        if record_count == 0 {
            return None;
        }

        let mut packed_records = Vec::with_capacity(record_count);
        let mut data = Vec::with_capacity(prefix.len() + suffix_bytes + value_bytes);
        data.extend_from_slice(prefix);
        for meta in node.meta_iter() {
            let op_type = meta.op_type();
            if !op_type.is_dirty() {
                continue;
            }
            let remaining_key = node.get_remaining_key(meta);
            let suffix_offset = (data.len() - prefix.len()) as u32;
            data.extend_from_slice(remaining_key);
            packed_records.push(PageRecordMeta {
                suffix_offset,
                suffix_len: remaining_key.len() as u32,
                value_offset: 0,
                value_len: 0,
                external_value_ref: meta.has_external_value_ref(),
                op_type,
                wal_pos,
            });
        }
        let value_data_offset = data.len() as u32;
        let mut record_idx = 0usize;
        for meta in node.meta_iter() {
            let op_type = meta.op_type();
            if !op_type.is_dirty() {
                continue;
            }
            let record = &mut packed_records[record_idx];
            record.value_offset = (data.len() - value_data_offset as usize) as u32;
            if let Some(value_ref) = node.get_value_ref(meta) {
                let encoded = value_ref.encode();
                record.value_len = encoded.len() as u32;
                record.external_value_ref = true;
                data.extend_from_slice(&encoded);
            } else {
                let value = node.get_value(meta);
                record.value_len = value.len() as u32;
                record.external_value_ref = false;
                data.extend_from_slice(value);
            }
            record_idx += 1;
        }

        Some(Self {
            records: packed_records,
            data,
            prefix_len: prefix.len() as u32,
            value_data_offset,
            value_bytes,
            value_backing: PageFragmentValueBacking::Inline,
            buffered_bytes: prefix.len() + suffix_bytes + value_bytes,
            min_wal_pos: wal_pos,
            max_wal_pos: wal_pos,
        })
    }

    pub(crate) fn record_count(&self) -> usize {
        self.records.len()
    }

    pub(crate) fn buffered_bytes(&self) -> usize {
        self.buffered_bytes
    }

    pub(crate) fn min_wal_pos(&self) -> u64 {
        match self.value_backing {
            PageFragmentValueBacking::WalBlob { wal_pos } => self.min_wal_pos.min(wal_pos),
            PageFragmentValueBacking::Inline | PageFragmentValueBacking::ValueLogBlob { .. } => {
                self.min_wal_pos
            }
        }
    }

    pub(crate) fn max_wal_pos(&self) -> u64 {
        match self.value_backing {
            PageFragmentValueBacking::WalBlob { wal_pos } => self.max_wal_pos.max(wal_pos),
            PageFragmentValueBacking::Inline | PageFragmentValueBacking::ValueLogBlob { .. } => {
                self.max_wal_pos
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub(crate) fn key_bytes(&self) -> usize {
        self.value_data_offset as usize
    }

    pub(crate) fn resident_value_bytes(&self) -> usize {
        matches!(self.value_backing, PageFragmentValueBacking::Inline)
            .then_some(self.value_bytes)
            .unwrap_or(0)
    }

    pub(crate) fn wal_backed_value_bytes(&self) -> usize {
        match self.value_backing {
            PageFragmentValueBacking::Inline => 0,
            PageFragmentValueBacking::WalBlob { .. } => self.value_bytes,
            PageFragmentValueBacking::ValueLogBlob { .. } => 0,
        }
    }

    pub(crate) fn has_wal_backed_values(&self) -> bool {
        matches!(self.value_backing, PageFragmentValueBacking::WalBlob { .. })
    }

    pub(crate) fn value_log_backed_value_bytes(&self) -> usize {
        match self.value_backing {
            PageFragmentValueBacking::ValueLogBlob { .. } => self.value_bytes,
            PageFragmentValueBacking::Inline | PageFragmentValueBacking::WalBlob { .. } => 0,
        }
    }

    pub(crate) fn has_value_log_backed_values(&self) -> bool {
        matches!(
            self.value_backing,
            PageFragmentValueBacking::ValueLogBlob { .. }
        )
    }

    pub(crate) fn max_value_len(&self) -> usize {
        self.records
            .iter()
            .map(|record| record.value_len as usize)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn get(&self, key: &[u8]) -> Option<MemPageResult> {
        if key.len() < self.prefix_len as usize || !key.starts_with(self.prefix()) {
            return None;
        }
        let key_suffix = &key[self.prefix_len as usize..];
        for record in self.records.iter().rev() {
            if record.suffix_len as usize != key_suffix.len()
                || record.suffix(&self.data, self.prefix_len as usize) != key_suffix
            {
                continue;
            }
            return match record.op_type {
                OpType::Insert | OpType::Cache => Some(match &self.value_backing {
                    PageFragmentValueBacking::Inline => {
                        let stored = record.value(&self.data, self.value_data_offset as usize);
                        if record.external_value_ref {
                            MemPageResult::DurableValueRef(
                                DurableValueRef::decode(stored)
                                    .expect("invalid durable value ref in inline page fragment"),
                            )
                        } else {
                            MemPageResult::Found(stored.to_vec())
                        }
                    }
                    PageFragmentValueBacking::WalBlob { wal_pos } => {
                        let (value_offset, value_end) = record.value_bounds();
                        MemPageResult::WalRef {
                            wal_pos: *wal_pos,
                            value_offset,
                            value_len: value_end.saturating_sub(value_offset),
                            external_value_ref: record.external_value_ref,
                        }
                    }
                    PageFragmentValueBacking::ValueLogBlob { blob_pos } => {
                        let (value_offset, value_end) = record.value_bounds();
                        MemPageResult::ValueLogRef {
                            blob_pos: *blob_pos,
                            value_offset,
                            value_len: value_end.saturating_sub(value_offset),
                            external_value_ref: record.external_value_ref,
                        }
                    }
                }),
                OpType::Delete | OpType::Phantom => Some(MemPageResult::Deleted),
            };
        }
        None
    }

    pub(crate) fn into_page_records(self) -> PageRecords {
        let PageFragmentValueBacking::Inline = self.value_backing else {
            panic!("into_page_records requires inline fragment values");
        };
        let PageFragment {
            records,
            data,
            prefix_len,
            value_data_offset,
            ..
        } = self;
        records
            .into_iter()
            .map(|record| {
                let stored_value = if record.external_value_ref {
                    StoredValue::DurableRef(
                        DurableValueRef::decode(record.value(&data, value_data_offset as usize))
                            .expect("invalid durable value ref in page fragment"),
                    )
                } else {
                    StoredValue::Inline(record.value(&data, value_data_offset as usize).to_vec())
                };
                (
                    materialize_key_from_data(&data, prefix_len as usize, &record),
                    stored_value,
                    record.op_type,
                    record.wal_pos,
                )
            })
            .collect()
    }

    pub(crate) fn key_set(&self) -> RapidHashSet<Vec<u8>> {
        self.records
            .iter()
            .map(|record| self.materialize_key(record))
            .collect()
    }

    pub(crate) fn prune_shadowed(&mut self, shadowed: &RapidHashSet<Vec<u8>>) -> PageFragmentPrune {
        if shadowed.is_empty() || self.records.is_empty() {
            return PageFragmentPrune::default();
        }

        let old_bytes = self.buffered_bytes;
        let old_record_count = self.records.len();
        let old_min_wal_pos = self.min_wal_pos;
        let old_max_wal_pos = self.max_wal_pos;

        let prefix = self.prefix().to_vec();
        let inline_values = matches!(self.value_backing, PageFragmentValueBacking::Inline)
            .then_some(self.value_data_offset as usize);
        let shadowed_suffixes: Option<RapidHashSet<&[u8]>> = shadowed
            .iter()
            .all(|key| key.starts_with(&prefix))
            .then(|| {
                shadowed
                    .iter()
                    .map(|key| &key[prefix.len()..])
                    .collect::<RapidHashSet<&[u8]>>()
            });

        let mut kept_record_count = 0usize;
        let mut kept_suffix_bytes = 0usize;
        let mut kept_value_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;
        let mut max_wal_pos = 0u64;
        for record in &self.records {
            let suffix = record.suffix(&self.data, self.prefix_len as usize);
            let is_shadowed = if let Some(shadowed_suffixes) = &shadowed_suffixes {
                shadowed_suffixes.contains(suffix)
            } else {
                shadowed.contains(self.materialize_key(record).as_slice())
            };
            if is_shadowed {
                continue;
            }
            kept_record_count += 1;
            kept_suffix_bytes += suffix.len();
            kept_value_bytes += record.value_len as usize;
            min_wal_pos = min_wal_pos.min(record.wal_pos);
            max_wal_pos = max_wal_pos.max(record.wal_pos);
        }

        if kept_record_count == self.records.len() {
            return PageFragmentPrune::default();
        }

        let mut kept_records = Vec::with_capacity(kept_record_count);
        let mut data = Vec::with_capacity(
            prefix.len() + kept_suffix_bytes + inline_values.map(|_| kept_value_bytes).unwrap_or(0),
        );
        data.extend_from_slice(&prefix);
        let mut next_value_offset = 0u32;
        let mut inline_values_to_copy = Vec::new();

        for record in &self.records {
            let suffix = record.suffix(&self.data, self.prefix_len as usize);
            let is_shadowed = if let Some(shadowed_suffixes) = &shadowed_suffixes {
                shadowed_suffixes.contains(suffix)
            } else {
                shadowed.contains(self.materialize_key(record).as_slice())
            };
            if is_shadowed {
                continue;
            }

            let suffix_offset = (data.len() - prefix.len()) as u32;
            data.extend_from_slice(suffix);
            let value_offset = if inline_values.is_some() {
                let offset = next_value_offset;
                next_value_offset = next_value_offset.saturating_add(record.value_len);
                inline_values_to_copy.push((record.value_bounds(), record.value_len));
                offset
            } else {
                record.value_offset
            };
            kept_records.push(PageRecordMeta {
                suffix_offset,
                suffix_len: suffix.len() as u32,
                value_offset,
                value_len: record.value_len,
                external_value_ref: record.external_value_ref,
                op_type: record.op_type,
                wal_pos: record.wal_pos,
            });
        }

        let value_data_offset = data.len() as u32;
        if let Some(old_value_data_offset) = inline_values {
            for ((value_start, value_end), _) in inline_values_to_copy {
                let start = old_value_data_offset + value_start;
                let end = old_value_data_offset + value_end;
                data.extend_from_slice(&self.data[start..end]);
            }
        }

        self.records = kept_records;
        self.data = data;
        self.prefix_len = prefix.len() as u32;
        self.value_data_offset = value_data_offset;
        self.value_bytes = kept_value_bytes;
        match self.value_backing {
            PageFragmentValueBacking::Inline => {
                self.buffered_bytes = self.key_bytes() + self.value_bytes;
            }
            PageFragmentValueBacking::WalBlob { .. }
            | PageFragmentValueBacking::ValueLogBlob { .. } => {
                self.buffered_bytes = self.key_bytes();
            }
        }
        self.min_wal_pos = if self.records.is_empty() {
            u64::MAX
        } else {
            min_wal_pos
        };
        self.max_wal_pos = if self.records.is_empty() {
            0
        } else {
            max_wal_pos
        };

        debug_assert!(self.buffered_bytes <= old_bytes);
        if self.records.is_empty() {
            debug_assert!(self.min_wal_pos == u64::MAX);
            debug_assert!(self.max_wal_pos == 0);
        } else if old_min_wal_pos != u64::MAX {
            debug_assert!(self.min_wal_pos >= old_min_wal_pos);
            debug_assert!(self.max_wal_pos <= old_max_wal_pos);
        }

        PageFragmentPrune {
            removed_bytes: old_bytes.saturating_sub(self.buffered_bytes),
            removed_records: old_record_count.saturating_sub(self.records.len()),
        }
    }

    pub(crate) fn remove_key(&mut self, key: &[u8]) -> PageFragmentPrune {
        if self.records.is_empty()
            || key.len() < self.prefix_len as usize
            || !key.starts_with(self.prefix())
        {
            return PageFragmentPrune::default();
        }

        let key_suffix = &key[self.prefix_len as usize..];
        let old_bytes = self.buffered_bytes;
        let old_record_count = self.records.len();
        let old_min_wal_pos = self.min_wal_pos;
        let old_max_wal_pos = self.max_wal_pos;
        let prefix = self.prefix().to_vec();
        let inline_values = matches!(self.value_backing, PageFragmentValueBacking::Inline)
            .then_some(self.value_data_offset as usize);

        let mut kept_record_count = 0usize;
        let mut kept_suffix_bytes = 0usize;
        let mut kept_value_bytes = 0usize;
        let mut min_wal_pos = u64::MAX;
        let mut max_wal_pos = 0u64;
        let mut removed_any = false;

        for record in &self.records {
            let suffix = record.suffix(&self.data, self.prefix_len as usize);
            if suffix == key_suffix {
                removed_any = true;
                continue;
            }
            kept_record_count += 1;
            kept_suffix_bytes += suffix.len();
            kept_value_bytes += record.value_len as usize;
            min_wal_pos = min_wal_pos.min(record.wal_pos);
            max_wal_pos = max_wal_pos.max(record.wal_pos);
        }

        if !removed_any {
            return PageFragmentPrune::default();
        }

        let mut kept_records = Vec::with_capacity(kept_record_count);
        let mut data = Vec::with_capacity(
            prefix.len() + kept_suffix_bytes + inline_values.map(|_| kept_value_bytes).unwrap_or(0),
        );
        data.extend_from_slice(&prefix);
        let mut next_value_offset = 0u32;
        let mut inline_values_to_copy = Vec::new();

        for record in &self.records {
            let suffix = record.suffix(&self.data, self.prefix_len as usize);
            if suffix == key_suffix {
                continue;
            }

            let suffix_offset = (data.len() - prefix.len()) as u32;
            data.extend_from_slice(suffix);
            let value_offset = if inline_values.is_some() {
                let offset = next_value_offset;
                next_value_offset = next_value_offset.saturating_add(record.value_len);
                inline_values_to_copy.push((record.value_bounds(), record.value_len));
                offset
            } else {
                record.value_offset
            };
            kept_records.push(PageRecordMeta {
                suffix_offset,
                suffix_len: suffix.len() as u32,
                value_offset,
                value_len: record.value_len,
                external_value_ref: record.external_value_ref,
                op_type: record.op_type,
                wal_pos: record.wal_pos,
            });
        }

        let value_data_offset = data.len() as u32;
        if let Some(old_value_data_offset) = inline_values {
            for ((value_start, value_end), _) in inline_values_to_copy {
                let start = old_value_data_offset + value_start;
                let end = old_value_data_offset + value_end;
                data.extend_from_slice(&self.data[start..end]);
            }
        }

        self.records = kept_records;
        self.data = data;
        self.prefix_len = prefix.len() as u32;
        self.value_data_offset = value_data_offset;
        self.value_bytes = kept_value_bytes;
        match self.value_backing {
            PageFragmentValueBacking::Inline => {
                self.buffered_bytes = self.key_bytes() + self.value_bytes;
            }
            PageFragmentValueBacking::WalBlob { .. }
            | PageFragmentValueBacking::ValueLogBlob { .. } => {
                self.buffered_bytes = self.key_bytes();
            }
        }
        self.min_wal_pos = if self.records.is_empty() {
            u64::MAX
        } else {
            min_wal_pos
        };
        self.max_wal_pos = if self.records.is_empty() {
            0
        } else {
            max_wal_pos
        };

        debug_assert!(self.buffered_bytes <= old_bytes);
        if self.records.is_empty() {
            debug_assert!(self.min_wal_pos == u64::MAX);
            debug_assert!(self.max_wal_pos == 0);
        } else if old_min_wal_pos != u64::MAX {
            debug_assert!(self.min_wal_pos >= old_min_wal_pos);
            debug_assert!(self.max_wal_pos <= old_max_wal_pos);
        }

        PageFragmentPrune {
            removed_bytes: old_bytes.saturating_sub(self.buffered_bytes),
            removed_records: old_record_count.saturating_sub(self.records.len()),
        }
    }

    pub(crate) fn ensure_values_wal_backed(&mut self, wal: &WriteAheadLog) -> usize {
        if self.records.is_empty() || self.value_bytes == 0 {
            return 0;
        }

        let PageFragmentValueBacking::Inline = self.value_backing else {
            return 0;
        };

        let dropped_bytes = self.value_bytes;
        let blob = PageDeltaValueBlob {
            values: &self.data[self.value_data_offset as usize..],
        };
        let (_lsn, wal_pos, _append_stats) = wal.append(&blob);
        self.value_backing = PageFragmentValueBacking::WalBlob {
            wal_pos: wal_pos as u64,
        };
        self.data.truncate(self.value_data_offset as usize);
        self.buffered_bytes = self.key_bytes();
        dropped_bytes
    }

    pub(crate) fn ensure_values_value_log_backed(&mut self, value_log: &ValueLog) -> usize {
        if self.records.is_empty() || self.value_bytes == 0 {
            return 0;
        }

        let PageFragmentValueBacking::Inline = self.value_backing else {
            return 0;
        };

        let dropped_bytes = self.value_bytes;
        let blob_pos = value_log
            .append_blob(&self.data[self.value_data_offset as usize..])
            .expect("failed to append page-delta values to value log");
        self.value_backing = PageFragmentValueBacking::ValueLogBlob { blob_pos };
        self.data.truncate(self.value_data_offset as usize);
        self.buffered_bytes = self.key_bytes();
        dropped_bytes
    }

    pub(crate) fn materialize_records(
        &self,
        wal: Option<&WriteAheadLog>,
        value_log: Option<&ValueLog>,
    ) -> PageRecords {
        self.records
            .iter()
            .map(|record| {
                let value = if matches!(record.op_type, OpType::Insert | OpType::Cache) {
                    match &self.value_backing {
                        PageFragmentValueBacking::Inline => {
                            let stored =
                                record.value(&self.data, self.value_data_offset as usize);
                            if record.external_value_ref {
                                StoredValue::DurableRef(
                                    DurableValueRef::decode(stored).expect(
                                        "invalid durable value ref in inline page-delta fragment",
                                    ),
                                )
                            } else {
                                StoredValue::Inline(stored.to_vec())
                            }
                        }
                        PageFragmentValueBacking::WalBlob { wal_pos } => {
                            let Some(wal) = wal else {
                                panic!(
                                    "WAL required to materialize wal-backed page-delta fragment"
                                );
                            };
                            let mut stored = vec![0u8; record.value_len as usize];
                            wal.read_page_delta_value_blob_at(
                                *wal_pos,
                                record.value_offset as usize,
                                record.value_len as usize,
                                &mut stored,
                            )
                            .expect("failed to read page-delta value blob from WAL");
                            if record.external_value_ref {
                                StoredValue::DurableRef(
                                    DurableValueRef::decode(&stored).expect(
                                        "invalid durable value ref in wal-backed page-delta fragment",
                                    ),
                                )
                            } else {
                                StoredValue::Inline(stored)
                            }
                        }
                        PageFragmentValueBacking::ValueLogBlob { blob_pos } => {
                            let Some(value_log) = value_log else {
                                panic!(
                                    "value log required to materialize value-log-backed page-delta fragment"
                                );
                            };
                            let mut stored = vec![0u8; record.value_len as usize];
                            value_log
                                .read_blob_at(
                                    *blob_pos,
                                    record.value_offset as usize,
                                    record.value_len as usize,
                                    &mut stored,
                                )
                                .expect("failed to read page-delta value blob from value log");
                            if record.external_value_ref {
                                StoredValue::DurableRef(
                                    DurableValueRef::decode(&stored).expect(
                                        "invalid durable value ref in value-log-backed page-delta fragment",
                                    ),
                                )
                            } else {
                                StoredValue::Inline(stored)
                            }
                        }
                    }
                } else {
                    StoredValue::Inline(Vec::new())
                };
                (
                    self.materialize_key(record),
                    value,
                    record.op_type,
                    record.wal_pos,
                )
            })
            .collect()
    }

    fn prefix(&self) -> &[u8] {
        &self.data[..self.prefix_len as usize]
    }

    fn materialize_key(&self, record: &PageRecordMeta) -> Vec<u8> {
        let suffix = record.suffix(&self.data, self.prefix_len as usize);
        let mut key = Vec::with_capacity(self.prefix_len as usize + suffix.len());
        key.extend_from_slice(self.prefix());
        key.extend_from_slice(suffix);
        key
    }
}

fn common_prefix_len<'a>(mut keys: impl Iterator<Item = &'a [u8]>) -> usize {
    let Some(first) = keys.next() else {
        return 0;
    };
    let mut prefix_len = first.len();
    for key in keys {
        prefix_len = prefix_len.min(key.len());
        while prefix_len > 0 && first[..prefix_len] != key[..prefix_len] {
            prefix_len -= 1;
        }
        if prefix_len == 0 {
            break;
        }
    }
    prefix_len
}

fn materialize_key_from_data(data: &[u8], prefix_len: usize, record: &PageRecordMeta) -> Vec<u8> {
    let suffix = record.suffix(data, prefix_len);
    let mut key = Vec::with_capacity(prefix_len + suffix.len());
    key.extend_from_slice(&data[..prefix_len]);
    key.extend_from_slice(suffix);
    key
}

pub(crate) struct ActivePageReplay {
    records: BTreeMap<Vec<u8>, (StoredValue, OpType, u64)>,
    fragments: VecDeque<PageFragment>,
}

impl ActivePageReplay {
    fn from_mem_page(page: MemPage) -> Self {
        Self {
            records: page.records,
            fragments: page.fragments,
        }
    }

    pub(crate) fn unique_records_newest_first(&self, skip_key: &[u8]) -> PageRecords {
        let mut seen = rapid_hash_set();
        if !skip_key.is_empty() {
            seen.insert(skip_key.to_vec());
        }

        let mut out = Vec::new();
        for fragment in self.fragments.iter().rev() {
            for (key, value, op_type, wal_pos) in
                fragment.materialize_records(None, None).into_iter().rev()
            {
                if seen.insert(key.clone()) {
                    out.push((key, value, op_type, wal_pos));
                }
            }
        }
        for (key, (value, op_type, wal_pos)) in self.records.iter().rev() {
            if seen.insert(key.clone()) {
                out.push((key.clone(), value.clone(), *op_type, *wal_pos));
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
struct FlushCandidate {
    page_offset: usize,
    pid_id: u64,
    buffered_bytes: usize,
    min_wal_pos: u64,
}

/// Per-page in-memory record state.
/// Stores the latest value for each key, deduplicated and sorted.
struct MemPage {
    /// key → (value, op_type, wal_pos). Sorted by key (BTreeMap).
    /// wal_pos tracks the WAL cursor position when this record was evicted,
    /// used for safe_cursor advancement in the ring buffer WAL.
    records: BTreeMap<Vec<u8>, (StoredValue, OpType, u64)>,
    /// PageID (as_id() value, without ID_MASK) for this page, used by flush to acquire write lock
    pid_id: u64,
    /// Recently evicted page-local deltas waiting to be compacted into `records`.
    ///
    /// Keeping eviction batches as page fragments makes CB eviction much cheaper:
    /// we can hand over one owned batch instead of reinserting every key into the
    /// deduplicated BTreeMap while the foreground is under pressure. Flush/split/
    /// scan paths compact these fragments when they actually need a merged view.
    fragments: VecDeque<PageFragment>,
    buffered_bytes: usize,
    cached_min_wal_pos: AtomicU64,
    cached_min_dirty: AtomicBool,
    flush_queued: AtomicBool,
}

impl MemPage {
    fn new(pid_id: u64) -> Self {
        Self {
            records: BTreeMap::new(),
            pid_id,
            fragments: VecDeque::new(),
            buffered_bytes: 0,
            cached_min_wal_pos: AtomicU64::new(u64::MAX),
            cached_min_dirty: AtomicBool::new(false),
            flush_queued: AtomicBool::new(false),
        }
    }

    /// Returns the minimum WAL position across all records in this page.
    fn min_wal_pos(&self) -> Option<u64> {
        if self.fragments.is_empty() {
            return self.raw_min_wal_pos();
        }

        let mut oldest: Option<u64> = None;
        let mut seen = rapid_hash_set();

        for fragment in self.fragments.iter().rev() {
            let fragment_backing_wal = match fragment.value_backing {
                PageFragmentValueBacking::WalBlob { wal_pos } => Some(wal_pos),
                PageFragmentValueBacking::Inline
                | PageFragmentValueBacking::ValueLogBlob { .. } => None,
            };

            for record in fragment.records.iter().rev() {
                let key = fragment.materialize_key(record);
                if !seen.insert(key) {
                    continue;
                }

                let mut live_pos = record.wal_pos;
                if matches!(record.op_type, OpType::Insert | OpType::Cache) {
                    if let Some(blob_wal_pos) = fragment_backing_wal {
                        live_pos = live_pos.min(blob_wal_pos);
                    }
                }

                oldest = Some(match oldest {
                    Some(current) => current.min(live_pos),
                    None => live_pos,
                });
            }
        }

        for (key, (_value, op_type, wal_pos)) in &self.records {
            if !seen.insert(key.clone()) {
                continue;
            }

            let live_pos = match op_type {
                OpType::Insert | OpType::Cache | OpType::Delete | OpType::Phantom => *wal_pos,
            };
            oldest = Some(match oldest {
                Some(current) => current.min(live_pos),
                None => live_pos,
            });
        }

        oldest
    }

    fn note_upsert(&self, old_wal_pos: Option<u64>, new_wal_pos: u64) {
        let cached = self.cached_min_wal_pos.load(Ordering::Relaxed);

        match old_wal_pos {
            None => {
                if cached == u64::MAX || new_wal_pos < cached {
                    self.cached_min_wal_pos
                        .store(new_wal_pos, Ordering::Relaxed);
                    self.cached_min_dirty.store(false, Ordering::Relaxed);
                }
            }
            Some(old_wal_pos) => {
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
        if self.records.is_empty() {
            self.cached_min_wal_pos.store(u64::MAX, Ordering::Relaxed);
            self.cached_min_dirty.store(false, Ordering::Relaxed);
            return;
        }

        if self.cached_min_wal_pos.load(Ordering::Relaxed) == removed_wal_pos {
            self.cached_min_dirty.store(true, Ordering::Relaxed);
        }
    }

    fn note_bulk_change(&self) {
        if self.records.is_empty() && self.fragments.is_empty() {
            self.cached_min_wal_pos.store(u64::MAX, Ordering::Relaxed);
            self.cached_min_dirty.store(false, Ordering::Relaxed);
        } else {
            self.cached_min_dirty.store(true, Ordering::Relaxed);
        }
    }

    fn buffered_bytes(&self) -> usize {
        self.buffered_bytes
    }

    fn is_empty(&self) -> bool {
        self.records.is_empty() && self.fragments.is_empty()
    }

    fn append_fragment(&mut self, fragment: PageFragment) -> usize {
        if fragment.is_empty() {
            return 0;
        }

        let added_bytes = fragment.buffered_bytes();
        let min_fragment_wal = fragment.min_wal_pos();
        self.fragments.push_back(fragment);
        self.buffered_bytes += added_bytes;
        let cached = self.cached_min_wal_pos.load(Ordering::Relaxed);
        if cached == u64::MAX || min_fragment_wal < cached {
            self.cached_min_wal_pos
                .store(min_fragment_wal, Ordering::Relaxed);
            self.cached_min_dirty.store(false, Ordering::Relaxed);
        } else {
            self.cached_min_dirty.store(true, Ordering::Relaxed);
        }

        added_bytes
    }

    fn raw_min_wal_pos(&self) -> Option<u64> {
        if self.records.is_empty() && self.fragments.is_empty() {
            return None;
        }

        let cached = self.cached_min_wal_pos.load(Ordering::Relaxed);
        let dirty = self.cached_min_dirty.load(Ordering::Relaxed);
        if !dirty && cached != u64::MAX {
            return Some(cached);
        }

        let records_min = self.records.values().map(|(_, _, pos)| *pos).min();
        let fragments_min = self
            .fragments
            .iter()
            .map(|fragment| fragment.min_wal_pos())
            .min();
        let min = match (records_min, fragments_min) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        self.cached_min_wal_pos.store(min, Ordering::Relaxed);
        self.cached_min_dirty.store(false, Ordering::Relaxed);
        Some(min)
    }

    fn latest_records_snapshot(&self) -> BTreeMap<Vec<u8>, (StoredValue, OpType, u64)> {
        let mut merged = self.records.clone();
        for fragment in &self.fragments {
            for (key, value, op_type, wal_pos) in fragment.materialize_records(None, None) {
                merged.insert(key, (value, op_type, wal_pos));
            }
        }
        merged
    }

    fn compact_fragments(&mut self) {
        if self.fragments.is_empty() {
            return;
        }

        let mut merged = std::mem::take(&mut self.records);
        while let Some(fragment) = self.fragments.pop_front() {
            for (key, value, op_type, wal_pos) in fragment.into_page_records() {
                merged.insert(key, (value, op_type, wal_pos));
            }
        }

        self.records = merged;
        self.buffered_bytes = self
            .records
            .iter()
            .map(|(key, (value, _, _))| key.len() + value.len())
            .sum();
        self.note_bulk_change();
    }
}

/// In-memory page store keyed by disk offset.
/// Holds all pending (unflushed) record operations per page.
/// Deduplicates by key (latest op wins). Sorted for efficient merge.
struct MemPageGeneration {
    pages: FxDashMap<usize, MemPage>,
    total_bytes: AtomicUsize,
    flush_candidates: FxDashSet<usize>,
}

impl MemPageGeneration {
    fn new() -> Self {
        Self {
            pages: fx_dash_map(),
            total_bytes: AtomicUsize::new(0),
            flush_candidates: fx_dash_set(),
        }
    }

    fn enqueue_flush_candidate_entry(&self, page_offset: usize, page: &MemPage) {
        if page.is_empty() {
            return;
        }
        if !page.flush_queued.swap(true, Ordering::AcqRel) {
            self.flush_candidates.insert(page_offset);
        }
    }

    fn enqueue_flush_candidate(&self, page_offset: usize) {
        let Some(page) = self.pages.get(&page_offset) else {
            return;
        };
        self.enqueue_flush_candidate_entry(page_offset, page.value());
    }

    fn seed_flush_candidates(&self, max_pages: usize) {
        if max_pages == 0 {
            return;
        }

        if !self.flush_candidates.is_empty() {
            return;
        }

        for entry in self.pages.iter().take(max_pages) {
            self.enqueue_flush_candidate_entry(*entry.key(), entry.value());
        }
    }

    fn candidate_sample_limit(&self, max_pages: usize) -> usize {
        const SAMPLE_MULTIPLIER: usize = 16;
        const MIN_SAMPLE: usize = 256;
        const MAX_SAMPLE: usize = 8_192;

        if max_pages == usize::MAX {
            return self.pages.len();
        }

        max_pages
            .saturating_mul(SAMPLE_MULTIPLIER)
            .clamp(MIN_SAMPLE, MAX_SAMPLE)
    }

    fn collect_flush_candidates(&self, max_pages: usize) -> Vec<FlushCandidate> {
        let sample_limit = self.candidate_sample_limit(max_pages).max(max_pages.min(1));
        self.seed_flush_candidates(sample_limit);

        let popped: Vec<usize> = self
            .flush_candidates
            .iter()
            .take(sample_limit)
            .map(|entry| *entry.key())
            .collect();

        let mut candidates = Vec::with_capacity(popped.len());
        let mut seen = rapid_hash_set_with_capacity(popped.len());
        for page_offset in popped {
            if !seen.insert(page_offset) {
                continue;
            }
            if self.flush_candidates.remove(&page_offset).is_none() {
                continue;
            }
            let Some(page) = self.pages.get(&page_offset) else {
                continue;
            };
            page.flush_queued.store(false, Ordering::Release);
            if page.is_empty() {
                continue;
            }
            candidates.push(FlushCandidate {
                page_offset,
                pid_id: page.pid_id,
                buffered_bytes: page.buffered_bytes(),
                min_wal_pos: page.min_wal_pos().unwrap_or(u64::MAX),
            });
        }

        candidates
    }

    fn requeue_candidates(&self, candidates: &[FlushCandidate]) {
        if candidates.is_empty() {
            return;
        }

        for candidate in candidates {
            let Some(page) = self.pages.get(&candidate.page_offset) else {
                continue;
            };
            self.enqueue_flush_candidate_entry(candidate.page_offset, page.value());
        }
    }

    fn compact_entry(&self, entry: &mut dashmap::mapref::one::RefMut<'_, usize, MemPage>) {
        if entry.fragments.is_empty() {
            return;
        }

        let old_bytes = entry.buffered_bytes;
        entry.compact_fragments();
        let new_bytes = entry.buffered_bytes;
        match new_bytes.cmp(&old_bytes) {
            std::cmp::Ordering::Less => {
                self.total_bytes
                    .fetch_sub(old_bytes - new_bytes, Ordering::Relaxed);
            }
            std::cmp::Ordering::Greater => {
                self.total_bytes
                    .fetch_add(new_bytes - old_bytes, Ordering::Relaxed);
            }
            std::cmp::Ordering::Equal => {}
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
        self.upsert_stored(
            page_offset,
            key,
            StoredValue::Inline(value.to_vec()),
            op_type,
            wal_pos,
            pid_id,
        );
    }

    pub(crate) fn upsert_stored(
        &self,
        page_offset: usize,
        key: &[u8],
        value: StoredValue,
        op_type: OpType,
        wal_pos: u64,
        pid_id: u64,
    ) {
        {
            let mut entry = self
                .pages
                .entry(page_offset)
                .or_insert_with(|| MemPage::new(pid_id));
            let Some(fragment) =
                PageFragment::from_page_records(vec![(key.to_vec(), value, op_type, wal_pos)])
            else {
                return;
            };
            let added_bytes = entry.append_fragment(fragment);
            self.total_bytes.fetch_add(added_bytes, Ordering::Relaxed);
        }
        self.enqueue_flush_candidate(page_offset);
    }

    /// Insert or update many records for the same page under a single page lookup.
    pub fn upsert_page(
        &self,
        page_offset: usize,
        records: Vec<(Vec<u8>, Vec<u8>, OpType)>,
        wal_pos: u64,
        pid_id: u64,
    ) {
        if records.is_empty() {
            return;
        }

        {
            let mut entry = self
                .pages
                .entry(page_offset)
                .or_insert_with(|| MemPage::new(pid_id));
            let fragment: PageRecords = records
                .into_iter()
                .map(|(key, value, op_type)| (key, StoredValue::Inline(value), op_type, wal_pos))
                .collect();
            let Some(fragment) = PageFragment::from_page_records(fragment) else {
                return;
            };
            let added_bytes = entry.append_fragment(fragment);
            self.total_bytes.fetch_add(added_bytes, Ordering::Relaxed);
        }
        self.enqueue_flush_candidate(page_offset);
    }

    /// Insert or update many records for the same page, preserving each record's WAL position.
    pub fn upsert_page_with_wal_records(
        &self,
        page_offset: usize,
        records: PageRecords,
        pid_id: u64,
    ) {
        if records.is_empty() {
            return;
        }

        {
            let mut entry = self
                .pages
                .entry(page_offset)
                .or_insert_with(|| MemPage::new(pid_id));
            let Some(fragment) = PageFragment::from_page_records(records) else {
                return;
            };
            let added_bytes = entry.append_fragment(fragment);
            self.total_bytes.fetch_add(added_bytes, Ordering::Relaxed);
        }
        self.enqueue_flush_candidate(page_offset);
    }

    pub(crate) fn upsert_packed_fragment(
        &self,
        page_offset: usize,
        fragment: PageFragment,
        pid_id: u64,
    ) {
        if fragment.is_empty() {
            return;
        }

        {
            let mut entry = self
                .pages
                .entry(page_offset)
                .or_insert_with(|| MemPage::new(pid_id));
            let added_bytes = entry.append_fragment(fragment);
            self.total_bytes.fetch_add(added_bytes, Ordering::Relaxed);
        }
        self.enqueue_flush_candidate(page_offset);
    }

    pub(crate) fn upsert_packed_fragments_batch(
        &self,
        mut fragments: Vec<(usize, u64, PageFragment)>,
    ) {
        if fragments.is_empty() {
            return;
        }

        fragments.sort_unstable_by(|(page_a, _, _), (page_b, _, _)| page_a.cmp(page_b));

        let mut total_added_bytes = 0usize;
        let mut to_queue = Vec::new();
        let mut iter = fragments.into_iter().peekable();
        while let Some((page_offset, pid_id, fragment)) = iter.next() {
            let mut entry = self
                .pages
                .entry(page_offset)
                .or_insert_with(|| MemPage::new(pid_id));

            if !fragment.is_empty() {
                total_added_bytes += entry.append_fragment(fragment);
            }

            while let Some((next_page_offset, _next_pid_id, _)) = iter.peek() {
                if *next_page_offset != page_offset {
                    break;
                }
                let (_same_page_offset, same_pid_id, same_fragment) = iter.next().unwrap();
                debug_assert_eq!(same_pid_id, pid_id);
                if !same_fragment.is_empty() {
                    total_added_bytes += entry.append_fragment(same_fragment);
                }
            }

            if !entry.is_empty() && !entry.flush_queued.swap(true, Ordering::AcqRel) {
                to_queue.push(page_offset);
            }
        }

        if total_added_bytes > 0 {
            self.total_bytes
                .fetch_add(total_added_bytes, Ordering::Relaxed);
        }

        if to_queue.is_empty() {
            return;
        }

        for page_offset in to_queue {
            self.flush_candidates.insert(page_offset);
        }
    }

    /// Look up a key in a specific page. Returns the latest value/delete status.
    /// Used in Phase 3 (read path through MemPageStore).
    pub fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        if let Some(page) = self.pages.get(&page_offset) {
            for fragment in page.fragments.iter().rev() {
                if let Some(result) = fragment.get(key) {
                    return Some(result);
                }
            }
            if let Some((value, op_type, _)) = page.records.get(key) {
                return match op_type {
                    OpType::Insert | OpType::Cache => Some(match value {
                        StoredValue::Inline(value) => MemPageResult::Found(value.clone()),
                        StoredValue::DurableRef(value_ref) => {
                            MemPageResult::DurableValueRef(*value_ref)
                        }
                    }),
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

    pub fn contains_page(&self, page_offset: usize) -> bool {
        self.pages.contains_key(&page_offset)
    }

    pub(crate) fn snapshot_page(&self, page_offset: usize) -> Option<PageRecords> {
        let page = self.pages.get(&page_offset)?;
        Some(
            page.latest_records_snapshot()
                .into_iter()
                .map(|(key, (value, op, wal_pos))| (key, value, op, wal_pos))
                .collect(),
        )
    }

    /// Drain all pages, returning them with their sorted records.
    #[allow(dead_code)]
    pub(crate) fn drain_all(&self) -> Vec<(usize, PageRecords)> {
        let mut result = Vec::with_capacity(self.pages.len());
        self.pages.retain(|&page_offset, page| {
            let records: PageRecords = page
                .latest_records_snapshot()
                .into_iter()
                .map(|(k, (v, op, wal_pos))| (k, v, op, wal_pos))
                .collect();
            result.push((page_offset, records));
            false // remove entry
        });
        self.total_bytes.store(0, Ordering::Relaxed);
        result
    }

    /// Redistribute records from old_page to new_page based on a split key.
    /// Records with keys >= split_key are moved to new_page.
    pub(crate) fn redistribute(
        &self,
        old_page_offset: usize,
        new_page_offset: usize,
        new_pid_id: u64,
        split_key: &[u8],
    ) {
        let mut entry = match self.pages.get_mut(&old_page_offset) {
            Some(e) => e,
            None => return,
        };
        self.compact_entry(&mut entry);

        let keys_to_move: Vec<Vec<u8>> = entry
            .records
            .range::<Vec<u8>, _>(split_key.to_vec()..)
            .map(|(k, _)| k.clone())
            .collect();

        if keys_to_move.is_empty() {
            return;
        }

        let mut to_move = Vec::with_capacity(keys_to_move.len());
        let mut bytes_moved = 0usize;
        for key in &keys_to_move {
            if let Some((value, op, wal_pos)) = entry.records.remove(key) {
                bytes_moved += key.len() + value.len();
                to_move.push((key.clone(), value, op, wal_pos));
            }
        }
        entry.note_bulk_change();
        entry.buffered_bytes = entry.buffered_bytes.saturating_sub(bytes_moved);
        drop(entry);

        if bytes_moved > 0 {
            self.total_bytes
                .fetch_sub(bytes_moved, std::sync::atomic::Ordering::Relaxed);
        }

        self.enqueue_flush_candidate(old_page_offset);

        for (key, value, op, wal_pos) in to_move {
            self.upsert_stored(new_page_offset, &key, value, op, wal_pos, new_pid_id);
        }
    }

    /// Remove a specific page (e.g., after merge-on-transition).
    #[allow(dead_code)]
    pub(crate) fn remove_page(&self, page_offset: usize) {
        if let Some(mut entry) = self.pages.get_mut(&page_offset) {
            self.compact_entry(&mut entry);
        }
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            let bytes: usize = page
                .records
                .iter()
                .map(|(k, (v, _, _))| k.len() + v.len())
                .sum();
            self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Remove a specific key from a page overlay.
    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let mut entry = match self.pages.get_mut(&page_offset) {
            Some(entry) => entry,
            None => return false,
        };
        self.compact_entry(&mut entry);

        let Some((value, _op, wal_pos)) = entry.records.remove(key) else {
            return false;
        };

        let removed_bytes = key.len() + value.len();
        entry.buffered_bytes = entry.buffered_bytes.saturating_sub(removed_bytes);
        entry.note_removed(wal_pos);
        let became_empty = entry.records.is_empty();
        drop(entry);

        self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);

        if became_empty {
            self.pages.remove(&page_offset);
        }

        true
    }

    /// Select up to `max_pages` pages for flushing, prioritizing pages
    /// with the lowest min WAL position. This ensures entries pinning
    /// the WAL safe_cursor get flushed first.
    ///
    /// Uses a bounded heap: O(N) scan with O(max_pages) heap, avoiding
    /// O(N log N) full sort. Total: O(N log K) where K = max_pages.
    /// Does NOT remove pages — use take_batch() after acquiring locks.
    #[allow(dead_code)]
    pub fn select_oldest(&self, max_pages: usize) -> Vec<(usize, u64, u64)> {
        let mut candidates = self.collect_flush_candidates(max_pages);
        if candidates.is_empty() {
            return Vec::new();
        }

        candidates.sort_unstable_by(|a, b| {
            a.min_wal_pos
                .cmp(&b.min_wal_pos)
                .then_with(|| a.page_offset.cmp(&b.page_offset))
        });

        let keep = if max_pages == usize::MAX {
            candidates.len()
        } else {
            candidates.len().min(max_pages)
        };
        let leftovers = candidates.split_off(keep);
        self.requeue_candidates(&leftovers);

        candidates
            .into_iter()
            .map(|candidate| {
                (
                    candidate.page_offset,
                    candidate.pid_id,
                    candidate.min_wal_pos,
                )
            })
            .collect()
    }

    /// Select up to `max_pages` pages for flushing, prioritizing the pages with the
    /// largest buffered writeback. This amortizes the unavoidable base-page read cost
    /// across more merged records when we are not under WAL reclaim pressure.
    pub fn select_largest(&self, max_pages: usize) -> Vec<(usize, u64)> {
        let mut candidates = self.collect_flush_candidates(max_pages);
        if candidates.is_empty() {
            return Vec::new();
        }

        candidates.sort_unstable_by(|a, b| {
            b.buffered_bytes
                .cmp(&a.buffered_bytes)
                .then_with(|| a.page_offset.cmp(&b.page_offset))
        });

        let keep = if max_pages == usize::MAX {
            candidates.len()
        } else {
            candidates.len().min(max_pages)
        };
        let leftovers = candidates.split_off(keep);
        self.requeue_candidates(&leftovers);

        candidates
            .into_iter()
            .map(|candidate| (candidate.page_offset, candidate.pid_id))
            .collect()
    }

    /// Select up to `max_pages` pages for flushing, prioritizing the pages with the
    /// smallest buffered writeback. This is useful when we are constrained by page
    /// count rather than payload bytes, because it frees mem_pages containers with
    /// the least foreground flush work.
    pub fn select_smallest(&self, max_pages: usize) -> Vec<(usize, u64)> {
        let mut candidates = self.collect_flush_candidates(max_pages);
        if candidates.is_empty() {
            return Vec::new();
        }

        candidates.sort_unstable_by(|a, b| {
            a.buffered_bytes
                .cmp(&b.buffered_bytes)
                .then_with(|| a.page_offset.cmp(&b.page_offset))
        });

        let keep = if max_pages == usize::MAX {
            candidates.len()
        } else {
            candidates.len().min(max_pages)
        };
        let leftovers = candidates.split_off(keep);
        self.requeue_candidates(&leftovers);

        candidates
            .into_iter()
            .map(|candidate| (candidate.page_offset, candidate.pid_id))
            .collect()
    }

    /// Take up to `max_records` from a page. Returns the taken records.
    /// Remaining records stay in the page. If the page becomes empty, removes it.
    pub(crate) fn take_batch(&self, page_offset: usize, max_records: usize) -> Option<PageRecords> {
        let mut entry = self.pages.get_mut(&page_offset)?;
        if max_records == 0 {
            return None;
        }
        if entry.is_empty() {
            drop(entry);
            self.pages.remove(&page_offset);
            return None;
        }

        let mut remaining = max_records;
        let mut taken = Vec::with_capacity(max_records.min(entry.records.len()));
        let mut bytes_taken = 0usize;
        let mut fragment_changed = false;

        if !entry.records.is_empty() {
            let take_count = remaining.min(entry.records.len());

            // Flush the oldest WAL-pinned compacted records first. Taking keys in
            // lexical order can leave a single old record stranded in a hot page
            // forever, which prevents min_oldest_lsn() from advancing and stalls
            // WAL reuse.
            let mut keys_to_take: Vec<(u64, Vec<u8>)> = entry
                .records
                .iter()
                .map(|(key, (_value, _op, wal_pos))| (*wal_pos, key.clone()))
                .collect();
            keys_to_take.sort_unstable_by(|(wal_a, key_a), (wal_b, key_b)| {
                wal_a.cmp(wal_b).then_with(|| key_a.cmp(key_b))
            });

            for (_wal_pos, key) in keys_to_take.into_iter().take(take_count) {
                if let Some((value, op, wal_pos)) = entry.records.remove(&key) {
                    bytes_taken += key.len() + value.len();
                    taken.push((key, value, op, wal_pos));
                    entry.note_removed(wal_pos);
                    remaining = remaining.saturating_sub(1);
                }
            }
        }

        while remaining > 0 {
            let Some((fragment_idx, _)) = entry
                .fragments
                .iter()
                .enumerate()
                .map(|(idx, fragment)| (idx, fragment.min_wal_pos()))
                .min_by(|(idx_a, wal_a), (idx_b, wal_b)| {
                    wal_a.cmp(wal_b).then_with(|| idx_a.cmp(idx_b))
                })
            else {
                break;
            };
            let Some(fragment) = entry.fragments.remove(fragment_idx) else {
                break;
            };
            fragment_changed = true;
            let mut records = fragment.into_page_records();
            records.sort_unstable_by(|(key_a, _, _, wal_a), (key_b, _, _, wal_b)| {
                wal_a.cmp(wal_b).then_with(|| key_a.cmp(key_b))
            });

            if records.len() <= remaining {
                bytes_taken += records
                    .iter()
                    .map(|(key, value, _, _)| key.len() + value.len())
                    .sum::<usize>();
                remaining -= records.len();
                taken.extend(records);
                continue;
            }

            let tail = records.split_off(remaining);
            bytes_taken += records
                .iter()
                .map(|(key, value, _, _)| key.len() + value.len())
                .sum::<usize>();
            taken.extend(records);
            if let Some(tail_fragment) = PageFragment::from_page_records(tail) {
                entry.fragments.push_front(tail_fragment);
            }
            remaining = 0;
        }

        if fragment_changed {
            entry.note_bulk_change();
        }
        entry.buffered_bytes = entry.buffered_bytes.saturating_sub(bytes_taken);
        let became_empty = entry.is_empty();

        self.total_bytes.fetch_sub(bytes_taken, Ordering::Relaxed);

        drop(entry);
        if became_empty {
            self.pages.remove(&page_offset);
        } else {
            self.enqueue_flush_candidate(page_offset);
        }

        if taken.is_empty() {
            None
        } else {
            Some(taken)
        }
    }

    /// Atomically take a page's records from the store.
    #[allow(dead_code)]
    pub(crate) fn take_page(&self, page_offset: usize) -> Option<PageRecords> {
        if let Some(mut entry) = self.pages.get_mut(&page_offset) {
            self.compact_entry(&mut entry);
        }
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
                .map(|(k, (v, op, wal_pos))| (k, v, op, wal_pos))
                .collect();
            Some(records)
        } else {
            None
        }
    }

    pub(crate) fn take_page_replay(&self, page_offset: usize) -> Option<ActivePageReplay> {
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            self.total_bytes
                .fetch_sub(page.buffered_bytes, Ordering::Relaxed);
            Some(ActivePageReplay::from_mem_page(page))
        } else {
            None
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

const DEFAULT_MAX_SEALED_GENERATIONS: usize = 4;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemPageGenerationStats {
    pub active_bytes: usize,
    pub active_pages: usize,
    pub sealed_bytes: usize,
    pub sealed_pages: usize,
    pub sealed_generations: usize,
}

impl MemPageGenerationStats {
    pub fn total_bytes(self) -> usize {
        self.active_bytes.saturating_add(self.sealed_bytes)
    }

    pub fn total_pages(self) -> usize {
        self.active_pages.saturating_add(self.sealed_pages)
    }
}

enum FlushCandidateGeneration {
    Active(Arc<MemPageGeneration>),
    Sealed(Arc<PackedSealedGeneration>),
}

enum FlushCandidateReservation {
    ActiveInflight(Arc<AtomicUsize>),
    SealedPage {
        generation: Arc<PackedSealedGeneration>,
        page_offset: usize,
    },
}

pub(crate) struct MemPageFlushCandidate {
    pub(crate) generation_id: u64,
    generation: FlushCandidateGeneration,
    pub(crate) page_offset: usize,
    pub(crate) pid_id: u64,
    pub(crate) min_wal_pos: Option<u64>,
    reservation: Option<FlushCandidateReservation>,
}

impl Drop for MemPageFlushCandidate {
    fn drop(&mut self) {
        match self.reservation.take() {
            Some(FlushCandidateReservation::ActiveInflight(counter)) => {
                counter.fetch_sub(1, Ordering::AcqRel);
            }
            Some(FlushCandidateReservation::SealedPage {
                generation,
                page_offset,
            }) => {
                generation.release_selected_page(page_offset);
            }
            None => {}
        }
    }
}

/// In-memory page store with a mutable active generation and a small queue of
/// sealed generations waiting for background materialization.
///
/// New evictions land in the active generation. When the active generation hits
/// pressure limits, the tree can cheaply seal it and switch writers to a fresh
/// empty generation instead of forcing a foreground pressure flush.
pub struct MemPageStore {
    generation_gate: RwLock<()>,
    generations: FxDashMap<u64, Arc<MemPageGeneration>>,
    packed_generations: FxDashMap<u64, Arc<PackedSealedGeneration>>,
    sealed_generations: Mutex<VecDeque<u64>>,
    active_flush_counters: FxDashMap<u64, Arc<AtomicUsize>>,
    seal_requested: AtomicBool,
    active_generation: AtomicU64,
    next_generation: AtomicU64,
    max_sealed_generations: usize,
}

impl MemPageStore {
    const FOREGROUND_SEAL_WAIT_LOOPS: usize = 20;
    const BACKGROUND_SEAL_WAIT_LOOPS: usize = 500;
    const SEAL_INFLIGHT_WAIT_US: u64 = 100;
    const SEALED_COLLAPSE_MAX_BYTES: usize = 128 * 1024 * 1024;
    const SEALED_COLLAPSE_MAX_PAGES: usize = 128 * 1024;

    pub fn new() -> Self {
        let generations = fx_dash_map();
        generations.insert(0, Arc::new(MemPageGeneration::new()));
        let active_flush_counters = fx_dash_map();
        active_flush_counters.insert(0, Arc::new(AtomicUsize::new(0)));
        Self {
            generation_gate: RwLock::new(()),
            generations,
            packed_generations: fx_dash_map(),
            sealed_generations: Mutex::new(VecDeque::new()),
            active_flush_counters,
            seal_requested: AtomicBool::new(false),
            active_generation: AtomicU64::new(0),
            next_generation: AtomicU64::new(1),
            max_sealed_generations: DEFAULT_MAX_SEALED_GENERATIONS,
        }
    }

    fn seal_requested(&self) -> bool {
        self.seal_requested.load(Ordering::Acquire)
    }

    fn active_generation_store_locked(&self) -> Arc<MemPageGeneration> {
        let active_id = self.active_generation.load(Ordering::Acquire);
        self.generations
            .get(&active_id)
            .expect("active mem_pages generation should exist")
            .value()
            .clone()
    }

    fn active_flush_counter_locked(&self, generation_id: u64) -> Arc<AtomicUsize> {
        self.active_flush_counters
            .get(&generation_id)
            .expect("active mem_pages flush counter should exist")
            .value()
            .clone()
    }

    fn sealed_generation_ids_locked(&self) -> Vec<u64> {
        self.sealed_generations
            .lock()
            .unwrap()
            .iter()
            .copied()
            .collect()
    }

    fn sealed_generations_oldest_to_newest_locked(
        &self,
    ) -> Vec<(u64, Arc<PackedSealedGeneration>)> {
        self.sealed_generation_ids_locked()
            .into_iter()
            .filter_map(|generation_id| {
                self.packed_generations
                    .get(&generation_id)
                    .map(|generation| (generation_id, generation.value().clone()))
            })
            .collect()
    }

    fn sealed_generations_newest_to_oldest_locked(
        &self,
    ) -> Vec<(u64, Arc<PackedSealedGeneration>)> {
        let mut sealed = self.sealed_generations_oldest_to_newest_locked();
        sealed.reverse();
        sealed
    }

    fn try_collapse_small_sealed_generations_locked(&self, sealed: &mut VecDeque<u64>) -> bool {
        if sealed.len() < 2 || sealed.len() < self.max_sealed_generations {
            return false;
        }

        let mut total_bytes = 0usize;
        let mut total_pages = 0usize;
        let mut sealed_entries = Vec::with_capacity(sealed.len());
        for generation_id in sealed.iter().copied() {
            let Some(generation) = self.packed_generations.get(&generation_id) else {
                continue;
            };
            if generation.value().has_selected_pages() {
                return false;
            }
            total_bytes = total_bytes.saturating_add(generation.value().total_bytes());
            total_pages = total_pages.saturating_add(generation.value().page_count());
            sealed_entries.push((generation_id, generation.value().clone()));
        }

        if sealed_entries.len() < 2 {
            return false;
        }
        if total_bytes > Self::SEALED_COLLAPSE_MAX_BYTES
            && total_pages > Self::SEALED_COLLAPSE_MAX_PAGES
        {
            return false;
        }

        let collapsed_generation_id = sealed_entries[0].0;
        let mut merged_pages =
            BTreeMap::<usize, (u64, BTreeMap<Vec<u8>, (StoredValue, OpType, u64)>)>::new();
        for (_, generation) in &sealed_entries {
            for page_offset in generation.live_page_offsets() {
                let Some(records) = generation.snapshot_page(page_offset) else {
                    continue;
                };
                let pid_id = generation.page_pid(page_offset).unwrap_or(0);
                let (_, merged_records) = merged_pages
                    .entry(page_offset)
                    .or_insert_with(|| (pid_id, BTreeMap::new()));
                Self::merge_page_records(merged_records, records);
                if let Some((entry_pid_id, _)) = merged_pages.get_mut(&page_offset) {
                    *entry_pid_id = pid_id;
                }
            }
        }

        let mut fragments = Vec::with_capacity(merged_pages.len());
        for (page_offset, (pid_id, records)) in merged_pages {
            let records: PageRecords = records
                .into_iter()
                .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
                .collect();
            let Some(fragment) = PageFragment::from_page_records(records) else {
                continue;
            };
            fragments.push((page_offset, pid_id, fragment));
        }

        for (generation_id, _) in sealed_entries.iter().skip(1) {
            self.packed_generations.remove(generation_id);
        }

        sealed.clear();
        if fragments.is_empty() {
            self.packed_generations.remove(&collapsed_generation_id);
            return true;
        }

        self.packed_generations.insert(
            collapsed_generation_id,
            Arc::new(PackedSealedGeneration::from_fragments(
                collapsed_generation_id,
                fragments,
            )),
        );
        sealed.push_back(collapsed_generation_id);
        true
    }

    fn current_flush_generation_locked(&self) -> Option<(u64, FlushCandidateGeneration)> {
        if let Some(oldest_sealed) = self.sealed_generations.lock().unwrap().front().copied() {
            if let Some(generation) = self.packed_generations.get(&oldest_sealed) {
                return Some((
                    oldest_sealed,
                    FlushCandidateGeneration::Sealed(generation.value().clone()),
                ));
            }
        }

        if self.seal_requested() {
            return None;
        }

        let active_id = self.active_generation.load(Ordering::Acquire);
        self.generations.get(&active_id).map(|generation| {
            (
                active_id,
                FlushCandidateGeneration::Active(generation.value().clone()),
            )
        })
    }

    fn seal_active_generation_locked(
        &self,
        generation_id: u64,
        generation: &MemPageGeneration,
    ) -> Arc<PackedSealedGeneration> {
        let mut fragments = Vec::with_capacity(generation.pages.len());
        for entry in generation.pages.iter() {
            let records: PageRecords = entry
                .latest_records_snapshot()
                .into_iter()
                .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
                .collect();
            let Some(fragment) = PageFragment::from_page_records(records) else {
                continue;
            };
            fragments.push((*entry.key(), entry.pid_id, fragment));
        }
        Arc::new(PackedSealedGeneration::from_fragments(
            generation_id,
            fragments,
        ))
    }

    fn cleanup_empty_sealed_generations(&self) {
        let _guard = self.generation_gate.read().unwrap();
        let mut sealed = self.sealed_generations.lock().unwrap();
        let retained: Vec<u64> = sealed
            .iter()
            .copied()
            .filter(|generation_id| {
                self.packed_generations
                    .get(generation_id)
                    .map(|gen| !gen.value().is_empty() || gen.value().has_selected_pages())
                    .unwrap_or(false)
            })
            .collect();
        if retained.len() == sealed.len() {
            return;
        }

        let retained_set: std::collections::BTreeSet<u64> = retained.iter().copied().collect();
        sealed.clear();
        sealed.extend(retained);

        let remove_ids: Vec<u64> = self
            .packed_generations
            .iter()
            .filter_map(|entry| {
                if retained_set.contains(entry.key()) {
                    None
                } else {
                    Some(*entry.key())
                }
            })
            .collect();
        for generation_id in remove_ids {
            self.packed_generations.remove(&generation_id);
        }
    }

    pub(crate) fn cleanup_empty_generations(&self) {
        self.cleanup_empty_sealed_generations();
    }

    pub fn active_total_bytes(&self) -> usize {
        self.active_generation_stats().0
    }

    pub fn active_page_count(&self) -> usize {
        self.active_generation_stats().1
    }

    pub fn active_generation_stats(&self) -> (usize, usize) {
        let _guard = self.generation_gate.read().unwrap();
        let active_generation = self.active_generation_store_locked();
        (
            active_generation.total_bytes(),
            active_generation.page_count(),
        )
    }

    pub fn generation_stats(&self) -> MemPageGenerationStats {
        let _guard = self.generation_gate.read().unwrap();
        let active_id = self.active_generation.load(Ordering::Acquire);
        let sealed_ids = self.sealed_generation_ids_locked();

        let mut stats = MemPageGenerationStats::default();

        if let Some(active_generation) = self.generations.get(&active_id) {
            stats.active_bytes = active_generation.value().total_bytes();
            stats.active_pages = active_generation.value().page_count();
        }

        stats.sealed_generations = sealed_ids.len();
        for generation_id in sealed_ids {
            if let Some(generation) = self.packed_generations.get(&generation_id) {
                stats.sealed_bytes = stats
                    .sealed_bytes
                    .saturating_add(generation.value().total_bytes());
                stats.sealed_pages = stats
                    .sealed_pages
                    .saturating_add(generation.value().page_count());
            }
        }

        stats
    }

    pub fn sealed_generation_count(&self) -> usize {
        self.generation_stats().sealed_generations
    }

    fn try_seal_active_generation_with_wait(&self, wait_loops: usize) -> bool {
        self.seal_requested.store(true, Ordering::Release);

        let attempts = wait_loops.max(1);
        for attempt in 0..attempts {
            {
                let _guard = self.generation_gate.read().unwrap();
                let active_id = self.active_generation.load(Ordering::Acquire);
                let Some(active_generation) = self.generations.get(&active_id) else {
                    self.seal_requested.store(false, Ordering::Release);
                    return false;
                };
                if active_generation.value().pages.is_empty() {
                    self.seal_requested.store(false, Ordering::Release);
                    return true;
                }

                let sealed_full =
                    self.sealed_generations.lock().unwrap().len() >= self.max_sealed_generations;
                if sealed_full {
                    drop(active_generation);
                    drop(_guard);

                    let _guard = self.generation_gate.write().unwrap();
                    let mut sealed = self.sealed_generations.lock().unwrap();
                    if self.try_collapse_small_sealed_generations_locked(&mut sealed) {
                        continue;
                    }
                    self.seal_requested.store(false, Ordering::Release);
                    return false;
                }

                let inflight = self.active_flush_counter_locked(active_id);
                if inflight.load(Ordering::Acquire) > 0 {
                    drop(active_generation);
                } else {
                    drop(active_generation);
                    drop(_guard);

                    let _guard = self.generation_gate.write().unwrap();
                    let active_id = self.active_generation.load(Ordering::Acquire);
                    let Some(active_generation) = self.generations.get(&active_id) else {
                        self.seal_requested.store(false, Ordering::Release);
                        return false;
                    };
                    if active_generation.value().pages.is_empty() {
                        self.seal_requested.store(false, Ordering::Release);
                        return true;
                    }

                    let mut sealed = self.sealed_generations.lock().unwrap();
                    if sealed.len() >= self.max_sealed_generations
                        && !self.try_collapse_small_sealed_generations_locked(&mut sealed)
                    {
                        self.seal_requested.store(false, Ordering::Release);
                        return false;
                    }

                    let inflight = self.active_flush_counter_locked(active_id);
                    if inflight.load(Ordering::Acquire) == 0 {
                        let packed = self
                            .seal_active_generation_locked(active_id, active_generation.value());
                        drop(active_generation);

                        let new_generation_id = self.next_generation.fetch_add(1, Ordering::AcqRel);
                        self.generations
                            .insert(new_generation_id, Arc::new(MemPageGeneration::new()));
                        self.active_flush_counters
                            .insert(new_generation_id, Arc::new(AtomicUsize::new(0)));
                        self.packed_generations.insert(active_id, packed);
                        self.active_generation
                            .store(new_generation_id, Ordering::Release);
                        self.generations.remove(&active_id);
                        self.active_flush_counters.remove(&active_id);
                        sealed.push_back(active_id);
                        self.seal_requested.store(false, Ordering::Release);
                        return true;
                    }
                }
            }

            if attempt + 1 < attempts {
                std::thread::sleep(std::time::Duration::from_micros(
                    Self::SEAL_INFLIGHT_WAIT_US,
                ));
            }
        }

        self.seal_requested.store(false, Ordering::Release);
        false
    }

    pub fn try_seal_active_generation(&self) -> bool {
        self.try_seal_active_generation_with_wait(Self::FOREGROUND_SEAL_WAIT_LOOPS)
    }

    pub(crate) fn try_seal_active_generation_immediate(&self) -> bool {
        self.try_seal_active_generation_with_wait(0)
    }

    pub(crate) fn try_seal_active_generation_background(&self) -> bool {
        self.try_seal_active_generation_with_wait(Self::BACKGROUND_SEAL_WAIT_LOOPS)
    }

    pub(crate) fn count_missing_active_pages<I>(&self, page_offsets: I) -> usize
    where
        I: IntoIterator<Item = usize>,
    {
        let _guard = self.generation_gate.read().unwrap();
        let active_generation = self.active_generation_store_locked();
        let mut missing = std::collections::BTreeSet::new();
        for page_offset in page_offsets {
            if !active_generation.contains_page(page_offset) {
                missing.insert(page_offset);
            }
        }
        missing.len()
    }

    pub(crate) fn select_oldest_candidates(&self, max_pages: usize) -> Vec<MemPageFlushCandidate> {
        let _guard = self.generation_gate.read().unwrap();
        if max_pages == 0 {
            return Vec::new();
        }

        let mut out = Vec::new();
        for (generation_id, generation) in self.sealed_generations_oldest_to_newest_locked() {
            let remaining = max_pages.saturating_sub(out.len());
            if remaining == 0 {
                break;
            }

            for (page_offset, pid_id, min_wal_pos) in generation.select_oldest_candidates(remaining)
            {
                out.push(MemPageFlushCandidate {
                    generation_id,
                    generation: FlushCandidateGeneration::Sealed(generation.clone()),
                    page_offset,
                    pid_id,
                    min_wal_pos: Some(min_wal_pos),
                    reservation: Some(FlushCandidateReservation::SealedPage {
                        generation: generation.clone(),
                        page_offset,
                    }),
                });
            }
        }

        let remaining = max_pages.saturating_sub(out.len());
        if remaining > 0 && !self.seal_requested() {
            let active_id = self.active_generation.load(Ordering::Acquire);
            if let Some(generation) = self.generations.get(&active_id) {
                let generation = generation.value().clone();
                let counter = self.active_flush_counter_locked(active_id);
                let selected = generation.select_oldest(remaining);
                counter.fetch_add(selected.len(), Ordering::AcqRel);
                for (page_offset, pid_id, min_wal_pos) in selected {
                    out.push(MemPageFlushCandidate {
                        generation_id: active_id,
                        generation: FlushCandidateGeneration::Active(generation.clone()),
                        page_offset,
                        pid_id,
                        min_wal_pos: Some(min_wal_pos),
                        reservation: Some(FlushCandidateReservation::ActiveInflight(
                            counter.clone(),
                        )),
                    });
                }
            }
        }

        out
    }

    pub(crate) fn select_largest_candidates(&self, max_pages: usize) -> Vec<MemPageFlushCandidate> {
        let _guard = self.generation_gate.read().unwrap();
        let Some((generation_id, generation)) = self.current_flush_generation_locked() else {
            return Vec::new();
        };
        match generation {
            FlushCandidateGeneration::Active(generation) => {
                let counter = self.active_flush_counter_locked(generation_id);
                let selected = generation.select_largest(max_pages);
                counter.fetch_add(selected.len(), Ordering::AcqRel);
                selected
                    .into_iter()
                    .map(|(page_offset, pid_id)| MemPageFlushCandidate {
                        generation_id,
                        generation: FlushCandidateGeneration::Active(generation.clone()),
                        page_offset,
                        pid_id,
                        min_wal_pos: None,
                        reservation: Some(FlushCandidateReservation::ActiveInflight(
                            counter.clone(),
                        )),
                    })
                    .collect()
            }
            FlushCandidateGeneration::Sealed(generation) => generation
                .select_largest_candidates(max_pages)
                .into_iter()
                .map(|(page_offset, pid_id)| MemPageFlushCandidate {
                    generation_id,
                    generation: FlushCandidateGeneration::Sealed(generation.clone()),
                    page_offset,
                    pid_id,
                    min_wal_pos: None,
                    reservation: Some(FlushCandidateReservation::SealedPage {
                        generation: generation.clone(),
                        page_offset,
                    }),
                })
                .collect(),
        }
    }

    pub(crate) fn select_active_largest_candidates(
        &self,
        max_pages: usize,
    ) -> Vec<MemPageFlushCandidate> {
        let _guard = self.generation_gate.read().unwrap();
        let active_id = self.active_generation.load(Ordering::Acquire);
        let Some(generation) = self.generations.get(&active_id) else {
            return Vec::new();
        };
        let generation = generation.value().clone();
        let counter = self.active_flush_counter_locked(active_id);
        let selected = generation.select_largest(max_pages);
        counter.fetch_add(selected.len(), Ordering::AcqRel);
        selected
            .into_iter()
            .map(|(page_offset, pid_id)| MemPageFlushCandidate {
                generation_id: active_id,
                generation: FlushCandidateGeneration::Active(generation.clone()),
                page_offset,
                pid_id,
                min_wal_pos: None,
                reservation: Some(FlushCandidateReservation::ActiveInflight(counter.clone())),
            })
            .collect()
    }

    pub(crate) fn select_smallest_candidates(
        &self,
        max_pages: usize,
    ) -> Vec<MemPageFlushCandidate> {
        let _guard = self.generation_gate.read().unwrap();
        let Some((generation_id, generation)) = self.current_flush_generation_locked() else {
            return Vec::new();
        };
        match generation {
            FlushCandidateGeneration::Active(generation) => {
                let counter = self.active_flush_counter_locked(generation_id);
                let selected = generation.select_smallest(max_pages);
                counter.fetch_add(selected.len(), Ordering::AcqRel);
                selected
                    .into_iter()
                    .map(|(page_offset, pid_id)| MemPageFlushCandidate {
                        generation_id,
                        generation: FlushCandidateGeneration::Active(generation.clone()),
                        page_offset,
                        pid_id,
                        min_wal_pos: None,
                        reservation: Some(FlushCandidateReservation::ActiveInflight(
                            counter.clone(),
                        )),
                    })
                    .collect()
            }
            FlushCandidateGeneration::Sealed(generation) => generation
                .select_smallest_candidates(max_pages)
                .into_iter()
                .map(|(page_offset, pid_id)| MemPageFlushCandidate {
                    generation_id,
                    generation: FlushCandidateGeneration::Sealed(generation.clone()),
                    page_offset,
                    pid_id,
                    min_wal_pos: None,
                    reservation: Some(FlushCandidateReservation::SealedPage {
                        generation: generation.clone(),
                        page_offset,
                    }),
                })
                .collect(),
        }
    }

    pub(crate) fn select_active_smallest_candidates(
        &self,
        max_pages: usize,
    ) -> Vec<MemPageFlushCandidate> {
        let _guard = self.generation_gate.read().unwrap();
        let active_id = self.active_generation.load(Ordering::Acquire);
        let Some(generation) = self.generations.get(&active_id) else {
            return Vec::new();
        };
        let generation = generation.value().clone();
        let counter = self.active_flush_counter_locked(active_id);
        let selected = generation.select_smallest(max_pages);
        counter.fetch_add(selected.len(), Ordering::AcqRel);
        selected
            .into_iter()
            .map(|(page_offset, pid_id)| MemPageFlushCandidate {
                generation_id: active_id,
                generation: FlushCandidateGeneration::Active(generation.clone()),
                page_offset,
                pid_id,
                min_wal_pos: None,
                reservation: Some(FlushCandidateReservation::ActiveInflight(counter.clone())),
            })
            .collect()
    }

    pub(crate) fn take_batch_candidate(
        &self,
        candidate: &MemPageFlushCandidate,
        max_records: usize,
    ) -> Option<PageRecords> {
        match &candidate.generation {
            FlushCandidateGeneration::Active(generation) => {
                generation.take_batch(candidate.page_offset, max_records)
            }
            FlushCandidateGeneration::Sealed(generation) => {
                let _ = max_records;
                generation.take_page_records(candidate.page_offset)
            }
        }
    }

    pub(crate) fn upsert_page_with_wal_records_into_generation(
        &self,
        candidate: &MemPageFlushCandidate,
        page_offset: usize,
        records: PageRecords,
        pid_id: u64,
    ) {
        if records.is_empty() {
            return;
        }

        let _guard = self.generation_gate.write().unwrap();
        match &candidate.generation {
            FlushCandidateGeneration::Active(generation) => {
                let active_id = self.active_generation.load(Ordering::Acquire);
                if candidate.generation_id == active_id
                    && self.generations.contains_key(&candidate.generation_id)
                {
                    generation.upsert_page_with_wal_records(page_offset, records, pid_id);
                } else {
                    self.active_generation_store_locked()
                        .upsert_page_with_wal_records(page_offset, records, pid_id);
                }
            }
            FlushCandidateGeneration::Sealed(generation) => {
                generation.replace_page_records(page_offset, records, pid_id);
            }
        }
    }

    fn merge_page_records(
        target: &mut BTreeMap<Vec<u8>, (StoredValue, OpType, u64)>,
        records: PageRecords,
    ) {
        for (key, value, op_type, wal_pos) in records {
            target.insert(key, (value, op_type, wal_pos));
        }
    }

    pub fn upsert(
        &self,
        page_offset: usize,
        key: &[u8],
        value: &[u8],
        op_type: OpType,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked().upsert(
            page_offset,
            key,
            value,
            op_type,
            wal_pos,
            pid_id,
        );
    }

    pub(crate) fn upsert_stored(
        &self,
        page_offset: usize,
        key: &[u8],
        value: StoredValue,
        op_type: OpType,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked().upsert_stored(
            page_offset,
            key,
            value,
            op_type,
            wal_pos,
            pid_id,
        );
    }

    pub fn upsert_page(
        &self,
        page_offset: usize,
        records: Vec<(Vec<u8>, Vec<u8>, OpType)>,
        wal_pos: u64,
        pid_id: u64,
    ) {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .upsert_page(page_offset, records, wal_pos, pid_id);
    }

    pub fn upsert_page_with_wal_records(
        &self,
        page_offset: usize,
        records: PageRecords,
        pid_id: u64,
    ) {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .upsert_page_with_wal_records(page_offset, records, pid_id);
    }

    pub(crate) fn upsert_packed_fragment(
        &self,
        page_offset: usize,
        fragment: PageFragment,
        pid_id: u64,
    ) {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .upsert_packed_fragment(page_offset, fragment, pid_id);
    }

    pub(crate) fn upsert_packed_fragments_batch(&self, fragments: Vec<(usize, u64, PageFragment)>) {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .upsert_packed_fragments_batch(fragments);
    }

    pub fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_newest_to_oldest_locked()
        };

        {
            let _guard = self.generation_gate.read().unwrap();
            if let Some(result) = self.active_generation_store_locked().get(page_offset, key) {
                return Some(result);
            }
        }

        for (_, generation) in sealed_generations {
            if let Some(result) = generation.get(page_offset, key) {
                return Some(result);
            }
        }
        None
    }

    pub fn total_bytes(&self) -> usize {
        let _guard = self.generation_gate.read().unwrap();
        let active = self.active_generation_store_locked().total_bytes();
        let sealed = self
            .sealed_generations_oldest_to_newest_locked()
            .into_iter()
            .map(|(_, generation)| generation.total_bytes())
            .sum::<usize>();
        active.saturating_add(sealed)
    }

    pub fn page_count(&self) -> usize {
        let _guard = self.generation_gate.read().unwrap();
        let active = self.active_generation_store_locked().page_count();
        let sealed = self
            .sealed_generations_oldest_to_newest_locked()
            .into_iter()
            .map(|(_, generation)| generation.page_count())
            .sum::<usize>();
        active.saturating_add(sealed)
    }

    pub fn contains_page(&self, page_offset: usize) -> bool {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_oldest_to_newest_locked()
        };

        {
            let _guard = self.generation_gate.read().unwrap();
            if self
                .active_generation_store_locked()
                .contains_page(page_offset)
            {
                return true;
            }
        }

        sealed_generations
            .into_iter()
            .any(|(_, generation)| generation.contains_page(page_offset))
    }

    pub(crate) fn contains_active_page(&self, page_offset: usize) -> bool {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .contains_page(page_offset)
    }

    pub(crate) fn snapshot_page(&self, page_offset: usize) -> Option<PageRecords> {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_oldest_to_newest_locked()
        };

        let mut merged = BTreeMap::<Vec<u8>, (StoredValue, OpType, u64)>::new();
        let mut found = false;
        for (_, generation) in sealed_generations {
            if let Some(records) = generation.snapshot_page(page_offset) {
                found = true;
                Self::merge_page_records(&mut merged, records);
            }
        }

        {
            let _guard = self.generation_gate.read().unwrap();
            if let Some(records) = self
                .active_generation_store_locked()
                .snapshot_page(page_offset)
            {
                found = true;
                Self::merge_page_records(&mut merged, records);
            }
        }

        if !found {
            return None;
        }

        Some(
            merged
                .into_iter()
                .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
                .collect(),
        )
    }

    #[allow(dead_code)]
    pub(crate) fn drain_all(&self) -> Vec<(usize, PageRecords)> {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_oldest_to_newest_locked()
        };

        let mut merged = BTreeMap::<usize, BTreeMap<Vec<u8>, (StoredValue, OpType, u64)>>::new();
        for (_, generation) in sealed_generations {
            for page_offset in generation.live_page_offsets() {
                let Some(records) = generation.take_page_records(page_offset) else {
                    continue;
                };
                let page = merged.entry(page_offset).or_default();
                Self::merge_page_records(page, records);
            }
        }

        {
            let _guard = self.generation_gate.read().unwrap();
            for (page_offset, records) in self.active_generation_store_locked().drain_all() {
                let page = merged.entry(page_offset).or_default();
                Self::merge_page_records(page, records);
            }
        }
        self.cleanup_empty_sealed_generations();

        merged
            .into_iter()
            .map(|(page_offset, records)| {
                (
                    page_offset,
                    records
                        .into_iter()
                        .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
                        .collect(),
                )
            })
            .collect()
    }

    pub(crate) fn redistribute(
        &self,
        old_page_offset: usize,
        new_page_offset: usize,
        new_pid_id: u64,
        split_key: &[u8],
    ) {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_oldest_to_newest_locked()
        };

        for (_, generation) in sealed_generations {
            generation.redistribute(old_page_offset, new_page_offset, new_pid_id, split_key);
        }

        {
            let _guard = self.generation_gate.read().unwrap();
            self.active_generation_store_locked().redistribute(
                old_page_offset,
                new_page_offset,
                new_pid_id,
                split_key,
            );
        }
    }

    #[allow(dead_code)]
    pub(crate) fn remove_page(&self, page_offset: usize) {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_oldest_to_newest_locked()
        };

        for (_, generation) in sealed_generations {
            generation.replace_page_records(page_offset, Vec::new(), 0);
        }
        {
            let _guard = self.generation_gate.read().unwrap();
            self.active_generation_store_locked()
                .remove_page(page_offset);
        }
        self.cleanup_empty_sealed_generations();
    }

    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_newest_to_oldest_locked()
        };

        let mut removed = false;
        {
            let _guard = self.generation_gate.read().unwrap();
            removed |= self
                .active_generation_store_locked()
                .remove_key(page_offset, key);
        }
        for (_, generation) in sealed_generations {
            removed |= generation.remove_key(page_offset, key);
        }
        if removed {
            self.cleanup_empty_sealed_generations();
        }
        removed
    }

    #[allow(dead_code)]
    pub fn select_oldest(&self, max_pages: usize) -> Vec<(usize, u64, u64)> {
        self.select_oldest_candidates(max_pages)
            .into_iter()
            .filter_map(|candidate| {
                candidate
                    .min_wal_pos
                    .map(|min_wal_pos| (candidate.page_offset, candidate.pid_id, min_wal_pos))
            })
            .collect()
    }

    pub fn select_largest(&self, max_pages: usize) -> Vec<(usize, u64)> {
        self.select_largest_candidates(max_pages)
            .into_iter()
            .map(|candidate| (candidate.page_offset, candidate.pid_id))
            .collect()
    }

    pub fn select_smallest(&self, max_pages: usize) -> Vec<(usize, u64)> {
        self.select_smallest_candidates(max_pages)
            .into_iter()
            .map(|candidate| (candidate.page_offset, candidate.pid_id))
            .collect()
    }

    pub(crate) fn take_batch(&self, page_offset: usize, max_records: usize) -> Option<PageRecords> {
        let candidate = {
            let _guard = self.generation_gate.read().unwrap();
            let sealed_generations = self.sealed_generations_oldest_to_newest_locked();
            if let Some((generation_id, generation)) = sealed_generations
                .into_iter()
                .find(|(_, generation)| generation.contains_page(page_offset))
            {
                if !generation.reserve_page(page_offset) {
                    return None;
                }
                Some(MemPageFlushCandidate {
                    generation_id,
                    generation: FlushCandidateGeneration::Sealed(generation.clone()),
                    page_offset,
                    pid_id: generation.page_pid(page_offset).unwrap_or(0),
                    min_wal_pos: generation.min_oldest_lsn(),
                    reservation: Some(FlushCandidateReservation::SealedPage {
                        generation,
                        page_offset,
                    }),
                })
            } else {
                let active_id = self.active_generation.load(Ordering::Acquire);
                let active = self.generations.get(&active_id)?;
                if !active.value().contains_page(page_offset) {
                    return None;
                }
                let counter = self.active_flush_counter_locked(active_id);
                counter.fetch_add(1, Ordering::AcqRel);
                Some(MemPageFlushCandidate {
                    generation_id: active_id,
                    generation: FlushCandidateGeneration::Active(active.value().clone()),
                    page_offset,
                    pid_id: 0,
                    min_wal_pos: None,
                    reservation: Some(FlushCandidateReservation::ActiveInflight(counter)),
                })
            }?
        };
        let records = self.take_batch_candidate(&candidate, max_records);
        drop(candidate);
        self.cleanup_empty_sealed_generations();
        records
    }

    #[allow(dead_code)]
    pub(crate) fn take_page(&self, page_offset: usize) -> Option<PageRecords> {
        let sealed_generations = {
            let _guard = self.generation_gate.read().unwrap();
            self.sealed_generations_oldest_to_newest_locked()
        };

        let mut merged = BTreeMap::<Vec<u8>, (StoredValue, OpType, u64)>::new();
        let mut found = false;
        for (_, generation) in sealed_generations {
            if let Some(records) = generation.take_page_records(page_offset) {
                found = true;
                Self::merge_page_records(&mut merged, records);
            }
        }
        {
            let _guard = self.generation_gate.read().unwrap();
            if let Some(records) = self.active_generation_store_locked().take_page(page_offset) {
                found = true;
                Self::merge_page_records(&mut merged, records);
            }
        }
        if found {
            self.cleanup_empty_sealed_generations();
        }

        if !found {
            return None;
        }

        Some(
            merged
                .into_iter()
                .map(|(key, (value, op_type, wal_pos))| (key, value, op_type, wal_pos))
                .collect(),
        )
    }

    pub(crate) fn take_active_page(&self, page_offset: usize) -> Option<ActivePageReplay> {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .take_page_replay(page_offset)
    }

    pub(crate) fn take_active_batch(
        &self,
        page_offset: usize,
        max_records: usize,
    ) -> Option<PageRecords> {
        let _guard = self.generation_gate.read().unwrap();
        self.active_generation_store_locked()
            .take_batch(page_offset, max_records)
    }

    #[allow(dead_code)]
    pub fn min_oldest_lsn(&self) -> Option<u64> {
        let _guard = self.generation_gate.read().unwrap();
        let active = self.active_generation_store_locked().min_oldest_lsn();
        self.sealed_generations_oldest_to_newest_locked()
            .into_iter()
            .filter_map(|(_, generation)| generation.min_oldest_lsn())
            .chain(active)
            .min()
    }
}

/// Result of a lookup in MemPageStore.
pub enum MemPageResult {
    Found(Vec<u8>),
    DurableValueRef(DurableValueRef),
    WalRef {
        wal_pos: u64,
        value_offset: usize,
        value_len: usize,
        external_value_ref: bool,
    },
    ValueLogRef {
        blob_pos: u64,
        value_offset: usize,
        value_len: usize,
        external_value_ref: bool,
    },
    Deleted,
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::nodes::leaf_node::OpType;

    fn inline(value: impl Into<Vec<u8>>) -> StoredValue {
        StoredValue::inline(value)
    }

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
            MemPageResult::DurableValueRef(_) => panic!("Expected inline result"),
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
            MemPageResult::DurableValueRef(_) => panic!("Expected inline result"),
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
        // Should return the 2 pages with lowest WAL positions (10, 30), oldest first.
        let wal_positions: Vec<u64> = oldest.iter().map(|x| x.2).collect();
        assert_eq!(wal_positions, vec![10, 30]);
    }

    #[test]
    fn test_mem_page_store_select_largest_prefers_pages_with_more_buffered_bytes() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"tiny", OpType::Insert, 10, 100);
        store.upsert(1, b"k1", b"this_page_is_bigger", OpType::Insert, 20, 101);
        store.upsert(2, b"k2", b"medium", OpType::Insert, 30, 102);

        let largest = store.select_largest(2);
        assert_eq!(largest.len(), 2);
        let page_offsets: Vec<usize> = largest.iter().map(|x| x.0).collect();
        assert_eq!(page_offsets, vec![1, 2]);
    }

    #[test]
    fn test_mem_page_store_select_smallest_prefers_pages_with_less_buffered_bytes() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"tiny", OpType::Insert, 10, 100);
        store.upsert(1, b"k1", b"this_page_is_bigger", OpType::Insert, 20, 101);
        store.upsert(2, b"k2", b"medium", OpType::Insert, 30, 102);

        let smallest = store.select_smallest(2);
        assert_eq!(smallest.len(), 2);
        let page_offsets: Vec<usize> = smallest.iter().map(|x| x.0).collect();
        assert_eq!(page_offsets, vec![0, 2]);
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
        assert_eq!(records[0].1, StoredValue::inline(value.to_vec()));
        assert_eq!(records[0].2, OpType::Insert);
        assert_eq!(records[0].3, 1);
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
        assert_eq!(taken[0].3, 100);

        // Now min should advance to 200
        assert_eq!(store.min_oldest_lsn(), Some(200));
    }

    #[test]
    fn test_mem_page_store_take_batch_prefers_oldest_wal_pos_over_key_order() {
        let store = MemPageStore::new();

        // Lexically smaller key has newer WAL pos.
        store.upsert(0, b"a_newer", b"v0", OpType::Insert, 200, 100);
        store.upsert(0, b"z_older", b"v1", OpType::Insert, 100, 100);

        let taken = store.take_batch(0, 1).unwrap();
        assert_eq!(taken.len(), 1);
        assert_eq!(&taken[0].0, b"z_older");
        assert_eq!(taken[0].3, 100);
        assert_eq!(store.min_oldest_lsn(), Some(200));
    }

    #[test]
    fn test_mem_page_store_take_batch_removes_empty_page_entry() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);

        let taken = store.take_batch(0, 8).unwrap();
        assert_eq!(taken.len(), 1);
        assert_eq!(store.page_count(), 0);
        assert!(!store.contains_page(0));
        assert!(store.select_oldest(4).is_empty());
        assert!(store.select_largest(4).is_empty());
        assert!(store.select_smallest(4).is_empty());
    }

    #[test]
    fn test_mem_page_store_roundtrip_preserves_wal_pos() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 123, 100);

        let taken = store.take_page(0).unwrap();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].3, 123);

        let (key, value, op, wal_pos) = &taken[0];
        store.upsert_stored(0, key, value.clone(), *op, *wal_pos, 100);

        assert_eq!(store.min_oldest_lsn(), Some(123));
    }

    #[test]
    fn test_mem_page_store_min_oldest_lsn_updates_when_oldest_key_is_replaced() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);
        store.upsert(0, b"k1", b"v1", OpType::Insert, 200, 100);
        assert_eq!(store.min_oldest_lsn(), Some(100));

        // Replacing the oldest entry with a newer WAL position should advance the cached minimum.
        store.upsert(0, b"k0", b"v0_new", OpType::Insert, 300, 100);
        assert_eq!(store.min_oldest_lsn(), Some(200));
    }

    #[test]
    fn test_mem_page_store_fragments_shadow_older_records_until_compaction() {
        let store = MemPageStore::new();

        store.upsert_page_with_wal_records(
            0,
            vec![(
                b"k0".to_vec(),
                StoredValue::inline(b"old".to_vec()),
                OpType::Insert,
                100,
            )],
            100,
        );
        store.upsert_page_with_wal_records(
            0,
            vec![(
                b"k0".to_vec(),
                StoredValue::inline(b"new".to_vec()),
                OpType::Insert,
                200,
            )],
            100,
        );

        match store.get(0, b"k0").expect("key should exist") {
            MemPageResult::Found(value) => assert_eq!(value, b"new"),
            MemPageResult::DurableValueRef(_) => panic!("expected inline value"),
            MemPageResult::WalRef { .. } => panic!("expected inline value"),
            MemPageResult::ValueLogRef { .. } => panic!("expected inline value"),
            MemPageResult::Deleted => panic!("expected found value"),
        }

        let taken = store.take_page(0).expect("page should exist");
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].0, b"k0");
        assert_eq!(taken[0].1, StoredValue::inline(b"new".to_vec()));
        assert_eq!(taken[0].3, 200);
    }

    #[test]
    fn test_take_active_page_replay_prefers_newest_fragment_records_without_compaction() {
        let store = MemPageStore::new();

        store.upsert_page_with_wal_records(
            0,
            vec![
                (
                    b"k0".to_vec(),
                    StoredValue::inline(b"old".to_vec()),
                    OpType::Insert,
                    100,
                ),
                (
                    b"k1".to_vec(),
                    StoredValue::inline(b"v1".to_vec()),
                    OpType::Insert,
                    110,
                ),
            ],
            100,
        );
        store.upsert_page_with_wal_records(
            0,
            vec![
                (
                    b"k0".to_vec(),
                    StoredValue::inline(b"new".to_vec()),
                    OpType::Insert,
                    200,
                ),
                (
                    b"k2".to_vec(),
                    StoredValue::inline(b"v2".to_vec()),
                    OpType::Insert,
                    210,
                ),
            ],
            100,
        );

        let replay = store.take_active_page(0).expect("active page should exist");
        let replayed = replay.unique_records_newest_first(b"");

        assert_eq!(store.generation_stats().active_pages, 0);
        assert_eq!(replayed.len(), 3);
        assert!(replayed.contains(&(
            b"k0".to_vec(),
            StoredValue::inline(b"new".to_vec()),
            OpType::Insert,
            200
        )));
        assert!(replayed.contains(&(
            b"k1".to_vec(),
            StoredValue::inline(b"v1".to_vec()),
            OpType::Insert,
            110
        )));
        assert!(replayed.contains(&(
            b"k2".to_vec(),
            StoredValue::inline(b"v2".to_vec()),
            OpType::Insert,
            210
        )));
        assert!(!replayed.contains(&(
            b"k0".to_vec(),
            StoredValue::inline(b"old".to_vec()),
            OpType::Insert,
            100
        )));
    }

    #[test]
    fn test_mem_page_store_generation_stats_track_active_and_sealed() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 10, 100);
        assert!(store.try_seal_active_generation());
        store.upsert(1, b"k1", b"v1", OpType::Insert, 20, 101);

        let stats = store.generation_stats();
        assert_eq!(stats.active_pages, 1);
        assert_eq!(stats.sealed_pages, 1);
        assert_eq!(stats.sealed_generations, 1);
        assert_eq!(stats.total_pages(), 2);
        assert!(stats.active_bytes > 0);
        assert!(stats.sealed_bytes > 0);
    }

    #[test]
    fn test_mem_page_store_flush_prefers_oldest_sealed_generation() {
        let store = MemPageStore::new();

        store.upsert(0, b"sealed", b"v0", OpType::Insert, 100, 100);
        assert!(store.try_seal_active_generation());
        store.upsert(1, b"active", b"v1", OpType::Insert, 50, 101);

        let oldest = store.select_oldest(1);
        assert_eq!(oldest, vec![(0, 100, 100)]);

        let taken = store
            .take_batch(0, 8)
            .expect("sealed page should flush first");
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].0, b"sealed");

        let stats = store.generation_stats();
        assert_eq!(stats.sealed_generations, 0);
        assert_eq!(stats.active_pages, 1);
        assert_eq!(stats.sealed_pages, 0);
    }

    #[test]
    fn test_mem_page_store_partial_sealed_flush_requeues_into_same_generation() {
        let store = MemPageStore::new();

        store.upsert_page_with_wal_records(
            0,
            vec![
                (
                    b"k0".to_vec(),
                    StoredValue::inline(b"v0".to_vec()),
                    OpType::Insert,
                    100,
                ),
                (
                    b"k1".to_vec(),
                    StoredValue::inline(b"v1".to_vec()),
                    OpType::Insert,
                    200,
                ),
                (
                    b"k2".to_vec(),
                    StoredValue::inline(b"v2".to_vec()),
                    OpType::Insert,
                    300,
                ),
            ],
            100,
        );
        assert!(store.try_seal_active_generation());
        let stats_before = store.generation_stats();
        assert_eq!(stats_before.active_pages, 0);
        assert_eq!(stats_before.sealed_generations, 1);
        assert_eq!(stats_before.sealed_pages, 1);

        let candidate = store
            .select_oldest_candidates(1)
            .into_iter()
            .next()
            .expect("sealed candidate");
        let full_page = store
            .take_batch_candidate(&candidate, 1)
            .expect("sealed page batch");
        assert_eq!(full_page.len(), 3);

        store.upsert_page_with_wal_records_into_generation(
            &candidate,
            0,
            full_page[1..].to_vec(),
            100,
        );
        drop(candidate);

        let stats_after = store.generation_stats();
        assert_eq!(stats_after.active_pages, 0);
        assert_eq!(stats_after.sealed_generations, 1);
        assert_eq!(stats_after.sealed_pages, 1);

        match store.get(0, b"k1").expect("k1 should remain sealed") {
            MemPageResult::Found(value) => assert_eq!(value, b"v1"),
            MemPageResult::DurableValueRef(_) => panic!("expected inline value"),
            MemPageResult::WalRef { .. } => panic!("expected inline value"),
            MemPageResult::ValueLogRef { .. } => panic!("expected inline value"),
            MemPageResult::Deleted => panic!("expected k1 value"),
        }
        match store.get(0, b"k2").expect("k2 should remain sealed") {
            MemPageResult::Found(value) => assert_eq!(value, b"v2"),
            MemPageResult::DurableValueRef(_) => panic!("expected inline value"),
            MemPageResult::WalRef { .. } => panic!("expected inline value"),
            MemPageResult::ValueLogRef { .. } => panic!("expected inline value"),
            MemPageResult::Deleted => panic!("expected k2 value"),
        }
        assert!(store.get(0, b"k0").is_none(), "flushed key should be gone");
    }

    #[test]
    fn test_mem_page_store_drained_packed_generation_is_removed_immediately() {
        let store = MemPageStore::new();

        store.upsert(0, b"k0", b"v0", OpType::Insert, 100, 100);
        assert!(store.try_seal_active_generation());
        let candidate = store
            .select_oldest_candidates(1)
            .into_iter()
            .next()
            .expect("sealed candidate");
        let drained = store
            .take_batch_candidate(&candidate, 64)
            .expect("sealed page");
        assert_eq!(drained.len(), 1);
        drop(candidate);
        store.cleanup_empty_generations();

        let stats = store.generation_stats();
        assert_eq!(stats.sealed_generations, 0);
        assert_eq!(stats.sealed_pages, 0);
        assert_eq!(stats.active_pages, 0);
        assert!(store.get(0, b"k0").is_none());
    }

    #[test]
    fn test_mem_page_store_select_oldest_spans_sealed_generations_before_active() {
        let store = MemPageStore::new();

        store.upsert(0, b"sealed0", b"v0", OpType::Insert, 100, 100);
        assert!(store.try_seal_active_generation());

        store.upsert(1, b"sealed1", b"v1", OpType::Insert, 200, 101);
        assert!(store.try_seal_active_generation());

        store.upsert(2, b"active", b"v2", OpType::Insert, 50, 102);

        let oldest = store.select_oldest(3);
        assert_eq!(oldest, vec![(0, 100, 100), (1, 101, 200), (2, 102, 50)]);
    }

    #[test]
    fn test_mem_page_store_collapses_tiny_sealed_tails_to_free_a_slot() {
        let store = MemPageStore::new();

        for i in 0..DEFAULT_MAX_SEALED_GENERATIONS {
            let page_offset = i;
            let key = format!("sealed{i}");
            let value = format!("value{i}");
            store.upsert(
                page_offset,
                key.as_bytes(),
                value.as_bytes(),
                OpType::Insert,
                (i + 1) as u64,
                100 + i as u64,
            );
            assert!(store.try_seal_active_generation());
        }

        let before = store.generation_stats();
        assert_eq!(before.sealed_generations, DEFAULT_MAX_SEALED_GENERATIONS);
        assert_eq!(before.active_pages, 0);

        store.upsert(99, b"active", b"live", OpType::Insert, 10_000, 199);
        assert!(
            store.try_seal_active_generation(),
            "full queue of tiny sealed generations should collapse and free a slot",
        );

        let after = store.generation_stats();
        assert_eq!(after.active_pages, 0);
        assert!(
            after.sealed_generations <= 2,
            "collapse should leave room for the new sealed active generation"
        );

        for i in 0..DEFAULT_MAX_SEALED_GENERATIONS {
            let key = format!("sealed{i}");
            let value = format!("value{i}");
            match store
                .get(i, key.as_bytes())
                .expect("sealed key should remain readable")
            {
                MemPageResult::Found(found) => assert_eq!(found, value.as_bytes()),
                MemPageResult::DurableValueRef(_) => panic!("expected inline sealed value"),
                MemPageResult::WalRef { .. } => panic!("expected inline sealed value"),
                MemPageResult::ValueLogRef { .. } => panic!("expected inline sealed value"),
                MemPageResult::Deleted => panic!("expected live sealed value"),
            }
        }

        match store
            .get(99, b"active")
            .expect("newly sealed active page should be readable")
        {
            MemPageResult::Found(found) => assert_eq!(found, b"live"),
            MemPageResult::DurableValueRef(_) => panic!("expected inline active value"),
            MemPageResult::WalRef { .. } => panic!("expected inline active value"),
            MemPageResult::ValueLogRef { .. } => panic!("expected inline active value"),
            MemPageResult::Deleted => panic!("expected live active value"),
        }
    }

    #[test]
    fn test_mem_page_store_active_size_selection_ignores_sealed_generations() {
        let store = MemPageStore::new();

        store.upsert_page_with_wal_records(
            1,
            vec![(
                b"sealed".to_vec(),
                inline(vec![b's'; 256]),
                OpType::Insert,
                100,
            )],
            100,
        );
        assert!(store.try_seal_active_generation());

        store.upsert_page_with_wal_records(
            2,
            vec![(
                b"active-small".to_vec(),
                inline(vec![b'a'; 32]),
                OpType::Insert,
                200,
            )],
            200,
        );
        store.upsert_page_with_wal_records(
            3,
            vec![(
                b"active-large".to_vec(),
                inline(vec![b'b'; 512]),
                OpType::Insert,
                300,
            )],
            300,
        );

        let largest = store.select_active_largest_candidates(1);
        assert_eq!(largest.len(), 1);
        assert_eq!(largest[0].page_offset, 3);
        drop(largest);

        let smallest = store.select_active_smallest_candidates(1);
        assert_eq!(smallest.len(), 1);
        assert_eq!(smallest[0].page_offset, 2);
        drop(smallest);

        let oldest = store.select_oldest_candidates(1);
        assert_eq!(oldest.len(), 1);
        assert_eq!(oldest[0].page_offset, 1);
    }

    #[test]
    fn test_mem_page_store_count_missing_active_pages_deduplicates_batch_offsets() {
        let store = MemPageStore::new();

        store.upsert_page_with_wal_records(
            10,
            vec![(
                b"active".to_vec(),
                inline(b"v".to_vec()),
                OpType::Insert,
                10,
            )],
            10,
        );

        let missing = store.count_missing_active_pages([10, 11, 11, 12, 12, 12]);
        assert_eq!(missing, 2);
    }

    #[test]
    fn test_mem_page_store_try_seal_active_generation_immediate_does_not_wait_for_inflight() {
        let store = MemPageStore::new();

        store.upsert_page_with_wal_records(
            10,
            vec![(
                b"active".to_vec(),
                inline(b"v".to_vec()),
                OpType::Insert,
                10,
            )],
            10,
        );

        let inflight = store.select_active_largest_candidates(1);
        assert_eq!(inflight.len(), 1);
        assert!(
            !store.try_seal_active_generation_immediate(),
            "foreground immediate sealing should fail fast while active flush reservations exist"
        );
        drop(inflight);

        assert!(
            store.try_seal_active_generation_immediate(),
            "immediate sealing should succeed once reservations clear"
        );
    }

    #[test]
    fn test_page_fragment_prune_shadowed_rebuilds_to_survivor_size() {
        let mut fragment = PageFragment::from_page_records(vec![
            (b"a".to_vec(), inline(vec![1; 4096]), OpType::Insert, 10),
            (b"b".to_vec(), inline(b"keep".to_vec()), OpType::Insert, 11),
        ])
        .expect("fragment should exist");

        let before_data_capacity = fragment.data.capacity();

        let shadowed = rapid_hash_set_with_capacity(1);
        let mut shadowed = shadowed;
        shadowed.insert(b"a".to_vec());
        let pruned = fragment.prune_shadowed(&shadowed);

        assert_eq!(pruned.removed_records, 1);
        assert_eq!(fragment.records.len(), 1);
        assert_eq!(fragment.prefix(), b"");
        assert_eq!(
            fragment.materialize_key(&fragment.records[0]),
            b"b".to_vec()
        );
        assert_eq!(
            fragment.records[0].value(&fragment.data, fragment.value_data_offset as usize),
            b"keep"
        );
        assert_eq!(fragment.data.capacity(), fragment.data.len());
        assert!(fragment.data.capacity() < before_data_capacity);
        assert_eq!(fragment.buffered_bytes, b"b".len() + b"keep".len());
    }
}
