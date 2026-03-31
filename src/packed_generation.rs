use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{
    mem_page_store::{MemPageResult, PageFragment, PageRecords},
    nodes::leaf_node::OpType,
    utils::hash::{
        fx_dash_map, fx_dash_set, fx_hash_map_with_capacity, FxDashMap, FxDashSet, FxHashMap,
    },
    value_log::{DurableValueRef, StoredValue},
};

const PACKED_PAGE_HEADER_BYTES: usize = 12;
const PACKED_PAGE_META_BYTES: usize = 32;

#[derive(Clone, Debug)]
pub(crate) struct PackedPageEntry {
    pub(crate) page_offset: usize,
    pub(crate) pid_id: u64,
    pub(crate) min_wal_pos: u64,
    pub(crate) data_offset: usize,
    pub(crate) data_len: usize,
    pub(crate) buffered_bytes: usize,
}

#[derive(Clone)]
pub(crate) enum PackedPageOverride {
    Residual { pid_id: u64, fragment: PageFragment },
    Drained,
}

#[derive(Clone, Copy)]
struct PackedRecordMeta {
    key_offset: u32,
    key_len: u32,
    value_offset: u32,
    value_len: u32,
    external_value_ref: bool,
    op_type: OpType,
    wal_pos: u64,
}

impl PackedRecordMeta {
    fn key<'a>(&self, key_buffer: &'a [u8]) -> &'a [u8] {
        let start = self.key_offset as usize;
        let end = start + self.key_len as usize;
        &key_buffer[start..end]
    }

    fn value<'a>(&self, value_buffer: &'a [u8]) -> &'a [u8] {
        let start = self.value_offset as usize;
        let end = start + self.value_len as usize;
        &value_buffer[start..end]
    }
}

#[derive(Clone, Copy)]
struct LivePageState {
    pid_id: u64,
    buffered_bytes: usize,
    min_wal_pos: u64,
}

pub(crate) struct PackedSealedGeneration {
    data: Vec<u8>,
    pages: Vec<PackedPageEntry>,
    page_index: FxHashMap<usize, usize>,
    overrides: FxDashMap<usize, PackedPageOverride>,
    selected_pages: FxDashSet<usize>,
    live_bytes: AtomicUsize,
    live_pages: AtomicUsize,
}

impl PackedSealedGeneration {
    pub(crate) fn from_fragments(
        _generation_id: u64,
        fragments: Vec<(usize, u64, PageFragment)>,
    ) -> Self {
        let mut data = Vec::new();
        let mut pages = Vec::with_capacity(fragments.len());
        let mut page_index = fx_hash_map_with_capacity(fragments.len());
        let mut live_bytes = 0usize;

        for (idx, (page_offset, pid_id, fragment)) in fragments.into_iter().enumerate() {
            if fragment.record_count() == 0 {
                continue;
            }

            let buffered_bytes = fragment.buffered_bytes();
            let min_wal_pos = fragment.min_wal_pos();
            let data_offset = data.len();
            let encoded = encode_fragment(fragment);
            let data_len = encoded.len();
            data.extend_from_slice(&encoded);
            pages.push(PackedPageEntry {
                page_offset,
                pid_id,
                min_wal_pos,
                data_offset,
                data_len,
                buffered_bytes,
            });
            page_index.insert(page_offset, idx);
            live_bytes = live_bytes.saturating_add(buffered_bytes);
        }

        let live_pages = page_index.len();

        Self {
            data,
            pages,
            page_index,
            overrides: fx_dash_map(),
            selected_pages: fx_dash_set(),
            live_bytes: AtomicUsize::new(live_bytes),
            live_pages: AtomicUsize::new(live_pages),
        }
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn page_count(&self) -> usize {
        self.live_pages.load(Ordering::Relaxed)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.page_count() == 0
    }

    pub(crate) fn contains_page(&self, page_offset: usize) -> bool {
        self.live_page_state(page_offset).is_some()
    }

    pub(crate) fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        match self.override_state(page_offset) {
            Some(PackedPageOverride::Residual { fragment, .. }) => return fragment.get(key),
            Some(PackedPageOverride::Drained) => return None,
            None => {}
        }

        let entry = self.page_entry(page_offset)?;
        decode_lookup(self.page_data(entry), key)
    }

    pub(crate) fn snapshot_page(&self, page_offset: usize) -> Option<PageRecords> {
        match self.override_state(page_offset) {
            Some(PackedPageOverride::Residual { fragment, .. }) => {
                return Some(fragment.clone().into_page_records());
            }
            Some(PackedPageOverride::Drained) => return None,
            None => {}
        }

        let entry = self.page_entry(page_offset)?;
        Some(decode_page_records(self.page_data(entry)))
    }

    pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
        self.live_pages_snapshot()
            .into_iter()
            .map(|(_, state)| state.min_wal_pos)
            .min()
    }

    pub(crate) fn select_oldest_candidates(&self, max_pages: usize) -> Vec<(usize, u64, u64)> {
        if max_pages == 0 {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(max_pages);
        let mut pages = self.live_pages_snapshot();
        pages.sort_unstable_by(|a, b| {
            a.1.min_wal_pos
                .cmp(&b.1.min_wal_pos)
                .then_with(|| a.0.cmp(&b.0))
        });

        for (page_offset, state) in pages {
            if out.len() >= max_pages {
                break;
            }
            if !self.selected_pages.insert(page_offset) {
                continue;
            }
            if self.live_page_state(page_offset).is_some() {
                out.push((page_offset, state.pid_id, state.min_wal_pos));
            } else {
                self.selected_pages.remove(&page_offset);
            }
        }

        out
    }

    pub(crate) fn select_largest_candidates(&self, max_pages: usize) -> Vec<(usize, u64)> {
        self.select_by_size(max_pages, true)
    }

    pub(crate) fn select_smallest_candidates(&self, max_pages: usize) -> Vec<(usize, u64)> {
        self.select_by_size(max_pages, false)
    }

    pub(crate) fn take_page_records(&self, page_offset: usize) -> Option<PageRecords> {
        let records = self.snapshot_page(page_offset)?;
        self.replace_page_records(page_offset, Vec::new(), 0);
        Some(records)
    }

    pub(crate) fn replace_page_records(
        &self,
        page_offset: usize,
        records: PageRecords,
        pid_id: u64,
    ) {
        let previous = self.live_page_state(page_offset);

        if records.is_empty() {
            if self.page_index.contains_key(&page_offset) {
                self.overrides
                    .insert(page_offset, PackedPageOverride::Drained);
            } else {
                self.overrides.remove(&page_offset);
            }
        } else if let Some(fragment) = PageFragment::from_page_records(records) {
            self.overrides.insert(
                page_offset,
                PackedPageOverride::Residual { pid_id, fragment },
            );
        }

        let current = self.live_page_state(page_offset);
        self.update_live_totals(previous, current);
    }

    pub(crate) fn remove_key(&self, page_offset: usize, key: &[u8]) -> bool {
        let Some(mut records) = self.snapshot_page(page_offset) else {
            return false;
        };
        let before = records.len();
        records.retain(|(existing_key, _, _, _)| existing_key.as_slice() != key);
        if records.len() == before {
            return false;
        }

        let pid_id = self.page_pid(page_offset).unwrap_or(0);
        self.replace_page_records(page_offset, records, pid_id);
        true
    }

    pub(crate) fn redistribute(
        &self,
        old_page_offset: usize,
        new_page_offset: usize,
        new_pid_id: u64,
        split_key: &[u8],
    ) {
        let Some(records) = self.snapshot_page(old_page_offset) else {
            return;
        };

        let mut old_records = Vec::new();
        let mut new_records = self.snapshot_page(new_page_offset).unwrap_or_default();

        for record in records {
            if record.0.as_slice() >= split_key {
                new_records.push(record);
            } else {
                old_records.push(record);
            }
        }

        if old_records.len()
            == self
                .snapshot_page(old_page_offset)
                .map(|r| r.len())
                .unwrap_or(0)
            && new_records.is_empty()
        {
            return;
        }

        let old_pid_id = self.page_pid(old_page_offset).unwrap_or(new_pid_id);
        self.replace_page_records(old_page_offset, old_records, old_pid_id);
        self.replace_page_records(new_page_offset, new_records, new_pid_id);
    }

    fn select_by_size(&self, max_pages: usize, largest: bool) -> Vec<(usize, u64)> {
        if max_pages == 0 {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(max_pages);
        let mut pages = self.live_pages_snapshot();
        pages.sort_unstable_by(|a, b| {
            if largest {
                b.1.buffered_bytes
                    .cmp(&a.1.buffered_bytes)
                    .then_with(|| a.0.cmp(&b.0))
            } else {
                a.1.buffered_bytes
                    .cmp(&b.1.buffered_bytes)
                    .then_with(|| a.0.cmp(&b.0))
            }
        });
        for (page_offset, state) in pages {
            if out.len() >= max_pages {
                break;
            }
            if !self.selected_pages.insert(page_offset) {
                continue;
            }
            if self.live_page_state(page_offset).is_some() {
                out.push((page_offset, state.pid_id));
            } else {
                self.selected_pages.remove(&page_offset);
            }
        }

        out
    }

    pub(crate) fn release_selected_page(&self, page_offset: usize) {
        self.selected_pages.remove(&page_offset);
    }

    pub(crate) fn reserve_page(&self, page_offset: usize) -> bool {
        if !self.selected_pages.insert(page_offset) {
            return false;
        }
        if self.live_page_state(page_offset).is_some() {
            true
        } else {
            self.selected_pages.remove(&page_offset);
            false
        }
    }

    pub(crate) fn has_selected_pages(&self) -> bool {
        !self.selected_pages.is_empty()
    }

    pub(crate) fn live_page_offsets(&self) -> Vec<usize> {
        self.live_pages_snapshot()
            .into_iter()
            .map(|(page_offset, _)| page_offset)
            .collect()
    }

    fn override_only_pages(&self) -> Vec<(usize, u64, u64, usize)> {
        let mut out = Vec::new();
        for entry in self.overrides.iter() {
            if self.page_index.contains_key(entry.key()) {
                continue;
            }
            let PackedPageOverride::Residual { pid_id, fragment } = entry.value().clone() else {
                continue;
            };
            out.push((
                *entry.key(),
                pid_id,
                fragment.min_wal_pos(),
                fragment.buffered_bytes(),
            ));
        }
        out
    }

    fn live_pages_snapshot(&self) -> Vec<(usize, LivePageState)> {
        let mut out = Vec::with_capacity(self.page_count());
        for entry in &self.pages {
            if let Some(state) = self.live_page_state(entry.page_offset) {
                out.push((entry.page_offset, state));
            }
        }
        for (page_offset, pid_id, min_wal_pos, buffered_bytes) in self.override_only_pages() {
            out.push((
                page_offset,
                LivePageState {
                    pid_id,
                    buffered_bytes,
                    min_wal_pos,
                },
            ));
        }
        out
    }

    fn page_entry(&self, page_offset: usize) -> Option<&PackedPageEntry> {
        let page_idx = *self.page_index.get(&page_offset)?;
        self.pages.get(page_idx)
    }

    fn page_data<'a>(&'a self, entry: &PackedPageEntry) -> &'a [u8] {
        &self.data[entry.data_offset..entry.data_offset + entry.data_len]
    }

    pub(crate) fn page_pid(&self, page_offset: usize) -> Option<u64> {
        match self.override_state(page_offset) {
            Some(PackedPageOverride::Residual { pid_id, .. }) => Some(pid_id),
            Some(PackedPageOverride::Drained) => None,
            None => self.page_entry(page_offset).map(|entry| entry.pid_id),
        }
    }

    fn live_page_state(&self, page_offset: usize) -> Option<LivePageState> {
        match self.override_state(page_offset) {
            Some(PackedPageOverride::Residual { pid_id, fragment }) => {
                return Some(LivePageState {
                    pid_id,
                    buffered_bytes: fragment.buffered_bytes(),
                    min_wal_pos: fragment.min_wal_pos(),
                });
            }
            Some(PackedPageOverride::Drained) => return None,
            None => {}
        }

        let entry = self.page_entry(page_offset)?;
        Some(LivePageState {
            pid_id: entry.pid_id,
            buffered_bytes: entry.buffered_bytes,
            min_wal_pos: entry.min_wal_pos,
        })
    }

    fn override_state(&self, page_offset: usize) -> Option<PackedPageOverride> {
        self.overrides
            .get(&page_offset)
            .map(|override_entry| override_entry.value().clone())
    }

    fn update_live_totals(&self, previous: Option<LivePageState>, current: Option<LivePageState>) {
        match (previous, current) {
            (Some(prev), Some(cur)) => match cur.buffered_bytes.cmp(&prev.buffered_bytes) {
                std::cmp::Ordering::Less => {
                    self.live_bytes
                        .fetch_sub(prev.buffered_bytes - cur.buffered_bytes, Ordering::Relaxed);
                }
                std::cmp::Ordering::Greater => {
                    self.live_bytes
                        .fetch_add(cur.buffered_bytes - prev.buffered_bytes, Ordering::Relaxed);
                }
                std::cmp::Ordering::Equal => {}
            },
            (Some(prev), None) => {
                self.live_pages.fetch_sub(1, Ordering::Relaxed);
                self.live_bytes
                    .fetch_sub(prev.buffered_bytes, Ordering::Relaxed);
            }
            (None, Some(cur)) => {
                self.live_pages.fetch_add(1, Ordering::Relaxed);
                self.live_bytes
                    .fetch_add(cur.buffered_bytes, Ordering::Relaxed);
            }
            (None, None) => {}
        }
    }
}

fn encode_fragment(fragment: PageFragment) -> Vec<u8> {
    encode_page_records(fragment.into_page_records())
}

fn encode_page_records(records: PageRecords) -> Vec<u8> {
    let record_count = records.len();
    let key_bytes = records
        .iter()
        .map(|(key, _, _, _)| key.len())
        .sum::<usize>();
    let value_bytes = records
        .iter()
        .map(|(_, value, _, _)| value.len())
        .sum::<usize>();

    let total_len =
        PACKED_PAGE_HEADER_BYTES + record_count * PACKED_PAGE_META_BYTES + key_bytes + value_bytes;
    let mut out = vec![0u8; total_len];
    write_u32(&mut out[0..4], record_count as u32);
    write_u32(&mut out[4..8], key_bytes as u32);
    write_u32(&mut out[8..12], value_bytes as u32);

    let key_base = PACKED_PAGE_HEADER_BYTES + record_count * PACKED_PAGE_META_BYTES;
    let value_base = key_base + key_bytes;
    let mut key_cursor = 0usize;
    let mut value_cursor = 0usize;

    for (idx, (key, value, op_type, wal_pos)) in records.into_iter().enumerate() {
        let meta_offset = PACKED_PAGE_HEADER_BYTES + idx * PACKED_PAGE_META_BYTES;
        write_u32(&mut out[meta_offset..meta_offset + 4], key_cursor as u32);
        write_u32(&mut out[meta_offset + 4..meta_offset + 8], key.len() as u32);
        write_u32(
            &mut out[meta_offset + 8..meta_offset + 12],
            value_cursor as u32,
        );
        write_u32(
            &mut out[meta_offset + 12..meta_offset + 16],
            value.len() as u32,
        );
        out[meta_offset + 16] = op_type as u8;
        out[meta_offset + 17] = matches!(value, StoredValue::DurableRef(_)) as u8;
        write_u64(&mut out[meta_offset + 24..meta_offset + 32], wal_pos);

        out[key_base + key_cursor..key_base + key_cursor + key.len()].copy_from_slice(&key);
        let value_bytes = value.to_physical_bytes();
        out[value_base + value_cursor..value_base + value_cursor + value_bytes.len()]
            .copy_from_slice(&value_bytes);
        key_cursor += key.len();
        value_cursor += value_bytes.len();
    }

    out
}

fn decode_page_records(page: &[u8]) -> PageRecords {
    let (record_count, key_buffer_len, _value_buffer_len) = decode_header(page);
    let key_base = PACKED_PAGE_HEADER_BYTES + record_count * PACKED_PAGE_META_BYTES;
    let value_base = key_base + key_buffer_len;
    let key_buffer = &page[key_base..value_base];
    let value_buffer = &page[value_base..];

    let mut out = Vec::with_capacity(record_count);
    for idx in 0..record_count {
        let meta = decode_meta(page, idx);
        out.push((
            meta.key(key_buffer).to_vec(),
            StoredValue::from_physical_bytes(meta.value(value_buffer), meta.external_value_ref)
                .expect("invalid packed stored value"),
            meta.op_type,
            meta.wal_pos,
        ));
    }
    out
}

fn decode_lookup(page: &[u8], key: &[u8]) -> Option<MemPageResult> {
    let (record_count, key_buffer_len, _value_buffer_len) = decode_header(page);
    let key_base = PACKED_PAGE_HEADER_BYTES + record_count * PACKED_PAGE_META_BYTES;
    let value_base = key_base + key_buffer_len;
    let key_buffer = &page[key_base..value_base];
    let value_buffer = &page[value_base..];

    for idx in (0..record_count).rev() {
        let meta = decode_meta(page, idx);
        if meta.key(key_buffer) != key {
            continue;
        }
        return match meta.op_type {
            OpType::Insert | OpType::Cache => Some(if meta.external_value_ref {
                MemPageResult::DurableValueRef(
                    DurableValueRef::decode(meta.value(value_buffer))
                        .expect("invalid packed durable value ref"),
                )
            } else {
                MemPageResult::Found(meta.value(value_buffer).to_vec())
            }),
            OpType::Delete | OpType::Phantom => Some(MemPageResult::Deleted),
        };
    }

    None
}

fn decode_header(page: &[u8]) -> (usize, usize, usize) {
    (
        read_u32(&page[0..4]) as usize,
        read_u32(&page[4..8]) as usize,
        read_u32(&page[8..12]) as usize,
    )
}

fn decode_meta(page: &[u8], idx: usize) -> PackedRecordMeta {
    let meta_offset = PACKED_PAGE_HEADER_BYTES + idx * PACKED_PAGE_META_BYTES;
    PackedRecordMeta {
        key_offset: read_u32(&page[meta_offset..meta_offset + 4]),
        key_len: read_u32(&page[meta_offset + 4..meta_offset + 8]),
        value_offset: read_u32(&page[meta_offset + 8..meta_offset + 12]),
        value_len: read_u32(&page[meta_offset + 12..meta_offset + 16]),
        external_value_ref: page[meta_offset + 17] != 0,
        op_type: decode_op_type(page[meta_offset + 16]),
        wal_pos: read_u64(&page[meta_offset + 24..meta_offset + 32]),
    }
}

fn decode_op_type(value: u8) -> OpType {
    match value {
        0 => OpType::Insert,
        1 => OpType::Delete,
        2 => OpType::Cache,
        3 => OpType::Phantom,
        other => panic!("invalid packed op type {}", other),
    }
}

fn read_u32(bytes: &[u8]) -> u32 {
    let mut buf = [0u8; 4];
    buf.copy_from_slice(bytes);
    u32::from_le_bytes(buf)
}

fn read_u64(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(bytes);
    u64::from_le_bytes(buf)
}

fn write_u32(dst: &mut [u8], value: u32) {
    dst.copy_from_slice(&value.to_le_bytes());
}

fn write_u64(dst: &mut [u8], value: u64) {
    dst.copy_from_slice(&value.to_le_bytes());
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    fn inline(value: impl Into<Vec<u8>>) -> StoredValue {
        StoredValue::inline(value)
    }

    #[test]
    fn packed_generation_roundtrip_preserves_records() {
        let fragment = PageFragment::from_page_records(vec![
            (b"k0".to_vec(), inline(b"v0".to_vec()), OpType::Insert, 10),
            (b"k1".to_vec(), inline(b"v1".to_vec()), OpType::Delete, 20),
        ])
        .expect("fragment");

        let generation = PackedSealedGeneration::from_fragments(7, vec![(11, 42, fragment)]);
        let snapshot = generation.snapshot_page(11).expect("page snapshot");
        assert_eq!(snapshot.len(), 2);
        assert_eq!(snapshot[0].0, b"k0");
        assert_eq!(snapshot[0].1, inline(b"v0".to_vec()));
        assert_eq!(snapshot[0].2, OpType::Insert);
        assert_eq!(snapshot[0].3, 10);
        assert_eq!(snapshot[1].0, b"k1");
        assert_eq!(snapshot[1].2, OpType::Delete);
    }

    #[test]
    fn packed_generation_point_lookup_matches_fragment() {
        let fragment = PageFragment::from_page_records(vec![
            (b"k0".to_vec(), inline(b"old".to_vec()), OpType::Insert, 10),
            (b"k0".to_vec(), inline(b"new".to_vec()), OpType::Insert, 11),
            (b"k1".to_vec(), inline(Vec::new()), OpType::Delete, 12),
        ])
        .expect("fragment");

        let generation = PackedSealedGeneration::from_fragments(1, vec![(0, 100, fragment)]);
        match generation.get(0, b"k0").expect("k0") {
            MemPageResult::Found(value) => assert_eq!(value, b"new"),
            MemPageResult::DurableValueRef(_) => panic!("expected inline value"),
            MemPageResult::WalRef { .. } => panic!("expected inline value"),
            MemPageResult::ValueLogRef { .. } => panic!("expected inline value"),
            MemPageResult::Deleted => panic!("expected value"),
        }
        assert!(matches!(
            generation.get(0, b"k1").expect("k1"),
            MemPageResult::Deleted
        ));
    }
}
