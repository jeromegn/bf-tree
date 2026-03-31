use std::fs::OpenOptions;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use crate::{fs::VfsImpl, nodes::DISK_PAGE_SIZE};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DurableValueRef {
    pub(crate) blob_pos: u64,
    pub(crate) value_len: u32,
}

impl DurableValueRef {
    pub(crate) const STORED_LEN: usize = std::mem::size_of::<u64>() + std::mem::size_of::<u32>();

    pub(crate) fn encode(self) -> [u8; Self::STORED_LEN] {
        let mut encoded = [0u8; Self::STORED_LEN];
        encoded[..8].copy_from_slice(&self.blob_pos.to_le_bytes());
        encoded[8..12].copy_from_slice(&self.value_len.to_le_bytes());
        encoded
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::STORED_LEN {
            return None;
        }
        let mut blob_pos = [0u8; 8];
        blob_pos.copy_from_slice(&bytes[..8]);
        let mut value_len = [0u8; 4];
        value_len.copy_from_slice(&bytes[8..12]);
        Some(Self {
            blob_pos: u64::from_le_bytes(blob_pos),
            value_len: u32::from_le_bytes(value_len),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StoredValue {
    Inline(Vec<u8>),
    DurableRef(DurableValueRef),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoredValueRef<'a> {
    Inline(&'a [u8]),
    DurableRef(DurableValueRef),
}

impl StoredValue {
    pub(crate) fn inline(value: impl Into<Vec<u8>>) -> Self {
        Self::Inline(value.into())
    }

    pub(crate) fn durable_ref(value_ref: DurableValueRef) -> Self {
        Self::DurableRef(value_ref)
    }

    pub(crate) fn as_ref(&self) -> StoredValueRef<'_> {
        match self {
            Self::Inline(value) => StoredValueRef::Inline(value),
            Self::DurableRef(value_ref) => StoredValueRef::DurableRef(*value_ref),
        }
    }

    pub(crate) fn logical_len(&self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(value_ref) => value_ref.value_len as usize,
        }
    }

    pub(crate) fn physical_len(&self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(_) => DurableValueRef::STORED_LEN,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.physical_len()
    }

    pub(crate) fn to_physical_bytes(&self) -> Vec<u8> {
        match self {
            Self::Inline(value) => value.clone(),
            Self::DurableRef(value_ref) => value_ref.encode().to_vec(),
        }
    }

    pub(crate) fn from_physical_bytes(bytes: &[u8], external_value_ref: bool) -> io::Result<Self> {
        if external_value_ref {
            let value_ref = DurableValueRef::decode(bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid durable value ref encoding",
                )
            })?;
            Ok(Self::DurableRef(value_ref))
        } else {
            Ok(Self::Inline(bytes.to_vec()))
        }
    }

    pub(crate) fn materialize(
        &self,
        value_log: &ValueLog,
        out_buffer: &mut [u8],
    ) -> io::Result<usize> {
        match self {
            Self::Inline(value) => {
                if out_buffer.len() < value.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "output buffer too small for inline value",
                    ));
                }
                out_buffer[..value.len()].copy_from_slice(value);
                Ok(value.len())
            }
            Self::DurableRef(value_ref) => value_log.read_value_ref(*value_ref, out_buffer),
        }
    }
}

impl<'a> StoredValueRef<'a> {
    pub(crate) fn logical_len(self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(value_ref) => value_ref.value_len as usize,
        }
    }

    pub(crate) fn physical_len(self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(_) => DurableValueRef::STORED_LEN,
        }
    }

    pub(crate) fn durable_value_ref(self) -> Option<DurableValueRef> {
        match self {
            Self::Inline(_) => None,
            Self::DurableRef(value_ref) => Some(value_ref),
        }
    }

    pub(crate) fn as_inline(self) -> Option<&'a [u8]> {
        match self {
            Self::Inline(value) => Some(value),
            Self::DurableRef(_) => None,
        }
    }

    pub(crate) fn to_owned(self) -> StoredValue {
        match self {
            Self::Inline(value) => StoredValue::Inline(value.to_vec()),
            Self::DurableRef(value_ref) => StoredValue::DurableRef(value_ref),
        }
    }
}

fn write_all_at(file: &std::fs::File, mut buffer: &[u8], mut offset: u64) -> io::Result<()> {
    while !buffer.is_empty() {
        let written = file.write_at(buffer, offset)?;
        if written == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "failed to append to value log",
            ));
        }
        buffer = &buffer[written..];
        offset = offset.saturating_add(written as u64);
    }
    Ok(())
}

fn read_exact_at(file: &std::fs::File, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buffer.is_empty() {
        let read = file.read_at(buffer, offset)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read from value log",
            ));
        }
        let (_, rest) = buffer.split_at_mut(read);
        buffer = rest;
        offset = offset.saturating_add(read as u64);
    }
    Ok(())
}

struct ValueLogState {
    file: std::fs::File,
    len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PersistedFreeValueSlot {
    pub(crate) blob_pos: u64,
    pub(crate) alloc_size: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AppendValueStats {
    pub(crate) total_ns: u64,
    pub(crate) alloc_ns: u64,
    pub(crate) write_ns: u64,
    pub(crate) reused_slot: bool,
    pub(crate) alloc_size: usize,
}

struct VfsValueLogState {
    vfs: Arc<dyn VfsImpl>,
    free_offsets_by_size: Mutex<std::collections::BTreeMap<usize, Vec<usize>>>,
    last_packed_alloc_size: AtomicUsize,
}

enum ValueLogBackend {
    File(Mutex<ValueLogState>),
    Vfs(VfsValueLogState),
}

pub(crate) struct ValueLog {
    backend: ValueLogBackend,
}

const MIN_PACKED_VALUE_SLOT_SIZE: usize = 512;

fn align_allocation_size(value_len: usize) -> usize {
    if value_len == 0 {
        return DISK_PAGE_SIZE;
    }
    if value_len < DISK_PAGE_SIZE {
        return value_len
            .max(MIN_PACKED_VALUE_SLOT_SIZE)
            .next_power_of_two()
            .min(DISK_PAGE_SIZE);
    }
    value_len.div_ceil(DISK_PAGE_SIZE) * DISK_PAGE_SIZE
}

fn allocate_vfs_blob_offset(
    state: &VfsValueLogState,
    free_offsets_by_size: &mut std::collections::BTreeMap<usize, Vec<usize>>,
    alloc_size: usize,
) -> (usize, bool) {
    if let Some(offset) = free_offsets_by_size
        .get_mut(&alloc_size)
        .and_then(|offsets| offsets.pop())
    {
        return (offset, true);
    }

    if alloc_size < DISK_PAGE_SIZE {
        let page_offset = state.vfs.alloc_offset(DISK_PAGE_SIZE);
        let slots_per_page = DISK_PAGE_SIZE / alloc_size;
        if slots_per_page > 1 {
            let offsets = free_offsets_by_size.entry(alloc_size).or_default();
            for slot_idx in (1..slots_per_page).rev() {
                offsets.push(page_offset + slot_idx * alloc_size);
            }
        }
        return (page_offset, false);
    }

    (state.vfs.alloc_offset(alloc_size), false)
}

impl ValueLog {
    pub(crate) fn new(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            backend: ValueLogBackend::File(Mutex::new(ValueLogState { file, len })),
        })
    }

    pub(crate) fn new_vfs(vfs: Arc<dyn VfsImpl>) -> Self {
        Self::new_vfs_with_free_slots(vfs, Vec::new())
    }

    pub(crate) fn new_vfs_with_free_slots(
        vfs: Arc<dyn VfsImpl>,
        free_slots: Vec<PersistedFreeValueSlot>,
    ) -> Self {
        let mut free_offsets_by_size = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for slot in free_slots {
            let Ok(alloc_size) = usize::try_from(slot.alloc_size) else {
                continue;
            };
            let Ok(blob_pos) = usize::try_from(slot.blob_pos) else {
                continue;
            };
            if alloc_size == 0 {
                continue;
            }
            free_offsets_by_size
                .entry(alloc_size)
                .or_default()
                .push(blob_pos);
        }
        Self {
            backend: ValueLogBackend::Vfs(VfsValueLogState {
                vfs,
                free_offsets_by_size: Mutex::new(free_offsets_by_size),
                last_packed_alloc_size: AtomicUsize::new(0),
            }),
        }
    }

    pub(crate) fn append_blob(&self, values: &[u8]) -> io::Result<u64> {
        Ok(self.append_blob_with_stats(values)?.0)
    }

    pub(crate) fn append_blob_with_stats(
        &self,
        values: &[u8],
    ) -> io::Result<(u64, AppendValueStats)> {
        let total_start = std::time::Instant::now();
        match &self.backend {
            ValueLogBackend::File(state) => {
                let mut state = state.lock().expect("value log poisoned");
                let pos = state.len;
                let write_start = std::time::Instant::now();
                write_all_at(&state.file, values, pos)?;
                let write_ns = write_start.elapsed().as_nanos() as u64;
                state.len = state.len.saturating_add(values.len() as u64);
                Ok((
                    pos,
                    AppendValueStats {
                        total_ns: total_start.elapsed().as_nanos() as u64,
                        alloc_ns: 0,
                        write_ns,
                        reused_slot: false,
                        alloc_size: values.len(),
                    },
                ))
            }
            ValueLogBackend::Vfs(state) => {
                let alloc_size = align_allocation_size(values.len());
                if alloc_size < DISK_PAGE_SIZE {
                    state.last_packed_alloc_size.store(alloc_size, Ordering::Release);
                }
                let alloc_start = std::time::Instant::now();
                let (offset, reused_slot) = {
                    let mut free_offsets = state
                        .free_offsets_by_size
                        .lock()
                        .expect("value log free list poisoned");
                    allocate_vfs_blob_offset(state, &mut free_offsets, alloc_size)
                };
                let alloc_ns = alloc_start.elapsed().as_nanos() as u64;
                let write_start = std::time::Instant::now();
                if !values.is_empty() {
                    state.vfs.write(offset, values);
                }
                let write_ns = write_start.elapsed().as_nanos() as u64;
                Ok((
                    offset as u64,
                    AppendValueStats {
                        total_ns: total_start.elapsed().as_nanos() as u64,
                        alloc_ns,
                        write_ns,
                        reused_slot,
                        alloc_size,
                    },
                ))
            }
        }
    }

    pub(crate) fn append_value(&self, value: &[u8]) -> io::Result<DurableValueRef> {
        let blob_pos = self.append_blob(value)?;
        Ok(DurableValueRef {
            blob_pos,
            value_len: value.len() as u32,
        })
    }

    pub(crate) fn append_value_with_stats(
        &self,
        value: &[u8],
    ) -> io::Result<(DurableValueRef, AppendValueStats)> {
        let (blob_pos, stats) = self.append_blob_with_stats(value)?;
        Ok(DurableValueRef {
            blob_pos,
            value_len: value.len() as u32,
        })
        .map(|value_ref| (value_ref, stats))
    }

    pub(crate) fn read_blob_at(
        &self,
        blob_pos: u64,
        value_offset: usize,
        value_len: usize,
        out_buffer: &mut [u8],
    ) -> io::Result<usize> {
        let len = value_len.min(out_buffer.len());
        if len == 0 {
            return Ok(0);
        }
        let start = blob_pos.saturating_add(value_offset as u64);
        match &self.backend {
            ValueLogBackend::File(state) => {
                let state = state.lock().expect("value log poisoned");
                read_exact_at(&state.file, &mut out_buffer[..len], start)?;
            }
            ValueLogBackend::Vfs(state) => {
                state.vfs.read(start as usize, &mut out_buffer[..len]);
            }
        }
        Ok(len)
    }

    pub(crate) fn read_value_ref(
        &self,
        value_ref: DurableValueRef,
        out_buffer: &mut [u8],
    ) -> io::Result<usize> {
        self.read_blob_at(
            value_ref.blob_pos,
            0,
            value_ref.value_len as usize,
            out_buffer,
        )
    }

    pub(crate) fn flush(&self) -> io::Result<()> {
        match &self.backend {
            ValueLogBackend::File(state) => {
                let state = state.lock().expect("value log poisoned");
                state.file.sync_data()
            }
            ValueLogBackend::Vfs(state) => {
                state.vfs.flush();
                Ok(())
            }
        }
    }

    pub(crate) fn requires_separate_flush(&self) -> bool {
        matches!(self.backend, ValueLogBackend::File(_))
    }

    pub(crate) fn prefill_recent_packed_slots(
        &self,
        low_watermark_bytes: usize,
        target_bytes: usize,
    ) -> io::Result<usize> {
        let ValueLogBackend::Vfs(state) = &self.backend else {
            return Ok(0);
        };

        let alloc_size = state.last_packed_alloc_size.load(Ordering::Acquire);
        if alloc_size == 0 || alloc_size >= DISK_PAGE_SIZE {
            return Ok(0);
        }

        let slots_per_page = DISK_PAGE_SIZE / alloc_size;
        if slots_per_page <= 1 {
            return Ok(0);
        }

        let low_slots = (low_watermark_bytes / alloc_size).max(slots_per_page);
        let target_slots = (target_bytes / alloc_size).max(low_slots);
        let current_free = {
            let free_offsets = state
                .free_offsets_by_size
                .lock()
                .expect("value log free list poisoned");
            free_offsets.get(&alloc_size).map(|offsets| offsets.len()).unwrap_or(0)
        };
        if current_free >= low_slots {
            return Ok(0);
        }

        let needed_slots = target_slots.saturating_sub(current_free);
        let pages_to_alloc = needed_slots.div_ceil(slots_per_page);
        let zero_page = vec![0u8; DISK_PAGE_SIZE];
        let mut prepared_offsets = Vec::with_capacity(pages_to_alloc.saturating_mul(slots_per_page));
        for _ in 0..pages_to_alloc {
            let page_offset = state.vfs.alloc_offset(DISK_PAGE_SIZE);
            state.vfs.write(page_offset, &zero_page);
            for slot_idx in (0..slots_per_page).rev() {
                prepared_offsets.push(page_offset + slot_idx * alloc_size);
            }
        }

        let slots_added = prepared_offsets.len();
        let mut free_offsets = state
            .free_offsets_by_size
            .lock()
            .expect("value log free list poisoned");
        free_offsets
            .entry(alloc_size)
            .or_default()
            .extend(prepared_offsets);
        Ok(slots_added)
    }

    pub(crate) fn persisted_free_slots(&self) -> Vec<PersistedFreeValueSlot> {
        let ValueLogBackend::Vfs(state) = &self.backend else {
            return Vec::new();
        };
        let free_offsets = state
            .free_offsets_by_size
            .lock()
            .expect("value log free list poisoned");
        let mut slots = Vec::new();
        for (&alloc_size, offsets) in free_offsets.iter() {
            for &offset in offsets {
                slots.push(PersistedFreeValueSlot {
                    blob_pos: offset as u64,
                    alloc_size: alloc_size as u64,
                });
            }
        }
        slots
    }

    pub(crate) fn retire_value_ref(&self, value_ref: DurableValueRef) {
        let ValueLogBackend::Vfs(state) = &self.backend else {
            return;
        };
        let alloc_size = align_allocation_size(value_ref.value_len as usize);
        let mut free_offsets = state
            .free_offsets_by_size
            .lock()
            .expect("value log free list poisoned");
        free_offsets
            .entry(alloc_size)
            .or_default()
            .push(value_ref.blob_pos as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::{DurableValueRef, PersistedFreeValueSlot, ValueLog};
    use crate::fs::MemoryVfs;
    use std::sync::Arc;

    #[test]
    fn value_log_appends_and_reads_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let log = ValueLog::new(dir.path().join("values.log")).unwrap();
        let pos1 = log.append_blob(b"abcdef").unwrap();
        let pos2 = log.append_blob(b"ghijkl").unwrap();
        assert_eq!(pos1, 0);
        assert_eq!(pos2, 6);

        let mut out = [0u8; 3];
        let len = log.read_blob_at(pos2, 1, 3, &mut out).unwrap();
        assert_eq!(len, 3);
        assert_eq!(&out, b"hij");
    }

    #[test]
    fn durable_value_ref_encodes_and_decodes() {
        let value_ref = DurableValueRef {
            blob_pos: 123,
            value_len: 456,
        };
        let encoded = value_ref.encode();
        assert_eq!(DurableValueRef::decode(&encoded), Some(value_ref));
    }

    #[test]
    fn vfs_value_log_reuses_retired_slots() {
        let log = ValueLog::new_vfs(Arc::new(MemoryVfs::new()));

        let first = log.append_value(b"abcdef").unwrap();
        let second = log.append_value(b"ghijkl").unwrap();
        assert_ne!(first.blob_pos, second.blob_pos);

        log.retire_value_ref(first);

        let third = log.append_value(b"mnopqr").unwrap();
        assert_eq!(third.blob_pos, first.blob_pos);

        let mut out = [0u8; 6];
        let len = log.read_value_ref(third, &mut out).unwrap();
        assert_eq!(len, 6);
        assert_eq!(&out, b"mnopqr");
    }

    #[test]
    fn vfs_value_log_packs_two_2k_values_per_disk_page() {
        let log = ValueLog::new_vfs(Arc::new(MemoryVfs::new()));

        let first = log.append_value(&vec![1u8; 2048]).unwrap();
        let second = log.append_value(&vec![2u8; 2048]).unwrap();
        let third = log.append_value(&vec![3u8; 2048]).unwrap();

        assert_eq!(super::align_allocation_size(2048), 2048);
        assert_eq!(second.blob_pos.abs_diff(first.blob_pos), 2048);
        assert_ne!(third.blob_pos, first.blob_pos);
        assert_ne!(third.blob_pos, second.blob_pos);
    }

    #[test]
    fn vfs_value_log_reuses_packed_half_page_slots() {
        let log = ValueLog::new_vfs(Arc::new(MemoryVfs::new()));

        let first = log.append_value(&vec![1u8; 2048]).unwrap();
        let second = log.append_value(&vec![2u8; 2048]).unwrap();
        assert_eq!(second.blob_pos, first.blob_pos + 2048);

        log.retire_value_ref(first);

        let third = log.append_value(&vec![3u8; 2048]).unwrap();
        assert_eq!(third.blob_pos, first.blob_pos);
    }

    #[test]
    fn vfs_value_log_restores_persisted_free_slots() {
        let vfs = Arc::new(MemoryVfs::new());
        let log = ValueLog::new_vfs(vfs.clone());

        let first = log.append_value(b"abcdef").unwrap();
        let second = log.append_value(b"ghijkl").unwrap();
        assert_ne!(first.blob_pos, second.blob_pos);

        log.retire_value_ref(first);
        let free_slots = log.persisted_free_slots();
        assert_eq!(free_slots.len(), 7);
        assert!(free_slots.contains(&PersistedFreeValueSlot {
            blob_pos: first.blob_pos,
            alloc_size: super::align_allocation_size(first.value_len as usize) as u64,
        }));

        let restored = ValueLog::new_vfs_with_free_slots(vfs, free_slots);
        let third = restored.append_value(b"mnopqr").unwrap();
        assert_eq!(third.blob_pos, first.blob_pos);
    }
}
