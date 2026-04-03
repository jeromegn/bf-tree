use std::cell::RefCell;
use std::fs::OpenOptions;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};
use std::time::Instant;

use crate::{
    fs::{OffsetAlloc, VfsImpl},
    nodes::DISK_PAGE_SIZE,
    utils::hash::{fx_hash_map, fx_hash_set, FxHashMap, FxHashSet},
};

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
    free_slots: Mutex<FreeSlotState>,
    last_packed_alloc_size: AtomicUsize,
}

struct ChunkedValueLogState {
    dir: PathBuf,
    chunk_size: usize,
    offset_alloc: OffsetAlloc,
    alloc_lock: Mutex<()>,
    open_files: Mutex<FxHashMap<usize, Arc<std::fs::File>>>,
    free_slots: Mutex<FreeSlotState>,
    last_packed_alloc_size: AtomicUsize,
}

struct CachedChunkFile {
    state_id: usize,
    chunk_id: usize,
    file: Arc<std::fs::File>,
}

enum ValueLogBackend {
    File(Mutex<ValueLogState>),
    Vfs(VfsValueLogState),
    Chunked(ChunkedValueLogState),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DurableValueLogCreateBackend {
    Vfs,
    Chunked,
}

pub(crate) struct ValueLog {
    backend: ValueLogBackend,
}

#[derive(Default)]
struct FreeSlotState {
    offsets_by_size: FxHashMap<usize, Vec<usize>>,
    retired_offsets_by_size: FxHashMap<usize, FxHashSet<usize>>,
}

const MIN_PACKED_VALUE_SLOT_SIZE: usize = 512;
const DEFAULT_CHUNKED_VALUE_LOG_CHUNK_SIZE: usize = 512 * 1024 * 1024;
const CHUNKED_VALUE_LOG_MARKER_FILE: &str = "FORMAT";
const CHUNKED_VALUE_LOG_MARKER_VERSION: &str = "bf-tree-overflow-chunks-v1";

thread_local! {
    static LAST_CHUNK_FILE: RefCell<Option<CachedChunkFile>> = const { RefCell::new(None) };
}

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

fn normalize_chunk_size(chunk_size: usize) -> usize {
    chunk_size
        .max(DISK_PAGE_SIZE)
        .next_multiple_of(DISK_PAGE_SIZE)
}

fn overflow_chunk_dir(db_path: &Path) -> PathBuf {
    db_path.with_extension("overflow")
}

fn overflow_chunk_marker_path(dir: &Path) -> PathBuf {
    dir.join(CHUNKED_VALUE_LOG_MARKER_FILE)
}

fn overflow_chunk_file_path(dir: &Path, chunk_id: usize) -> PathBuf {
    dir.join(format!("chunk-{chunk_id:08x}.blob"))
}

fn parse_chunk_file_id(path: &Path) -> Option<usize> {
    let file_name = path.file_name()?.to_str()?;
    let suffix = file_name.strip_prefix("chunk-")?.strip_suffix(".blob")?;
    usize::from_str_radix(suffix, 16).ok()
}

fn write_chunk_marker(dir: &Path, chunk_size: usize) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        overflow_chunk_marker_path(dir),
        format!("{CHUNKED_VALUE_LOG_MARKER_VERSION}\n{chunk_size}\n"),
    )
}

fn read_chunk_marker(db_path: &Path) -> io::Result<Option<usize>> {
    let marker_path = overflow_chunk_marker_path(&overflow_chunk_dir(db_path));
    if !marker_path.exists() {
        return Ok(None);
    }
    let marker = std::fs::read_to_string(marker_path)?;
    let mut lines = marker.lines();
    let Some(version) = lines.next() else {
        return Ok(None);
    };
    if version != CHUNKED_VALUE_LOG_MARKER_VERSION {
        return Ok(None);
    }
    let Some(chunk_size) = lines.next().and_then(|line| line.parse::<usize>().ok()) else {
        return Ok(None);
    };
    Ok(Some(normalize_chunk_size(chunk_size)))
}

fn chunk_size_from_env() -> Option<usize> {
    ["RSB_BFTREE_OVERFLOW_CHUNK_MB", "BFTREE_OVERFLOW_CHUNK_MB"]
        .into_iter()
        .find_map(|name| std::env::var(name).ok())
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|mb| *mb > 0)
        .map(|mb| normalize_chunk_size(mb.saturating_mul(1024 * 1024)))
}

fn durable_backend_from_env() -> Option<DurableValueLogCreateBackend> {
    ["RSB_BFTREE_OVERFLOW_BACKEND", "BFTREE_OVERFLOW_BACKEND"]
        .into_iter()
        .find_map(|name| std::env::var(name).ok())
        .and_then(|value| {
            let value = value.trim();
            if value.eq_ignore_ascii_case("vfs") {
                Some(DurableValueLogCreateBackend::Vfs)
            } else if value.eq_ignore_ascii_case("chunked") {
                Some(DurableValueLogCreateBackend::Chunked)
            } else {
                None
            }
        })
}

fn scan_chunked_virtual_len(dir: &Path, chunk_size: usize) -> io::Result<usize> {
    if !dir.exists() {
        return Ok(0);
    }

    let mut max_end = 0usize;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let Some(chunk_id) = parse_chunk_file_id(&path) else {
            continue;
        };
        let len = entry.metadata()?.len() as usize;
        let end = chunk_id
            .saturating_mul(chunk_size)
            .saturating_add(len.min(chunk_size));
        max_end = max_end.max(end);
    }
    Ok(max_end)
}

fn open_chunk_file(dir: &Path, chunk_id: usize, create: bool) -> io::Result<Arc<std::fs::File>> {
    let start = value_log_stall_trace_threshold_ns()
        .gt(&0)
        .then(Instant::now);
    let path = overflow_chunk_file_path(dir, chunk_id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    if create {
        options.create(true);
    }
    let file = options.open(&path).map(Arc::new)?;
    if let Some(start) = start {
        maybe_log_value_log_stall(
            "open_chunk_file",
            start.elapsed().as_nanos() as u64,
            format!(
                "chunk_id={} create={} path={}",
                chunk_id,
                create,
                path.display()
            ),
        );
    }
    Ok(file)
}

fn packed_allocation_batch_pages(alloc_size: usize) -> usize {
    if alloc_size == 0 || alloc_size >= DISK_PAGE_SIZE {
        return 1;
    }

    // Keep a modest runway of packed slots available after a foreground miss
    // so large-value writers in zero-worker mode do not alternate between
    // "reuse" and "allocate fresh page" on every other insert.
    let target_free_bytes = 128 * 1024usize;
    let slots_per_page = (DISK_PAGE_SIZE / alloc_size).max(1);
    let target_slots = target_free_bytes
        .saturating_add(alloc_size.saturating_sub(1))
        .checked_div(alloc_size)
        .unwrap_or(1)
        .max(slots_per_page);
    target_slots.div_ceil(slots_per_page).clamp(1, 32)
}

fn allocate_vfs_blob_offset(
    state: &VfsValueLogState,
    free_slots: &mut FreeSlotState,
    alloc_size: usize,
) -> (usize, bool) {
    if let Some(offset) = take_free_offset(free_slots, alloc_size) {
        return (offset, true);
    }

    if alloc_size < DISK_PAGE_SIZE {
        let batch_pages = packed_allocation_batch_pages(alloc_size);
        let total_bytes = DISK_PAGE_SIZE.saturating_mul(batch_pages);
        let page_offset = state.vfs.alloc_offset(total_bytes);
        let slots_per_page = DISK_PAGE_SIZE / alloc_size;
        for page_idx in (0..batch_pages).rev() {
            let base_offset = page_offset + page_idx * DISK_PAGE_SIZE;
            let first_slot = if page_idx == 0 { 1 } else { 0 };
            if slots_per_page > first_slot {
                for slot_idx in (first_slot..slots_per_page).rev() {
                    push_free_offset(free_slots, alloc_size, base_offset + slot_idx * alloc_size);
                }
            }
        }
        return (page_offset, false);
    }

    (state.vfs.alloc_offset(alloc_size), false)
}

fn allocate_chunked_virtual_offset(state: &ChunkedValueLogState, alloc_size: usize) -> usize {
    let _guard = state.alloc_lock.lock().expect("chunked value log poisoned");
    let next_offset = state.offset_alloc.next_available_offset();
    let chunk_offset = next_offset % state.chunk_size;
    let remaining_in_chunk = state.chunk_size - chunk_offset;
    if chunk_offset != 0 && remaining_in_chunk < alloc_size {
        state.offset_alloc.alloc(remaining_in_chunk);
    }
    state.offset_alloc.alloc(alloc_size)
}

fn allocate_chunked_blob_offset(
    state: &ChunkedValueLogState,
    free_slots: &mut FreeSlotState,
    alloc_size: usize,
) -> (usize, bool) {
    if let Some(offset) = take_free_offset(free_slots, alloc_size) {
        return (offset, true);
    }

    if alloc_size < DISK_PAGE_SIZE {
        let batch_pages = packed_allocation_batch_pages(alloc_size);
        let total_bytes = DISK_PAGE_SIZE.saturating_mul(batch_pages);
        let page_offset = allocate_chunked_virtual_offset(state, total_bytes);
        let slots_per_page = DISK_PAGE_SIZE / alloc_size;
        for page_idx in (0..batch_pages).rev() {
            let base_offset = page_offset + page_idx * DISK_PAGE_SIZE;
            let first_slot = if page_idx == 0 { 1 } else { 0 };
            if slots_per_page > first_slot {
                for slot_idx in (first_slot..slots_per_page).rev() {
                    push_free_offset(free_slots, alloc_size, base_offset + slot_idx * alloc_size);
                }
            }
        }
        return (page_offset, false);
    }

    (allocate_chunked_virtual_offset(state, alloc_size), false)
}

fn chunked_write_all_at(
    state: &ChunkedValueLogState,
    mut offset: usize,
    mut buffer: &[u8],
) -> io::Result<()> {
    let stall_trace_enabled = value_log_stall_trace_threshold_ns() > 0;
    while !buffer.is_empty() {
        let chunk_id = offset / state.chunk_size;
        let chunk_offset = offset % state.chunk_size;
        let chunk_len = (state.chunk_size - chunk_offset).min(buffer.len());
        let file = state.chunk_file(chunk_id, true)?;
        let start = stall_trace_enabled.then(Instant::now);
        write_all_at(file.as_ref(), &buffer[..chunk_len], chunk_offset as u64)?;
        if let Some(start) = start {
            maybe_log_value_log_stall(
                "chunked_write_all_at",
                start.elapsed().as_nanos() as u64,
                format!(
                    "chunk_id={} chunk_offset={} len={}",
                    chunk_id, chunk_offset, chunk_len
                ),
            );
        }
        buffer = &buffer[chunk_len..];
        offset = offset.saturating_add(chunk_len);
    }
    Ok(())
}

fn chunked_read_exact_at(
    state: &ChunkedValueLogState,
    mut offset: usize,
    mut buffer: &mut [u8],
) -> io::Result<()> {
    while !buffer.is_empty() {
        let chunk_id = offset / state.chunk_size;
        let chunk_offset = offset % state.chunk_size;
        let chunk_len = (state.chunk_size - chunk_offset).min(buffer.len());
        let file = state.chunk_file(chunk_id, false)?;
        read_exact_at(file.as_ref(), &mut buffer[..chunk_len], chunk_offset as u64)?;
        let (_, rest) = buffer.split_at_mut(chunk_len);
        buffer = rest;
        offset = offset.saturating_add(chunk_len);
    }
    Ok(())
}

impl ChunkedValueLogState {
    fn new(
        db_path: &Path,
        free_slots: Vec<PersistedFreeValueSlot>,
        chunk_size: usize,
    ) -> io::Result<Self> {
        let dir = overflow_chunk_dir(db_path);
        let chunk_size = normalize_chunk_size(chunk_size);
        write_chunk_marker(&dir, chunk_size)?;

        let next_virtual_offset = scan_chunked_virtual_len(&dir, chunk_size)?;
        Ok(Self {
            dir,
            chunk_size,
            offset_alloc: OffsetAlloc::new_with(next_virtual_offset),
            alloc_lock: Mutex::new(()),
            open_files: Mutex::new(fx_hash_map()),
            free_slots: Mutex::new(FreeSlotState::from_persisted(free_slots)),
            last_packed_alloc_size: AtomicUsize::new(0),
        })
    }

    fn chunk_file(&self, chunk_id: usize, create: bool) -> io::Result<Arc<std::fs::File>> {
        let state_id = self as *const Self as usize;
        if let Some(file) = cached_chunk_file(state_id, chunk_id) {
            return Ok(file);
        }

        {
            let open_files = self.open_files.lock().expect("chunked value log poisoned");
            if let Some(file) = open_files.get(&chunk_id) {
                let file = file.clone();
                cache_chunk_file(state_id, chunk_id, &file);
                return Ok(file);
            }
        }

        let file = open_chunk_file(&self.dir, chunk_id, create)?;
        let mut open_files = self.open_files.lock().expect("chunked value log poisoned");
        let file = open_files
            .entry(chunk_id)
            .or_insert_with(|| file.clone())
            .clone();
        cache_chunk_file(state_id, chunk_id, &file);
        Ok(file)
    }
}

fn cached_chunk_file(state_id: usize, chunk_id: usize) -> Option<Arc<std::fs::File>> {
    LAST_CHUNK_FILE.with(|cached| {
        cached
            .borrow()
            .as_ref()
            .filter(|cached| cached.state_id == state_id && cached.chunk_id == chunk_id)
            .map(|cached| cached.file.clone())
    })
}

fn cache_chunk_file(state_id: usize, chunk_id: usize, file: &Arc<std::fs::File>) {
    LAST_CHUNK_FILE.with(|cached| {
        *cached.borrow_mut() = Some(CachedChunkFile {
            state_id,
            chunk_id,
            file: file.clone(),
        });
    });
}

impl FreeSlotState {
    fn from_persisted(slots: Vec<PersistedFreeValueSlot>) -> Self {
        let mut state = Self::default();
        for slot in slots {
            let Ok(alloc_size) = usize::try_from(slot.alloc_size) else {
                continue;
            };
            let Ok(blob_pos) = usize::try_from(slot.blob_pos) else {
                continue;
            };
            if alloc_size == 0 {
                continue;
            }
            push_free_offset(&mut state, alloc_size, blob_pos);
        }
        state
    }
}

fn push_free_offset(free_slots: &mut FreeSlotState, alloc_size: usize, offset: usize) -> bool {
    let retired = free_slots
        .retired_offsets_by_size
        .entry(alloc_size)
        .or_insert_with(fx_hash_set);
    if !retired.insert(offset) {
        return false;
    }
    free_slots
        .offsets_by_size
        .entry(alloc_size)
        .or_default()
        .push(offset);
    true
}

fn take_free_offset(free_slots: &mut FreeSlotState, alloc_size: usize) -> Option<usize> {
    let offset = free_slots
        .offsets_by_size
        .get_mut(&alloc_size)
        .and_then(|offsets| offsets.pop())?;
    let mut remove_retired_entry = false;
    if let Some(retired) = free_slots.retired_offsets_by_size.get_mut(&alloc_size) {
        retired.remove(&offset);
        remove_retired_entry = retired.is_empty();
    }
    if remove_retired_entry {
        free_slots.retired_offsets_by_size.remove(&alloc_size);
    }
    Some(offset)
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
            .open(path)?;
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
        Self {
            backend: ValueLogBackend::Vfs(VfsValueLogState {
                vfs,
                free_slots: Mutex::new(FreeSlotState::from_persisted(free_slots)),
                last_packed_alloc_size: AtomicUsize::new(0),
            }),
        }
    }

    pub(crate) fn new_chunked(db_path: impl AsRef<Path>) -> io::Result<Self> {
        Self::new_chunked_with_free_slots(db_path, Vec::new())
    }

    pub(crate) fn new_chunked_with_free_slots(
        db_path: impl AsRef<Path>,
        free_slots: Vec<PersistedFreeValueSlot>,
    ) -> io::Result<Self> {
        Self::new_chunked_with_free_slots_and_chunk_size(
            db_path,
            free_slots,
            chunk_size_from_env().unwrap_or(DEFAULT_CHUNKED_VALUE_LOG_CHUNK_SIZE),
        )
    }

    fn new_chunked_with_free_slots_and_chunk_size(
        db_path: impl AsRef<Path>,
        free_slots: Vec<PersistedFreeValueSlot>,
        chunk_size: usize,
    ) -> io::Result<Self> {
        Ok(Self {
            backend: ValueLogBackend::Chunked(ChunkedValueLogState::new(
                db_path.as_ref(),
                free_slots,
                chunk_size,
            )?),
        })
    }

    pub(crate) fn new_durable_for_db_path(
        db_path: impl AsRef<Path>,
        vfs: Arc<dyn VfsImpl>,
    ) -> io::Result<Self> {
        Self::new_durable_for_db_path_with_free_slots(db_path, vfs, Vec::new(), true)
    }

    pub(crate) fn open_durable_for_db_path(
        db_path: impl AsRef<Path>,
        vfs: Arc<dyn VfsImpl>,
        free_slots: Vec<PersistedFreeValueSlot>,
    ) -> io::Result<Self> {
        Self::new_durable_for_db_path_with_free_slots(db_path, vfs, free_slots, false)
    }

    fn new_durable_for_db_path_with_free_slots(
        db_path: impl AsRef<Path>,
        vfs: Arc<dyn VfsImpl>,
        free_slots: Vec<PersistedFreeValueSlot>,
        allow_env_create: bool,
    ) -> io::Result<Self> {
        let db_path = db_path.as_ref();
        if let Some(chunk_size) = read_chunk_marker(db_path)? {
            return Self::new_chunked_with_free_slots_and_chunk_size(
                db_path, free_slots, chunk_size,
            );
        }
        if allow_env_create {
            if matches!(
                durable_backend_from_env(),
                Some(DurableValueLogCreateBackend::Vfs)
            ) {
                return Ok(Self::new_vfs_with_free_slots(vfs, free_slots));
            }
            return Self::new_chunked_with_free_slots_and_chunk_size(
                db_path,
                free_slots,
                chunk_size_from_env().unwrap_or(DEFAULT_CHUNKED_VALUE_LOG_CHUNK_SIZE),
            );
        }
        Ok(Self::new_vfs_with_free_slots(vfs, free_slots))
    }

    pub(crate) fn append_blob(&self, values: &[u8]) -> io::Result<u64> {
        Ok(self.append_blob_with_stats(values, false)?.0)
    }

    pub(crate) fn append_blob_with_stats(
        &self,
        values: &[u8],
        measure_stats: bool,
    ) -> io::Result<(u64, AppendValueStats)> {
        let total_start = measure_stats.then(std::time::Instant::now);
        match &self.backend {
            ValueLogBackend::File(state) => {
                let mut state = state.lock().expect("value log poisoned");
                let pos = state.len;
                let write_start = measure_stats.then(std::time::Instant::now);
                write_all_at(&state.file, values, pos)?;
                let write_ns = write_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
                state.len = state.len.saturating_add(values.len() as u64);
                Ok((
                    pos,
                    AppendValueStats {
                        total_ns: total_start.map_or(0, |start| start.elapsed().as_nanos() as u64),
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
                    state
                        .last_packed_alloc_size
                        .store(alloc_size, Ordering::Release);
                }
                let alloc_start = measure_stats.then(std::time::Instant::now);
                let (offset, reused_slot) = {
                    let mut free_slots = state
                        .free_slots
                        .lock()
                        .expect("value log free list poisoned");
                    allocate_vfs_blob_offset(state, &mut free_slots, alloc_size)
                };
                let alloc_ns = alloc_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
                let write_start = measure_stats.then(std::time::Instant::now);
                if !values.is_empty() {
                    state.vfs.write(offset, values);
                }
                let write_ns = write_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
                Ok((
                    offset as u64,
                    AppendValueStats {
                        total_ns: total_start.map_or(0, |start| start.elapsed().as_nanos() as u64),
                        alloc_ns,
                        write_ns,
                        reused_slot,
                        alloc_size,
                    },
                ))
            }
            ValueLogBackend::Chunked(state) => {
                let alloc_size = align_allocation_size(values.len());
                if alloc_size < DISK_PAGE_SIZE {
                    state
                        .last_packed_alloc_size
                        .store(alloc_size, Ordering::Release);
                }
                let alloc_start = measure_stats.then(std::time::Instant::now);
                let (offset, reused_slot) = {
                    let mut free_slots = state
                        .free_slots
                        .lock()
                        .expect("value log free list poisoned");
                    allocate_chunked_blob_offset(state, &mut free_slots, alloc_size)
                };
                let alloc_ns = alloc_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
                let write_start = measure_stats.then(std::time::Instant::now);
                if !values.is_empty() {
                    chunked_write_all_at(state, offset, values)?;
                }
                let write_ns = write_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
                Ok((
                    offset as u64,
                    AppendValueStats {
                        total_ns: total_start.map_or(0, |start| start.elapsed().as_nanos() as u64),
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
        measure_stats: bool,
    ) -> io::Result<(DurableValueRef, AppendValueStats)> {
        let (blob_pos, stats) = self.append_blob_with_stats(value, measure_stats)?;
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
            ValueLogBackend::Chunked(state) => {
                chunked_read_exact_at(state, start as usize, &mut out_buffer[..len])?;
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
            ValueLogBackend::Chunked(state) => {
                let files: Vec<_> = state
                    .open_files
                    .lock()
                    .expect("chunked value log poisoned")
                    .values()
                    .cloned()
                    .collect();
                for file in files {
                    file.sync_data()?;
                }
                Ok(())
            }
        }
    }

    pub(crate) fn requires_separate_flush(&self) -> bool {
        matches!(
            self.backend,
            ValueLogBackend::File(_) | ValueLogBackend::Chunked(_)
        )
    }

    pub(crate) fn prefill_recent_packed_slots(
        &self,
        low_watermark_bytes: usize,
        target_bytes: usize,
    ) -> io::Result<usize> {
        match &self.backend {
            ValueLogBackend::Vfs(state) => {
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
                    let free_slots = state
                        .free_slots
                        .lock()
                        .expect("value log free list poisoned");
                    free_slots
                        .offsets_by_size
                        .get(&alloc_size)
                        .map(|offsets| offsets.len())
                        .unwrap_or(0)
                };
                if current_free >= low_slots {
                    return Ok(0);
                }

                let needed_slots = target_slots.saturating_sub(current_free);
                let pages_to_alloc = needed_slots.div_ceil(slots_per_page);
                let zero_page = vec![0u8; DISK_PAGE_SIZE];
                let mut prepared_offsets =
                    Vec::with_capacity(pages_to_alloc.saturating_mul(slots_per_page));
                for _ in 0..pages_to_alloc {
                    let page_offset = state.vfs.alloc_offset(DISK_PAGE_SIZE);
                    state.vfs.write(page_offset, &zero_page);
                    for slot_idx in (0..slots_per_page).rev() {
                        prepared_offsets.push(page_offset + slot_idx * alloc_size);
                    }
                }

                let slots_added = prepared_offsets.len();
                let mut free_slots = state
                    .free_slots
                    .lock()
                    .expect("value log free list poisoned");
                for offset in prepared_offsets {
                    push_free_offset(&mut free_slots, alloc_size, offset);
                }
                Ok(slots_added)
            }
            ValueLogBackend::Chunked(state) => {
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
                    let free_slots = state
                        .free_slots
                        .lock()
                        .expect("value log free list poisoned");
                    free_slots
                        .offsets_by_size
                        .get(&alloc_size)
                        .map(|offsets| offsets.len())
                        .unwrap_or(0)
                };
                if current_free >= low_slots {
                    return Ok(0);
                }

                let needed_slots = target_slots.saturating_sub(current_free);
                let pages_to_alloc = needed_slots.div_ceil(slots_per_page);
                let prefill_page = vec![0u8; DISK_PAGE_SIZE];
                let mut prepared_offsets =
                    Vec::with_capacity(pages_to_alloc.saturating_mul(slots_per_page));
                for _ in 0..pages_to_alloc {
                    let page_offset = allocate_chunked_virtual_offset(state, DISK_PAGE_SIZE);
                    chunked_write_all_at(state, page_offset, &prefill_page)?;
                    for slot_idx in (0..slots_per_page).rev() {
                        prepared_offsets.push(page_offset + slot_idx * alloc_size);
                    }
                }

                let slots_added = prepared_offsets.len();
                let mut free_slots = state
                    .free_slots
                    .lock()
                    .expect("value log free list poisoned");
                for offset in prepared_offsets {
                    push_free_offset(&mut free_slots, alloc_size, offset);
                }
                Ok(slots_added)
            }
            ValueLogBackend::File(_) => Ok(0),
        }
    }

    pub(crate) fn persisted_free_slots(&self) -> Vec<PersistedFreeValueSlot> {
        match &self.backend {
            ValueLogBackend::Vfs(state) => {
                let free_slots = state
                    .free_slots
                    .lock()
                    .expect("value log free list poisoned");
                let mut slots = Vec::new();
                for (&alloc_size, offsets) in free_slots.offsets_by_size.iter() {
                    for &offset in offsets {
                        slots.push(PersistedFreeValueSlot {
                            blob_pos: offset as u64,
                            alloc_size: alloc_size as u64,
                        });
                    }
                }
                slots
            }
            ValueLogBackend::Chunked(state) => {
                let free_slots = state
                    .free_slots
                    .lock()
                    .expect("value log free list poisoned");
                let mut slots = Vec::new();
                for (&alloc_size, offsets) in free_slots.offsets_by_size.iter() {
                    for &offset in offsets {
                        slots.push(PersistedFreeValueSlot {
                            blob_pos: offset as u64,
                            alloc_size: alloc_size as u64,
                        });
                    }
                }
                slots
            }
            ValueLogBackend::File(_) => Vec::new(),
        }
    }

    pub(crate) fn retire_value_ref(&self, value_ref: DurableValueRef) {
        let alloc_size = align_allocation_size(value_ref.value_len as usize);
        match &self.backend {
            ValueLogBackend::Vfs(state) => {
                let mut free_slots = state
                    .free_slots
                    .lock()
                    .expect("value log free list poisoned");
                push_free_offset(&mut free_slots, alloc_size, value_ref.blob_pos as usize);
            }
            ValueLogBackend::Chunked(state) => {
                let mut free_slots = state
                    .free_slots
                    .lock()
                    .expect("value log free list poisoned");
                push_free_offset(&mut free_slots, alloc_size, value_ref.blob_pos as usize);
            }
            ValueLogBackend::File(_) => {}
        }
    }
}

fn value_log_stall_trace_threshold_ns() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RSB_BFTREE_STALL_TRACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|ms| ms.saturating_mul(1_000_000))
            .unwrap_or(0)
    })
}

fn maybe_log_value_log_stall(op: &str, total_ns: u64, detail: String) {
    let threshold = value_log_stall_trace_threshold_ns();
    if threshold == 0 || total_ns < threshold {
        return;
    }
    eprintln!(
        "bf-tree stall: value_log op={} total={:.1}ms {}",
        op,
        total_ns as f64 / 1_000_000.0,
        detail
    );
}

#[cfg(test)]
mod tests {
    use super::{
        align_allocation_size, packed_allocation_batch_pages, DurableValueRef,
        PersistedFreeValueSlot, ValueLog,
    };
    use crate::{
        fs::{MemoryVfs, StdVfs, VfsImpl},
        nodes::DISK_PAGE_SIZE,
    };
    use std::sync::{Arc, Mutex, OnceLock};

    fn env_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    struct TestEnvVarGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl TestEnvVarGuard {
        fn set_all(vars: &[(&'static str, Option<&str>)]) -> Self {
            let lock = env_lock().lock().unwrap();
            let mut saved = Vec::with_capacity(vars.len());
            for (key, value) in vars {
                saved.push((*key, std::env::var(key).ok()));
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
            Self { _lock: lock, saved }
        }
    }

    impl Drop for TestEnvVarGuard {
        fn drop(&mut self) {
            unsafe {
                for (key, old_value) in self.saved.iter().rev() {
                    if let Some(value) = old_value {
                        std::env::set_var(key, value);
                    } else {
                        std::env::remove_var(key);
                    }
                }
            }
        }
    }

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

        assert_eq!(align_allocation_size(2048), 2048);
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
        let alloc_size = align_allocation_size(first.value_len as usize);
        let expected_slots =
            packed_allocation_batch_pages(alloc_size) * (DISK_PAGE_SIZE / alloc_size) - 1;
        assert_eq!(free_slots.len(), expected_slots);
        assert!(free_slots.contains(&PersistedFreeValueSlot {
            blob_pos: first.blob_pos,
            alloc_size: alloc_size as u64,
        }));

        let restored = ValueLog::new_vfs_with_free_slots(vfs, free_slots);
        let third = restored.append_value(b"mnopqr").unwrap();
        assert_eq!(third.blob_pos, first.blob_pos);
    }

    #[test]
    fn vfs_value_log_duplicate_retire_is_idempotent() {
        let log = ValueLog::new_vfs(Arc::new(MemoryVfs::new()));

        let first = log.append_value(&vec![1u8; 2048]).unwrap();
        let second = log.append_value(&vec![2u8; 2048]).unwrap();
        assert_ne!(first.blob_pos, second.blob_pos);

        log.retire_value_ref(first);
        log.retire_value_ref(first);

        let third = log.append_value(&vec![3u8; 2048]).unwrap();
        let fourth = log.append_value(&vec![4u8; 2048]).unwrap();

        assert_eq!(third.blob_pos, first.blob_pos);
        assert_ne!(fourth.blob_pos, first.blob_pos);
        assert_ne!(fourth.blob_pos, third.blob_pos);
    }

    #[test]
    fn chunked_value_log_reuses_retired_slots() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");
        let log = ValueLog::new_chunked(&db_path).unwrap();

        let first = log.append_value(b"abcdef").unwrap();
        let second = log.append_value(b"ghijkl").unwrap();
        assert_ne!(first.blob_pos, second.blob_pos);

        log.retire_value_ref(first);
        let third = log.append_value(b"mnopqr").unwrap();
        assert_eq!(third.blob_pos, first.blob_pos);
    }

    #[test]
    fn chunked_value_log_restores_persisted_free_slots() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");
        let log = ValueLog::new_chunked(&db_path).unwrap();

        let first = log.append_value(&vec![1u8; 2048]).unwrap();
        let second = log.append_value(&vec![2u8; 2048]).unwrap();
        assert_eq!(second.blob_pos, first.blob_pos + 2048);

        log.retire_value_ref(first);
        let free_slots = log.persisted_free_slots();
        let restored = ValueLog::new_chunked_with_free_slots(&db_path, free_slots).unwrap();
        let third = restored.append_value(&vec![3u8; 2048]).unwrap();
        assert_eq!(third.blob_pos, first.blob_pos);
    }

    #[test]
    fn chunked_value_log_reads_across_chunk_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");
        let log = ValueLog::new_chunked_with_free_slots_and_chunk_size(
            &db_path,
            Vec::new(),
            DISK_PAGE_SIZE * 2,
        )
        .unwrap();

        let value = vec![7u8; DISK_PAGE_SIZE * 3];
        let value_ref = log.append_value(&value).unwrap();
        let mut out = vec![0u8; value.len()];
        let len = log.read_value_ref(value_ref, &mut out).unwrap();
        assert_eq!(len, value.len());
        assert_eq!(out, value);
    }

    #[test]
    fn open_durable_for_db_path_reopens_chunked_backend_from_marker() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");
        let value_ref = {
            let log = ValueLog::new_chunked_with_free_slots_and_chunk_size(
                &db_path,
                Vec::new(),
                DISK_PAGE_SIZE * 2,
            )
            .unwrap();
            log.append_value(b"hello chunked reopen").unwrap()
        };

        let reopened =
            ValueLog::open_durable_for_db_path(&db_path, Arc::new(MemoryVfs::new()), Vec::new())
                .unwrap();
        let mut out = vec![0u8; value_ref.value_len as usize];
        let len = reopened.read_value_ref(value_ref, &mut out).unwrap();
        assert_eq!(len, value_ref.value_len as usize);
        assert_eq!(&out, b"hello chunked reopen");
    }

    #[test]
    fn new_durable_for_db_path_defaults_to_chunked_backend() {
        let _env_guard = TestEnvVarGuard::set_all(&[
            ("BFTREE_OVERFLOW_BACKEND", None),
            ("RSB_BFTREE_OVERFLOW_BACKEND", None),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");

        let value_ref = {
            let log = ValueLog::new_durable_for_db_path(&db_path, Arc::new(StdVfs::open(&db_path)))
                .unwrap();
            let value_ref = log
                .append_value(b"default chunked durable value log")
                .unwrap();
            log.flush().unwrap();
            value_ref
        };

        let chunk_dir = db_path.with_extension("overflow");
        assert!(chunk_dir.join("FORMAT").exists());
        assert!(chunk_dir.exists());

        let reopened = ValueLog::open_durable_for_db_path(
            &db_path,
            Arc::new(StdVfs::open(&db_path)),
            Vec::new(),
        )
        .unwrap();
        let mut out = vec![0u8; value_ref.value_len as usize];
        let len = reopened.read_value_ref(value_ref, &mut out).unwrap();
        assert_eq!(len, value_ref.value_len as usize);
        assert_eq!(&out, b"default chunked durable value log");
    }

    #[test]
    fn new_durable_for_db_path_can_opt_into_vfs_backend() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");
        let _env_guard = TestEnvVarGuard::set_all(&[
            ("BFTREE_OVERFLOW_BACKEND", Some("vfs")),
            ("RSB_BFTREE_OVERFLOW_BACKEND", Some("vfs")),
        ]);

        let value_ref = {
            let log = ValueLog::new_durable_for_db_path(&db_path, Arc::new(StdVfs::open(&db_path)))
                .unwrap();
            let value_ref = log.append_value(b"vfs durable value log").unwrap();
            log.flush().unwrap();
            value_ref
        };

        let chunk_dir = db_path.with_extension("overflow");
        assert!(!chunk_dir.exists());

        let reopened = ValueLog::open_durable_for_db_path(
            &db_path,
            Arc::new(StdVfs::open(&db_path)),
            Vec::new(),
        )
        .unwrap();
        let mut out = vec![0u8; value_ref.value_len as usize];
        let len = reopened.read_value_ref(value_ref, &mut out).unwrap();
        assert_eq!(len, value_ref.value_len as usize);
        assert_eq!(&out, b"vfs durable value log");
    }

    #[test]
    fn open_durable_for_db_path_reopens_existing_vfs_backend_without_marker() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("bf_tree.db");

        let value_ref = {
            let log = ValueLog::new_vfs(Arc::new(StdVfs::open(&db_path)));
            let value_ref = log.append_value(b"legacy vfs durable value log").unwrap();
            log.flush().unwrap();
            value_ref
        };

        let chunk_dir = db_path.with_extension("overflow");
        assert!(!chunk_dir.exists());

        let reopened = ValueLog::open_durable_for_db_path(
            &db_path,
            Arc::new(StdVfs::open(&db_path)),
            Vec::new(),
        )
        .unwrap();
        let mut out = vec![0u8; value_ref.value_len as usize];
        let len = reopened.read_value_ref(value_ref, &mut out).unwrap();
        assert_eq!(len, value_ref.value_len as usize);
        assert_eq!(&out, b"legacy vfs durable value log");
    }
}
