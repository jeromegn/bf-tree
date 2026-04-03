// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::{
    fs::{File, OpenOptions},
    io,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, OnceLock,
    },
    time::Instant,
};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

use crate::counter;

use super::{OffsetAlloc, VfsImpl};

pub(crate) struct StdVfs {
    file: File,
    offset_alloc: OffsetAlloc,
    reserved_len: AtomicUsize,
    reserve_lock: Mutex<()>,
    _path: PathBuf,
}

impl VfsImpl for StdVfs {
    fn alloc_offset(&self, size: usize) -> usize {
        let offset = self.offset_alloc.alloc(size);
        self.ensure_capacity(offset.saturating_add(size));
        offset
    }

    fn open(path: impl AsRef<std::path::Path>) -> Self
    where
        Self: Sized,
    {
        let path = path.as_ref().to_path_buf();
        let parent = path.parent().unwrap();
        _ = std::fs::create_dir_all(parent);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        let offset = file.metadata().unwrap().len();
        Self {
            file,
            offset_alloc: OffsetAlloc::new_with(offset as usize),
            reserved_len: AtomicUsize::new(offset as usize),
            reserve_lock: Mutex::new(()),
            _path: path.to_path_buf(),
        }
    }

    fn dealloc_offset(&self, offset: usize) {
        self.offset_alloc.dealloc_offset(offset)
    }

    #[cfg(unix)]
    fn read(&self, offset: usize, buf: &mut [u8]) {
        counter!(IOReadRequest);
        let threshold = vfs_stall_trace_threshold_ns();
        if threshold == 0 {
            self.file.read_at(buf, offset as u64).unwrap();
            return;
        }

        let start = Instant::now();
        self.file.read_at(buf, offset as u64).unwrap();
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "read_at",
            start.elapsed().as_nanos() as u64,
            format!("offset={} len={}", offset, buf.len()),
        );
    }

    #[cfg(windows)]
    fn read(&self, offset: usize, buf: &mut [u8]) {
        counter!(IOReadRequest);
        self.file.seek_read(buf, offset as u64).unwrap();
    }

    fn flush(&self) {
        let threshold = vfs_stall_trace_threshold_ns();
        if threshold == 0 {
            self.file.sync_all().unwrap();
            return;
        }

        let start = Instant::now();
        self.file.sync_all().unwrap();
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "sync_all",
            start.elapsed().as_nanos() as u64,
            String::new(),
        );
    }

    fn truncate(&self, len: usize) {
        let threshold = vfs_stall_trace_threshold_ns();
        if threshold == 0 {
            self.file.set_len(len as u64).unwrap();
            return;
        }

        let start = Instant::now();
        self.file.set_len(len as u64).unwrap();
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "truncate",
            start.elapsed().as_nanos() as u64,
            format!("len={}", len),
        );
    }

    fn reserve_bytes(&self, additional_len: usize) {
        if additional_len == 0 {
            return;
        }
        let required_len = self
            .offset_alloc
            .next_available_offset()
            .saturating_add(additional_len);
        self.ensure_capacity(required_len);
    }

    #[cfg(unix)]
    fn write(&self, offset: usize, buf: &[u8]) {
        counter!(IOWriteRequest);
        let threshold = vfs_stall_trace_threshold_ns();
        if threshold == 0 {
            self.file.write_at(buf, offset as u64).unwrap();
            return;
        }

        let start = Instant::now();
        self.file.write_at(buf, offset as u64).unwrap();
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "write_at",
            start.elapsed().as_nanos() as u64,
            format!("offset={} len={}", offset, buf.len()),
        );
    }

    #[cfg(windows)]
    fn write(&self, offset: usize, buf: &[u8]) {
        counter!(IOWriteRequest);
        self.file.seek_write(buf, offset as u64).unwrap();
    }
}

impl StdVfs {
    const PREALLOC_CHUNK_SIZE: usize = 64 * 1024 * 1024;

    fn ensure_capacity(&self, required_len: usize) {
        let threshold = vfs_stall_trace_threshold_ns();
        if threshold == 0 {
            self.ensure_capacity_without_timing(required_len);
            return;
        }

        let total_start = Instant::now();
        if required_len <= self.reserved_len.load(Ordering::Acquire) {
            return;
        }

        let _guard = self.reserve_lock.lock().unwrap();
        let reserved_len = self.reserved_len.load(Ordering::Acquire);
        if required_len <= reserved_len {
            return;
        }

        let target_len = required_len
            .max(reserved_len.saturating_add(Self::PREALLOC_CHUNK_SIZE))
            .next_multiple_of(Self::PREALLOC_CHUNK_SIZE);
        #[cfg(target_vendor = "apple")]
        if !apple_physical_preallocation_enabled() {
            let set_len_start = Instant::now();
            self.file.set_len(target_len as u64).unwrap();
            maybe_log_vfs_stall_with_threshold(
                threshold,
                "set_len_logical",
                set_len_start.elapsed().as_nanos() as u64,
                format!(
                    "reserved_len={} required_len={} target_len={}",
                    reserved_len, required_len, target_len
                ),
            );
            self.reserved_len.store(target_len, Ordering::Release);
            maybe_log_vfs_stall_with_threshold(
                threshold,
                "ensure_capacity_logical",
                total_start.elapsed().as_nanos() as u64,
                format!(
                    "reserved_len={} required_len={} target_len={}",
                    reserved_len, required_len, target_len
                ),
            );
            return;
        }
        let prealloc_start = Instant::now();
        let _ = preallocate_physical_space(&self.file, target_len.saturating_sub(reserved_len));
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "preallocate_physical_space",
            prealloc_start.elapsed().as_nanos() as u64,
            format!(
                "reserved_len={} required_len={} target_len={}",
                reserved_len, required_len, target_len
            ),
        );
        let set_len_start = Instant::now();
        self.file.set_len(target_len as u64).unwrap();
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "set_len",
            set_len_start.elapsed().as_nanos() as u64,
            format!(
                "reserved_len={} required_len={} target_len={}",
                reserved_len, required_len, target_len
            ),
        );
        self.reserved_len.store(target_len, Ordering::Release);
        maybe_log_vfs_stall_with_threshold(
            threshold,
            "ensure_capacity",
            total_start.elapsed().as_nanos() as u64,
            format!(
                "reserved_len={} required_len={} target_len={}",
                reserved_len, required_len, target_len
            ),
        );
    }
}

impl StdVfs {
    fn ensure_capacity_without_timing(&self, required_len: usize) {
        if required_len <= self.reserved_len.load(Ordering::Acquire) {
            return;
        }

        let _guard = self.reserve_lock.lock().unwrap();
        let reserved_len = self.reserved_len.load(Ordering::Acquire);
        if required_len <= reserved_len {
            return;
        }

        let target_len = required_len
            .max(reserved_len.saturating_add(Self::PREALLOC_CHUNK_SIZE))
            .next_multiple_of(Self::PREALLOC_CHUNK_SIZE);
        #[cfg(target_vendor = "apple")]
        if !apple_physical_preallocation_enabled() {
            self.file.set_len(target_len as u64).unwrap();
            self.reserved_len.store(target_len, Ordering::Release);
            return;
        }

        let _ = preallocate_physical_space(&self.file, target_len.saturating_sub(reserved_len));
        self.file.set_len(target_len as u64).unwrap();
        self.reserved_len.store(target_len, Ordering::Release);
    }
}

fn vfs_stall_trace_threshold_ns() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RSB_BFTREE_STALL_TRACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|ms| ms.saturating_mul(1_000_000))
            .unwrap_or(0)
    })
}

#[cfg(target_vendor = "apple")]
fn apple_physical_preallocation_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BFTREE_APPLE_PREALLOCATE_PHYSICAL_SPACE")
            .ok()
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false)
    })
}

fn maybe_log_vfs_stall(op: &str, total_ns: u64, detail: String) {
    maybe_log_vfs_stall_with_threshold(vfs_stall_trace_threshold_ns(), op, total_ns, detail);
}

#[cfg(test)]
mod tests {
    use super::StdVfs;
    use crate::fs::VfsImpl;

    #[test]
    fn std_vfs_read_write_round_trip_and_reopen_advances_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("std_vfs_round_trip.db");

        let first_offset = {
            let vfs = StdVfs::open(&path);
            let offset = vfs.alloc_offset(8);
            vfs.write(offset, b"payload!");
            vfs.flush();
            offset
        };

        let reopened = StdVfs::open(&path);
        let mut out = [0u8; 8];
        reopened.read(first_offset, &mut out);
        assert_eq!(&out, b"payload!");

        let second_offset = reopened.alloc_offset(8);
        assert!(
            second_offset >= first_offset + 8,
            "reopened allocator should continue after existing file contents"
        );
    }

    #[test]
    fn std_vfs_reserve_bytes_grows_file_capacity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("std_vfs_reserve.db");
        let vfs = StdVfs::open(&path);

        vfs.reserve_bytes(1);

        let file_len = std::fs::metadata(&path).unwrap().len() as usize;
        assert!(
            file_len >= 1,
            "reserve_bytes should ensure backing file capacity"
        );
    }
}

fn maybe_log_vfs_stall_with_threshold(threshold: u64, op: &str, total_ns: u64, detail: String) {
    if threshold == 0 || total_ns < threshold {
        return;
    }
    if detail.is_empty() {
        eprintln!(
            "bf-tree stall: std_vfs op={} total={:.1}ms",
            op,
            total_ns as f64 / 1_000_000.0
        );
    } else {
        eprintln!(
            "bf-tree stall: std_vfs op={} total={:.1}ms {}",
            op,
            total_ns as f64 / 1_000_000.0,
            detail
        );
    }
}

#[cfg(target_vendor = "apple")]
fn preallocate_physical_space(file: &File, additional_len: usize) -> io::Result<()> {
    use std::os::fd::AsRawFd;

    if additional_len == 0 || !apple_physical_preallocation_enabled() {
        return Ok(());
    }

    let fd = file.as_raw_fd();
    let mut store = libc::fstore_t {
        fst_flags: libc::F_ALLOCATECONTIG,
        fst_posmode: libc::F_PEOFPOSMODE,
        fst_offset: 0,
        fst_length: additional_len as libc::off_t,
        fst_bytesalloc: 0,
    };

    let ret = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &store) };
    if ret == -1 {
        store.fst_flags = libc::F_ALLOCATEALL;
        let fallback = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &store) };
        if fallback == -1 {
            return Err(io::Error::last_os_error());
        }
    }

    Ok(())
}

#[cfg(not(target_vendor = "apple"))]
fn preallocate_physical_space(_file: &File, _additional_len: usize) -> io::Result<()> {
    Ok(())
}
