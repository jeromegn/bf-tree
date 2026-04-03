// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::{alloc::Layout, collections::HashMap, sync::Mutex};

use crate::nodes::LeafNode;

use super::VfsImpl;

pub(crate) struct MemoryVfs {
    allocations: Mutex<HashMap<usize, Layout>>,
}

impl MemoryVfs {
    pub(crate) fn new() -> Self {
        Self {
            allocations: Mutex::new(HashMap::new()),
        }
    }
}

impl VfsImpl for MemoryVfs {
    fn open(_path: impl AsRef<std::path::Path>) -> Self
    where
        Self: Sized,
    {
        Self::new()
    }
    fn read(&self, offset: usize, buf: &mut [u8]) {
        let buf_to_read = unsafe { std::slice::from_raw_parts(offset as *const u8, buf.len()) };
        buf.copy_from_slice(buf_to_read);
    }

    fn write(&self, offset: usize, buf: &[u8]) {
        let buf_to_write = unsafe { std::slice::from_raw_parts_mut(offset as *mut u8, buf.len()) };
        buf_to_write.copy_from_slice(buf);
    }

    fn flush(&self) {
        // Noop
    }

    fn alloc_offset(&self, size: usize) -> usize {
        let size = size.max(1);
        let layout = Layout::from_size_align(size, std::mem::align_of::<LeafNode>()).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        self.allocations
            .lock()
            .expect("memory vfs poisoned")
            .insert(ptr as usize, layout);
        ptr as usize
    }

    fn dealloc_offset(&self, offset: usize) {
        let layout = self
            .allocations
            .lock()
            .expect("memory vfs poisoned")
            .remove(&offset)
            .expect("memory vfs dealloc unknown offset");
        unsafe {
            std::alloc::dealloc(offset as *mut u8, layout);
        }
    }
}
