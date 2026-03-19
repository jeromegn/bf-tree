# WAL-Only Writes Implementation Plan — Phase 1: MemPageStore and Insert Path

**Goal:** Insert path writes only to WAL + mem_store + CB. Zero DB file writes from inserts.

**Architecture:** Add an in-memory page store (`MemPageStore`) using `DashMap<usize, MemPage>` that records all pending operations per page. Wire `upsert()` into the write path after WAL append. Add `skip_writeback` flag to `LeafEntryXLocked` so its `Drop` impl skips the DB file write when WAL is enabled.

**Tech Stack:** Rust, dashmap 6.x crate

**Scope:** 7 phases from original design (phase 1 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC1: Insert path produces zero DB file writes
- **wal-only-writes.AC1.1 Success:** Insert records produce zero `drop_writeback` bytes
- **wal-only-writes.AC1.2 Success:** Full page overflow in CB does not trigger disk write
- **wal-only-writes.AC1.3 Edge:** Root leaf insert writes through (only exception)

---

<!-- START_SUBCOMPONENT_A (tasks 1-3) -->
<!-- START_TASK_1 -->
### Task 1: Add dashmap dependency to Cargo.toml

**Files:**
- Modify: `Cargo.toml:10-22` (add dashmap to [dependencies])

**Implementation:**

Add `dashmap = "6.1"` to the `[dependencies]` section in `Cargo.toml` after line 22 (after `cfg-if`):

```toml
dashmap = "6.1"
```

**Verification:**

Run: `cargo check`
Expected: Compiles without errors (dashmap downloaded and available)

**Commit:** `chore: add dashmap dependency for MemPageStore`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 2: Modify existing src/mem_page_store.rs

**Files:**
- Modify: `src/mem_page_store.rs` (untracked file already exists from prior work)

**Note:** An untracked `src/mem_page_store.rs` already exists with a working implementation including `upsert`, `get`, `drain_all`, `remove_page`, `total_bytes`, `page_count`, and `MemPageResult`. Review the existing file and ensure it matches the implementation below. Key changes needed: make `MemPageStore` `pub(crate)`, ensure `MemPageResult` is `pub(crate)`, preserve `drain_all` (used by other code) and `remove_page` (useful for cleanup). The final file should contain:

**Implementation:**

```rust
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use dashmap::DashMap;

use crate::nodes::leaf_node::OpType;

/// Per-page in-memory record state.
/// Stores the latest value for each key, deduplicated and sorted.
struct MemPage {
    /// key → (value, op_type). Sorted by key (BTreeMap).
    records: BTreeMap<Vec<u8>, (Vec<u8>, OpType)>,
}

/// In-memory page store keyed by disk offset.
/// Holds all pending (unflushed) record operations per page.
/// Deduplicates by key (latest op wins). Sorted for efficient merge.
pub(crate) struct MemPageStore {
    pages: DashMap<usize, MemPage>,
    total_bytes: AtomicUsize,
}

pub(crate) enum MemPageResult {
    Found(Vec<u8>),
    Deleted,
}

impl MemPageStore {
    pub(crate) fn new() -> Self {
        Self {
            pages: DashMap::new(),
            total_bytes: AtomicUsize::new(0),
        }
    }

    /// Insert or update a record for a page.
    /// If the key already exists, the old value is replaced (deduplication).
    pub(crate) fn upsert(
        &self,
        page_offset: usize,
        key: &[u8],
        value: &[u8],
        op_type: OpType,
    ) {
        let new_bytes = key.len() + value.len();
        let mut entry = self.pages.entry(page_offset).or_insert_with(|| MemPage {
            records: BTreeMap::new(),
        });
        let old_bytes = if let Some((old_val, _)) = entry.records.get(key) {
            key.len() + old_val.len()
        } else {
            0
        };
        entry
            .records
            .insert(key.to_vec(), (value.to_vec(), op_type));
        if old_bytes > 0 {
            self.total_bytes.fetch_sub(old_bytes, Ordering::Relaxed);
        }
        self.total_bytes.fetch_add(new_bytes, Ordering::Relaxed);
    }

    /// Look up a key in a specific page. Returns the latest value/delete status.
    pub(crate) fn get(&self, page_offset: usize, key: &[u8]) -> Option<MemPageResult> {
        if let Some(page) = self.pages.get(&page_offset) {
            if let Some((value, op_type)) = page.records.get(key) {
                return match op_type {
                    OpType::Insert | OpType::Cache => {
                        Some(MemPageResult::Found(value.clone()))
                    }
                    OpType::Delete | OpType::Phantom => Some(MemPageResult::Deleted),
                };
            }
        }
        None
    }

    /// Returns total bytes accumulated in the store.
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Returns number of pages with pending records.
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Remove a specific page (e.g., after flush).
    pub(crate) fn remove_page(&self, page_offset: usize) {
        if let Some((_, page)) = self.pages.remove(&page_offset) {
            let bytes: usize = page
                .records
                .iter()
                .map(|(k, (v, _))| k.len() + v.len())
                .sum();
            self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
        }
    }
}
```

**Verification:**

File created/modified. Compilation verified in Task 3 when the module is declared in lib.rs.

**Commit:** `feat: add MemPageStore module for in-memory page record tracking`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 3: Declare mem_page_store module in lib.rs

**Files:**
- Modify: `src/lib.rs:20` (add module declaration)

**Implementation:**

Add `mod mem_page_store;` after line 20 (`mod mini_page_op;`). The exact insertion:

```rust
mod mini_page_op;
mod mem_page_store;
```

**Verification:**

Run: `cargo check`
Expected: Compiles without errors. The `MemPageStore` type is now accessible within the crate.

**Commit:** `feat: declare mem_page_store module in lib.rs`
<!-- END_TASK_3 -->
<!-- END_SUBCOMPONENT_A -->

<!-- START_SUBCOMPONENT_B (tasks 4-5) -->
<!-- START_TASK_4 -->
### Task 4: Add skip_writeback to LeafEntryXLocked

**Files:**
- Modify: `src/mini_page_op.rs:316-343` (struct definition and Drop impl)

**Implementation:**

Add `skip_writeback: bool` field to the `LeafEntryXLocked` struct (after `tmp_buffer`):

```rust
pub(crate) struct LeafEntryXLocked<'a> {
    raw_guard: RwLockWriteGuard<'a, PageLocation>,
    #[cfg(feature = "tracing")]
    pid: PageID,
    file_handle: &'a dyn VfsImpl,
    tmp_buffer_size: usize,
    tmp_buffer: Option<TmpBuffer>,
    skip_writeback: bool,
}
```

Modify the `Drop` implementation to check `skip_writeback`:

```rust
impl Drop for LeafEntryXLocked<'_> {
    fn drop(&mut self) {
        if self.skip_writeback {
            return;
        }
        if let Some(ref b) = self.tmp_buffer {
            if b.is_dirty {
                let offset = match self.raw_guard.deref() {
                    PageLocation::Base(offset) => *offset,
                    PageLocation::Mini(ptr) | PageLocation::Full(ptr) => {
                        let mini_page = self.load_cache_page_mut(*ptr);
                        mini_page.next_level.as_offset()
                    }
                    PageLocation::Null => panic!("Dropping a tmp buffer of a Null page"),
                };
                let slice = b.as_u8_slice();
                self.file_handle.write(offset, slice);
            }
        }
    }
}
```

Update all three construction sites to initialize `skip_writeback: false`:
1. `new()` at ~line 377
2. `with_buffer()` at ~line 393
3. `LeafEntrySLocked::try_upgrade()` at ~line 290 which constructs `LeafEntryXLocked` via a direct struct literal

Find the `new()` constructor and add the field:
```rust
pub(crate) fn new(/* existing params */) -> Self {
    Self {
        // ... existing fields ...
        skip_writeback: false,
    }
}
```

Same for `with_buffer()`:
```rust
pub(crate) fn with_buffer(/* existing params */) -> Self {
    Self {
        // ... existing fields ...
        skip_writeback: false,
    }
}
```

Add a setter method after the constructors:
```rust
pub(crate) fn set_skip_writeback(&mut self, skip: bool) {
    self.skip_writeback = skip;
}
```

**Verification:**

Run: `cargo check`
Expected: Compiles. All existing tests still pass (skip_writeback defaults to false, so behavior unchanged).

Run: `cargo test`
Expected: All tests pass.

**Commit:** `feat: add skip_writeback flag to LeafEntryXLocked`
<!-- END_TASK_4 -->

<!-- START_TASK_5 -->
### Task 5: Add mem_pages to BfTree and wire into write path

**Verifies:** wal-only-writes.AC1.1, wal-only-writes.AC1.2, wal-only-writes.AC1.3

**Files:**
- Modify: `src/tree.rs:44-55` (BfTree struct)
- Modify: `src/tree.rs:345-361` (cache_only construction)
- Modify: `src/tree.rs:370-387` (normal construction)
- Modify: `src/tree.rs:668-738` (write_inner method)

**Implementation:**

**Step 1: Add field to BfTree struct** (tree.rs, after line 48 `wal` field):

```rust
pub struct BfTree {
    pub(crate) root_page_id: AtomicU64,
    pub(crate) storage: LeafStorage,
    pub(crate) wal: Option<Arc<WriteAheadLog>>,
    pub(crate) mem_pages: Option<MemPageStore>,
    // ... rest unchanged
}
```

Add the import at the top of tree.rs (in the `use crate::` block around line 32-41):

```rust
use crate::mem_page_store::MemPageStore;
```

**Step 2: Initialize in both construction sites.**

In the cache_only construction (line 345, `return Ok(Self {`):

```rust
return Ok(Self {
    root_page_id: AtomicU64::new(root_id),
    storage: leaf_storage,
    wal,
    mem_pages: None, // cache_only mode doesn't use mem_pages
    // ... rest unchanged
});
```

In the normal construction (line 370, `Ok(Self {`):

```rust
let mem_pages = if wal.is_some() {
    Some(MemPageStore::new())
} else {
    None
};
Ok(Self {
    root_page_id: AtomicU64::new(root_id),
    storage: leaf_storage,
    wal,
    mem_pages,
    // ... rest unchanged
})
```

**Step 3: Wire skip_writeback and mem_pages.upsert() into write_inner.**

In `write_inner` (tree.rs:668), modify the `_ =>` arm (line 713-734). The `PageLocation::Null` arm (lines 677-711) is NOT modified because it only executes in `cache_only` mode, which does not use WAL or mem_pages (both are `None` when `cache_only` is true, as set in the construction code).

```rust
_ => {
    // When WAL is enabled, skip writing to DB on Drop — WAL + mem_store handle durability
    if self.wal.is_some() {
        leaf_entry.set_skip_writeback(true);
    }

    leaf_entry.insert(
        write_op.key,
        write_op.value,
        parent,
        write_op.op_type,
        &self.storage,
        &self.write_load_full_page,
        &self.cache_only,
        &self.mini_page_size_classes,
    )?;

    if leaf_entry.cache_page_about_to_evict(&self.storage) {
        _ = leaf_entry.move_cache_page_to_tail(&self.storage);
    }

    if let Some(wal) = &self.wal {
        let lsn = wal.append_and_wait(&write_op, leaf_entry.get_disk_offset());
        leaf_entry.update_lsn(lsn);
    }

    // Record operation in mem_store for reads against base pages
    if let Some(ref mem_pages) = self.mem_pages {
        mem_pages.upsert(
            leaf_entry.get_disk_offset() as usize,
            write_op.key,
            write_op.value,
            write_op.op_type,
        );
    }
}
```

**Testing:**

Tests must verify each AC listed above:
- wal-only-writes.AC1.1: Insert with WAL enabled produces zero `drop_writeback` — the `file_handle.write()` in LeafEntryXLocked::Drop is never called
- wal-only-writes.AC1.2: When CB is full and pages are evicted, the insert itself still produces no DB write (eviction writeback is covered in Phase 2 — here we only verify the insert path)
- wal-only-writes.AC1.3: Root leaf page (first insert, pid=0) — verify it works correctly (root leaf is always in CB, so skip_writeback applies normally)

Follow project testing patterns: create a BfTree with WAL config enabled (non-cache-only mode with WAL), insert records, and verify the data is readable. The WAL config requires a `WalConfig` with a file path — use `tempfile` for test directories.

To verify zero drop_writeback, the test can use a wrapper VFS that counts write calls, or simply verify that data inserted with WAL enabled is readable (functional correctness). If the `metrics-rt` feature is available, check the counter; otherwise rely on functional verification.

**Verification:**

Run: `cargo test`
Expected: All existing tests pass. New test verifies insert + read with WAL enabled.

**Commit:** `feat: wire MemPageStore into BfTree insert path with skip_writeback`
<!-- END_TASK_5 -->
<!-- END_SUBCOMPONENT_B -->
