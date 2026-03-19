# WAL-Only Writes Implementation Plan — Phase 4: Background Flush

**Goal:** Periodic background flush materializes mem_store records into DB pages.

**Architecture:** Add `oldest_lsn` and `pid` tracking per MemPage. Add `select_oldest(max_pages)` to identify pages with the oldest pending records (without removing them). Add `flush_mem_pages()` to BfTree that selects oldest pages, acquires write locks, takes records from mem_store, merges into base pages, writes back, then removes from mem_store. This two-phase approach prevents stale reads during the flush window. Uses existing VFS read/write (individual pread/pwrite per page — background flush runs in a separate thread, so individual writes don't block the insert hot path; batch I/O via preadv/pwritev is a future optimization). Flush holds the page table write lock during merge to serialize with concurrent inserts and reads.

**Tech Stack:** Rust

**Scope:** 7 phases from original design (phase 4 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC4: Background flush materializes ops into DB pages
- **wal-only-writes.AC4.1 Success:** Flushed page on disk contains all merged records
- **wal-only-writes.AC4.3 Success:** Flush processes bounded batch, not entire mem_store
- **wal-only-writes.AC4.4 Success:** Flush selects oldest-LSN pages first

---

<!-- START_SUBCOMPONENT_A (tasks 1-2) -->
<!-- START_TASK_1 -->
### Task 1: Add LSN and PageID tracking to MemPageStore, add select_oldest and take_page

**Files:**
- Modify: `src/mem_page_store.rs` (add fields to MemPage, modify upsert, add select_oldest and take_page)

**Implementation:**

**Step 1: Add fields to MemPage:**

```rust
struct MemPage {
    /// key → (value, op_type). Sorted by key (BTreeMap).
    records: BTreeMap<Vec<u8>, (Vec<u8>, OpType)>,
    /// LSN of the first record added to this page (oldest unflushed record)
    oldest_lsn: u64,
    /// PageID (as_id() value, without ID_MASK) for this page, used by flush to acquire write lock
    pid_id: u64,
}
```

**Step 2: Modify `upsert` signature to accept `lsn` and `pid`:**

```rust
pub(crate) fn upsert(
    &self,
    page_offset: usize,
    key: &[u8],
    value: &[u8],
    op_type: OpType,
    lsn: u64,
    pid_id: u64,
) {
    let new_bytes = key.len() + value.len();
    let mut entry = self.pages.entry(page_offset).or_insert_with(|| MemPage {
        records: BTreeMap::new(),
        oldest_lsn: lsn,
        pid_id,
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
```

Note: `oldest_lsn` is set when the MemPage is first created (or_insert_with). Subsequent upserts to the same page don't update it — the first record's LSN is the oldest.

**Step 3: Add `select_oldest` and `take_page` methods (two-phase flush):**

The flush uses a two-phase approach to prevent stale reads:
1. `select_oldest()` identifies which pages to flush (returns metadata only, does NOT remove)
2. For each page, flush acquires the page table write lock, calls `take_page()` to atomically remove records, merges, and writes to disk
3. Since `take_page()` runs while the page table write lock is held, no concurrent read can see missing data

```rust
/// Select the `max_pages` pages with the oldest LSNs.
/// Returns Vec of (page_offset, pid_id, oldest_lsn) sorted by oldest_lsn.
/// Does NOT remove pages from the store — use take_page() after acquiring locks.
pub(crate) fn select_oldest(
    &self,
    max_pages: usize,
) -> Vec<(usize, u64, u64)> {
    let mut candidates: Vec<(usize, u64, u64)> = self
        .pages
        .iter()
        .map(|entry| (*entry.key(), entry.value().pid_id, entry.value().oldest_lsn))
        .collect();

    candidates.sort_by_key(|&(_, _, lsn)| lsn);
    candidates.truncate(max_pages);
    candidates
}

/// Atomically take a page's records from the store.
/// Call this while holding the page table write lock to prevent stale reads.
/// Returns None if the page was already taken by another flush or removed.
pub(crate) fn take_page(
    &self,
    page_offset: usize,
) -> Option<Vec<(Vec<u8>, Vec<u8>, OpType)>> {
    if let Some((_, page)) = self.pages.remove(&page_offset) {
        let bytes: usize = page
            .records
            .iter()
            .map(|(k, (v, _))| k.len() + v.len())
            .sum();
        self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);

        let records: Vec<(Vec<u8>, Vec<u8>, OpType)> = page
            .records
            .into_iter()
            .map(|(k, (v, op))| (k, v, op))
            .collect();
        Some(records)
    } else {
        None
    }
}
```

**Step 4: Add `min_oldest_lsn` method** (needed for Phase 6 WAL checkpoint):

```rust
/// Returns the minimum oldest_lsn across all pages.
/// Returns None if the store is empty.
pub(crate) fn min_oldest_lsn(&self) -> Option<u64> {
    self.pages
        .iter()
        .map(|entry| entry.value().oldest_lsn)
        .min()
}
```

**Verification:**

Run: `cargo check`
Expected: Compiles. The `upsert` call site in write_inner will need updating (Task 2).

**Commit:** `feat: add LSN/PageID tracking, select_oldest, and take_page to MemPageStore`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 2: Update write_inner to pass lsn and pid to upsert

**Files:**
- Modify: `src/tree.rs:668-738` (write_inner method)

**Implementation:**

In write_inner, the current code (after Phase 1) has separate blocks for WAL append and mem_pages.upsert. Combine them since `lsn` comes from the WAL append:

Change the WAL + mem_pages block (around lines 730-738) from:

```rust
if let Some(wal) = &self.wal {
    let lsn = wal.append_and_wait(&write_op, leaf_entry.get_disk_offset());
    leaf_entry.update_lsn(lsn);
}
if let Some(ref mem_pages) = self.mem_pages {
    mem_pages.upsert(
        leaf_entry.get_disk_offset() as usize,
        write_op.key,
        write_op.value,
        write_op.op_type,
    );
}
```

To:

```rust
if let Some(wal) = &self.wal {
    let disk_offset = leaf_entry.get_disk_offset();
    let lsn = wal.append_and_wait(&write_op, disk_offset);
    leaf_entry.update_lsn(lsn);
    if let Some(ref mem_pages) = self.mem_pages {
        mem_pages.upsert(
            disk_offset as usize,
            write_op.key,
            write_op.value,
            write_op.op_type,
            lsn,
            pid.as_id(),
        );
    }
}
```

**Verification:**

Run: `cargo test`
Expected: All tests pass.

**Commit:** `feat: pass LSN and PageID to MemPageStore upsert`
<!-- END_TASK_2 -->
<!-- END_SUBCOMPONENT_A -->

<!-- START_SUBCOMPONENT_B (tasks 3-4) -->
<!-- START_TASK_3 -->
### Task 3: Add flush_mem_pages method to BfTree

**Verifies:** wal-only-writes.AC4.1, wal-only-writes.AC4.3, wal-only-writes.AC4.4

**Files:**
- Modify: `src/tree.rs` (add flush_mem_pages method to BfTree impl)
- Modify: `src/mini_page_op.rs` (add load_base_page_mut_for_flush helper if needed)

**Implementation:**

Add a public method `flush_mem_pages` to BfTree:

```rust
/// Flush the oldest pages from mem_store to disk.
/// Returns the number of pages flushed and the oldest_lsn of the last page flushed.
///
/// Two-phase process to prevent stale reads:
/// 1. select_oldest() identifies candidate pages (does NOT remove from mem_store)
/// 2. For each page: acquire write lock → take_page() → merge → write → release
///
/// Since take_page() runs under the page table write lock, concurrent reads
/// on that page are blocked. When the lock is released, the disk has the merged data.
/// No window exists where reads could miss data.
pub fn flush_mem_pages(&self, max_pages: usize) -> (usize, u64) {
    let mem_pages = match &self.mem_pages {
        Some(mp) => mp,
        None => return (0, 0),
    };

    // Phase 1: Select candidates (read-only, no removal)
    let candidates = mem_pages.select_oldest(max_pages);
    if candidates.is_empty() {
        return (0, 0);
    }

    let mut flushed_count = 0;
    let mut max_lsn: u64 = 0;

    // Phase 2: For each candidate, lock → take → merge → write
    for (page_offset, pid_id, oldest_lsn) in candidates {
        let pid = PageID::from_id(pid_id);
        let mut leaf_entry = self.mapping_table().get_mut(&pid);
        // skip_writeback = false (default): we WANT the flush to write to disk

        // Atomically take records from mem_store while holding write lock.
        // This prevents stale reads: no concurrent read can see the page
        // while we hold the write lock, so removing from mem_store is safe.
        let records = match mem_pages.take_page(page_offset) {
            Some(r) => r,
            None => continue, // Already taken by concurrent flush or removed
        };

        let base_ref = leaf_entry.load_base_page_mut();

        for (key, value, op_type) in &records {
            let ok = base_ref.insert(key, value, *op_type, self.config.max_fence_len);
            if !ok {
                // Page overflow — Phase 5 handles splits.
                // For now, records that don't fit are skipped.
                // Phase 5 will add split logic to handle this.
                break;
            }
        }

        max_lsn = max_lsn.max(oldest_lsn);

        // leaf_entry is dropped here — tmp_buffer is dirty, so Drop writes to disk
        flushed_count += 1;
    }

    (flushed_count, max_lsn)
}
```

**Key design decisions:**

1. **Two-phase flush prevents stale reads:** `select_oldest()` identifies candidates without removing them. Records are only removed from mem_store (`take_page()`) while the page table write lock is held. This means reads are blocked during the brief take+merge+write window, and when the lock is released, the disk has the merged data.

2. **Write lock per page:** `get_mut(&pid)` acquires the write lock, serializing with concurrent inserts and reads on that page. This prevents data races.

3. **load_base_page_mut():** Reads the base page from disk into tmp_buffer and marks it dirty. After merge, Drop writes the merged page back to disk. `skip_writeback` is false (default) so the write happens.

4. **Overflow handling:** If `base_ref.insert()` returns false (page full), Phase 5 will add split logic. For Phase 4, remaining records for that page are skipped.

5. **PageID reconstruction:** `pid.as_id()` (stored in MemPage as `pid_id`) strips the `ID_MASK`. `PageID::from_id(pid_id)` adds it back. This is the safe, non-unsafe constructor. See `src/nodes/page_id.rs:33-35`.

6. **Individual I/O is acceptable:** The design mentions batch preadv/pwritev, but individual pread/pwrite per page is acceptable for the initial implementation. The APFS stall problem comes from writes on the insert hot path. Background flush runs in a separate thread, so individual writes don't block inserts. Batch I/O (preadv/pwritev) is a future optimization to reduce syscall overhead.

**Testing:**

Tests must verify each AC listed above:
- wal-only-writes.AC4.1: Insert records with WAL enabled, call flush_mem_pages(), then read the base page from disk directly (bypass mem_store) to verify records are present.
- wal-only-writes.AC4.3: Insert records across many pages. Call flush_mem_pages(2) — only 2 pages should be flushed, rest remain in mem_store.
- wal-only-writes.AC4.4: Insert records to multiple pages in sequence (page A first, page B second). Flush should process page A first (oldest LSN).

**Verification:**

Run: `cargo test`
Expected: All tests pass. Flushed pages contain merged records on disk.

**Commit:** `feat: add flush_mem_pages to BfTree for background flush`
<!-- END_TASK_3 -->

<!-- START_TASK_4 -->
### Task 4: Verify flush end-to-end with integration test

**Verifies:** wal-only-writes.AC4.1

**Files:**
- Modify: `src/tests/tree.rs` (add flush integration test — this is a separate file from `src/tree.rs`)

**Implementation:**

Add a test that:
1. Creates a BfTree with WAL enabled (using tempfile for WAL and DB paths)
2. Inserts several records
3. Calls `flush_mem_pages(usize::MAX)` to flush all
4. Verifies mem_store is empty (page_count == 0)
5. Reads all records back — they should be found on the base pages

This is an integration test verifying the full insert → WAL → mem_store → flush → disk pipeline.

**Testing:**

Create a tree with WAL config:
```rust
let dir = tempfile::tempdir().unwrap();
let db_path = dir.path().join("test.db");
let wal_path = dir.path().join("test.wal");

let mut config = Config::default();
config.file_path = db_path;
config.write_ahead_log = Some(Arc::new(WalConfig {
    file_path: wal_path,
    // ... appropriate WAL config
}));
```

Insert records, flush, verify reads. Also verify `mem_pages.page_count() == 0` after flush.

**Verification:**

Run: `cargo test`
Expected: Test passes. All records readable after flush, mem_store empty.

**Commit:** `test: verify flush_mem_pages end-to-end pipeline`
<!-- END_TASK_4 -->
<!-- END_SUBCOMPONENT_B -->
