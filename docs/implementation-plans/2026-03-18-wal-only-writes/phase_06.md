# WAL-Only Writes Implementation Plan — Phase 6: WAL Checkpoint Integration

**Goal:** WAL segments are reclaimed after their records have been flushed to DB.

**Architecture:** Add `checkpoint(safe_lsn)` to `WriteAheadLog` that truncates the WAL file when all records up to `safe_lsn` have been flushed. Add `checkpoint()` to `BfTree` that computes the safe LSN from `mem_pages.min_oldest_lsn()` and calls WAL checkpoint. The safe LSN is the minimum oldest_lsn still in the mem_store — everything below has been flushed to disk.

The current WAL has no checkpoint/reclamation mechanism. It uses a single file with monotonically growing `file_offset`. Checkpoint will truncate the file when all records have been flushed, resetting `file_offset` and `buffer_cursor` to reclaim space.

**Tech Stack:** Rust

**Scope:** 7 phases from original design (phase 6 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC5: WAL checkpoint reclaims flushed segments
- **wal-only-writes.AC5.1 Success:** WAL segments reclaimed after their records are flushed
- **wal-only-writes.AC5.2 Success:** WAL file size stays bounded during sustained inserts

---

<!-- START_SUBCOMPONENT_A (tasks 1-3) -->
<!-- START_TASK_1 -->
### Task 1: Add checkpoint method to WriteAheadLog

**Files:**
- Modify: `src/wal/mod.rs` (add checkpoint_lsn to inner, add checkpoint method)

**Implementation:**

**Step 1: Add `checkpoint_lsn` to WriteAheadLogInner** (around line 61):

```rust
struct WriteAheadLogInner {
    buffer: RawBuffer,
    file_handle: Arc<dyn VfsImpl>,
    buffer_cursor: usize,
    file_offset: usize,
    next_lsn: u64,
    flushed_lsn: u64,
    need_flush: bool,
    checkpoint_lsn: u64, // NEW: all records <= this LSN are safely on disk
}
```

Initialize `checkpoint_lsn: 0` in `WriteAheadLog::new()` (line 134).

**Step 2: Add `checkpoint` method to WriteAheadLog:**

```rust
/// Checkpoint the WAL: reclaim space for records with LSN <= safe_lsn.
/// If all flushed records have been checkpointed, truncate the WAL file
/// and reset offsets to reclaim disk space.
pub(crate) fn checkpoint(&self, safe_lsn: u64) {
    let mut inner = self.inner.lock().unwrap();

    if safe_lsn <= inner.checkpoint_lsn {
        return; // Already checkpointed past this point
    }

    inner.checkpoint_lsn = safe_lsn;

    // If all records written to the WAL file have been flushed to the DB,
    // we can truncate the WAL file and start fresh.
    // safe_lsn >= flushed_lsn means all flushed records are on disk.
    if inner.checkpoint_lsn >= inner.flushed_lsn && inner.buffer_cursor == 0 {
        // All WAL data is checkpointed and buffer is empty — truncate file
        // Reset file offset to start writing from the beginning
        inner.file_offset = 0;
        // Truncate the WAL file to 0
        // Note: VfsImpl doesn't have a truncate method.
        // We'll handle this by simply writing from offset 0 again.
        // The WalReader uses LogHeader sentinel (zero header) to stop reading.
        // As long as we clear the header at offset 0, recovery won't read stale data.
    }
}
```

**Truncation approach:** Add `truncate(len: usize)` to `VfsImpl` trait with a default no-op, and implement it on `StdVfs`.

```rust
// In src/fs/mod.rs, add to VfsImpl trait (after flush):
fn truncate(&self, _len: usize) {
    // Default no-op for backends that don't support truncation
}

// In src/fs/std_vfs.rs, add to VfsImpl impl:
fn truncate(&self, len: usize) {
    self.file.set_len(len as u64).unwrap();
}
```

Then in checkpoint:
```rust
if inner.checkpoint_lsn >= inner.flushed_lsn && inner.buffer_cursor == 0 {
    inner.file_handle.truncate(0);
    inner.file_offset = 0;
}
```

**Important:** `checkpoint()` should only be called after the WAL buffer has been flushed to disk (i.e., `buffer_cursor == 0` and `flushed_lsn` is up to date). The condition `buffer_cursor == 0` ensures we don't truncate while unflushed records exist in the buffer. In practice, the BfTree `checkpoint()` method (Task 2) is called from a background thread, and the WAL's own background flush thread keeps the buffer drained.

**Verification:**

Run: `cargo check`
Expected: Compiles.

**Commit:** `feat: add WAL checkpoint method for reclaiming flushed segments`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 2: Add checkpoint method to BfTree

**Files:**
- Modify: `src/tree.rs` (add checkpoint method)

**Implementation:**

Add a public `checkpoint` method to BfTree that orchestrates flush + WAL reclamation:

```rust
/// Checkpoint: flush pending mem_store pages to disk, then reclaim WAL space.
///
/// 1. Flush oldest pages from mem_store to disk
/// 2. Compute safe LSN (minimum unflushed LSN remaining in mem_store)
/// 3. Reclaim WAL segments up to safe LSN
///
/// Returns the number of pages flushed.
pub fn checkpoint(&self, max_flush_pages: usize) -> usize {
    let (flushed, _) = self.flush_mem_pages(max_flush_pages);

    if let (Some(wal), Some(mem_pages)) = (&self.wal, &self.mem_pages) {
        // Safe LSN: everything below the minimum oldest_lsn still in mem_store
        // has been flushed to disk and is safe to reclaim from WAL.
        let safe_lsn = match mem_pages.min_oldest_lsn() {
            Some(min_lsn) => {
                if min_lsn > 0 {
                    min_lsn - 1 // Everything below min_lsn is safe
                } else {
                    0
                }
            }
            None => {
                // mem_store is empty — all records have been flushed.
                // The flushed_lsn from WAL is the safe point.
                // Use u64::MAX to indicate "everything is safe"
                u64::MAX
            }
        };
        wal.checkpoint(safe_lsn);
    }

    flushed
}
```

**Verification:**

Run: `cargo check`
Expected: Compiles.

**Commit:** `feat: add BfTree::checkpoint for flush + WAL reclamation`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 3: Test WAL checkpoint reclaims space

**Verifies:** wal-only-writes.AC5.1, wal-only-writes.AC5.2

**Files:**
- Modify: `src/tests/tree.rs` (add checkpoint tests — separate file from `src/tree.rs`)

**Testing:**

Tests must verify each AC listed above:
- wal-only-writes.AC5.1: Insert records, call checkpoint. Verify that after checkpoint, the WAL's internal state shows reclaimed space (file_offset reset or reduced). This may require exposing a test-only method or checking WAL file size.
- wal-only-writes.AC5.2: Run a loop of insert + checkpoint cycles. Verify the WAL file size stays bounded (doesn't grow linearly with total inserts). After each checkpoint cycle, the WAL should reclaim space from flushed records.

Create a test that:
1. Creates BfTree with WAL enabled, small WAL segment size
2. Inserts N records in batches
3. After each batch, calls `checkpoint(usize::MAX)` to flush all and reclaim
4. Checks WAL file size (or an exposed metric) stays bounded
5. Verifies all records are still readable

**Verification:**

Run: `cargo test`
Expected: WAL file size stays bounded after sustained insert + checkpoint cycles.

**Commit:** `test: verify WAL checkpoint reclaims flushed segments`
<!-- END_TASK_3 -->
<!-- END_SUBCOMPONENT_A -->
