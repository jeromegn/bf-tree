# WAL-Only Writes Implementation Plan — Phase 3: Read Path Through MemPageStore

**Goal:** Reads return correct data for keys pending in the mem_store but not yet flushed to DB.

**Architecture:** When a read traverses to a Base page, check `mem_pages.get(disk_offset, key)` before reading from disk. If the key is found in the mem_store, return the value directly (or `Deleted` if it was deleted). If not found in mem_store, fall through to the existing disk read path.

**Tech Stack:** Rust

**Scope:** 7 phases from original design (phase 3 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC3: Reads return correct data for pending WAL keys
- **wal-only-writes.AC3.1 Success:** Key inserted via WAL+mem_store is readable before flush
- **wal-only-writes.AC3.2 Success:** Key deleted via WAL+mem_store returns NotFound before flush
- **wal-only-writes.AC3.3 Edge:** Key updated multiple times returns latest value from mem_store

---

<!-- START_TASK_1 -->
### Task 1: Check MemPageStore in read path for Base pages

**Verifies:** wal-only-writes.AC3.1, wal-only-writes.AC3.2, wal-only-writes.AC3.3

**Files:**
- Modify: `src/tree.rs:1098-1177` (read_inner method)

**Implementation:**

In `read_inner` at `src/tree.rs:1098`, the `ReadResult::Base(r)` arm (line 1130) currently reads from the base page on disk. Before returning the disk result, check the mem_store.

The current code at lines 1130-1145:
```rust
ReadResult::Base(r) => {
    counter!(BasePageRead);
    if self.cache_only {
        panic!("Attempt to read a base page while in cache-only mode.");
    }
    let v = match r {
        LeafReadResult::Found(v) => v,
        _ => return Ok(r),
    };
    if parent.is_none() || !self.should_promote_read() {
        return Ok(r);
    }
    // ... promotion logic ...
```

Should become:
```rust
ReadResult::Base(r) => {
    counter!(BasePageRead);
    if self.cache_only {
        panic!("Attempt to read a base page while in cache-only mode.");
    }

    // Check mem_store for pending unflushed operations on this page
    if let Some(ref mem_pages) = self.mem_pages {
        let disk_offset = leaf.get_disk_offset() as usize;
        if let Some(mem_result) = mem_pages.get(disk_offset, key) {
            return Ok(match mem_result {
                MemPageResult::Found(value) => {
                    let len = value.len();
                    out_buffer[..len].copy_from_slice(&value);
                    LeafReadResult::Found(len as u32)
                }
                MemPageResult::Deleted => LeafReadResult::Deleted,
            });
        }
    }

    let v = match r {
        LeafReadResult::Found(v) => v,
        _ => return Ok(r),
    };
    if parent.is_none() || !self.should_promote_read() {
        return Ok(r);
    }
    // ... rest unchanged ...
```

Add the import at the top of `src/tree.rs` (near the existing `use crate::` block):
```rust
use crate::mem_page_store::MemPageResult;
```

**Required: Add `get_disk_offset()` to `LeafEntrySLocked`.**

The `leaf` variable is a `LeafEntrySLocked` (read-locked). This type does NOT currently have a `get_disk_offset()` method — only `LeafEntryXLocked` has it (at `mini_page_op.rs:1078`). Add the equivalent method to `LeafEntrySLocked` in `src/mini_page_op.rs` (after the existing `LeafEntrySLocked` impl block, around line 234):

```rust
// In LeafEntrySLocked impl (src/mini_page_op.rs)
pub(crate) fn get_disk_offset(&self) -> u64 {
    let page_loc = self.raw_guard.deref();
    match page_loc {
        PageLocation::Base(offset) => *offset as u64,
        PageLocation::Mini(ptr) | PageLocation::Full(ptr) => {
            let mini_page = self.load_cache_page(*ptr);
            mini_page.next_level.as_offset() as u64
        }
        PageLocation::Null => panic!("get_disk_offset on Null page"),
    }
}
```

This mirrors the existing `LeafEntryXLocked::get_disk_offset()` at line 1078.

**Testing:**

Tests must verify each AC listed above:
- wal-only-writes.AC3.1: Insert a key via WAL+mem_store. Before any flush, evict the page from CB (so it's at Base location). Read the key — should return the value from mem_store.
- wal-only-writes.AC3.2: Insert a key, then delete it via WAL+mem_store. Evict the page. Read the key — should return `Deleted` (or `NotFound` depending on how the tree handles it).
- wal-only-writes.AC3.3: Insert a key with value "v1", then update to "v2", then update to "v3". Evict the page. Read — should return "v3" (latest value from mem_store deduplication).

Use a small CB to force eviction, WAL enabled, and verify reads after eviction.

**Verification:**

Run: `cargo test`
Expected: All tests pass. Keys pending in mem_store are readable even after CB eviction.

**Known limitation:** Range scans (`ScanIter`) are NOT updated to check mem_store. This is documented as out-of-scope in the design ("Out of scope: Range scan integration with in-memory index"). Range scans may return stale data for keys only in mem_store after eviction. Point reads are the only reads that check mem_store.

**Commit:** `feat: read path checks MemPageStore for unflushed data before disk`
<!-- END_TASK_1 -->
