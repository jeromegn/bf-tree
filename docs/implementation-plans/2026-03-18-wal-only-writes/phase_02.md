# WAL-Only Writes Implementation Plan — Phase 2: Simplified Eviction

**Goal:** CB eviction creates no heap allocations when WAL is enabled. Mini and Full pages transition directly to Base.

**Architecture:** When `tree.wal.is_some()`, the eviction callback bypasses `try_merge_mini_page()` and `merge_full_page()` entirely. Both Mini and Full page evictions call `change_to_base_loc()` directly — no TmpBuffer allocation, no disk read, no disk write. The WAL + MemPageStore hold the truth for unflushed data.

**Tech Stack:** Rust

**Scope:** 7 phases from original design (phase 2 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC2: CB eviction creates no heap allocations
- **wal-only-writes.AC2.1 Success:** Mini page eviction transitions to Base with no heap alloc
- **wal-only-writes.AC2.2 Success:** Full page eviction transitions to Base with no heap alloc

---

<!-- START_TASK_1 -->
### Task 1: Simplify eviction_callback when WAL is enabled

**Verifies:** wal-only-writes.AC2.1, wal-only-writes.AC2.2

**Files:**
- Modify: `src/tree.rs:1276-1343` (eviction_callback function)

**Implementation:**

Modify the `eviction_callback` function at `src/tree.rs:1276`. After the existing pointer equality check, add an early return path when WAL is enabled.

The current code for `PageLocation::Mini` (lines 1299-1325):
```rust
PageLocation::Mini(ptr) => {
    {
        if *ptr != mini_page {
            return Err(TreeError::NeedRestart);
        }
    }
    let parent = parent.expect("Mini page must have a parent");
    parent.check_version()?;
    if tree.cache_only {
        leaf_entry.change_to_null_loc();
    } else {
        leaf_entry.try_merge_mini_page(mini_page_handle, parent, &tree.storage)?;
        leaf_entry.change_to_base_loc();
    }
    Ok(())
}
```

Should become:
```rust
PageLocation::Mini(ptr) => {
    {
        if *ptr != mini_page {
            return Err(TreeError::NeedRestart);
        }
    }
    let parent = parent.expect("Mini page must have a parent");
    parent.check_version()?;
    if tree.cache_only {
        leaf_entry.change_to_null_loc();
    } else if tree.wal.is_some() {
        // WAL + MemPageStore hold the truth for unflushed data.
        // No need to merge mini page to disk — just transition to Base.
        leaf_entry.change_to_base_loc();
    } else {
        leaf_entry.try_merge_mini_page(mini_page_handle, parent, &tree.storage)?;
        leaf_entry.change_to_base_loc();
    }
    Ok(())
}
```

The current code for `PageLocation::Full` (lines 1328-1335):
```rust
PageLocation::Full(ptr) => {
    if *ptr != mini_page {
        return Err(TreeError::NeedRestart);
    }
    leaf_entry.merge_full_page(mini_page_handle);
    Ok(())
}
```

Should become:
```rust
PageLocation::Full(ptr) => {
    if *ptr != mini_page {
        return Err(TreeError::NeedRestart);
    }
    if tree.wal.is_some() {
        // WAL + MemPageStore hold the truth. No heap alloc, no disk I/O.
        leaf_entry.change_to_base_loc();
    } else {
        leaf_entry.merge_full_page(mini_page_handle);
    }
    Ok(())
}
```

**Note on dirty_page_count/dirty_page_ids:** The design mentions skipping `dirty_page_count`/`dirty_page_ids` updates when WAL is enabled. Check if these tracking fields exist in the current codebase. If they do, skip their updates in the WAL-enabled eviction path. If they don't exist (they may be from the wal-improve branch only), no action is needed.

**Testing:**

Tests must verify each AC listed above:
- wal-only-writes.AC2.1: Create a BfTree with WAL enabled and a small CB. Insert enough records to trigger mini page eviction. Verify eviction completes successfully and subsequent reads still work (data is in MemPageStore).
- wal-only-writes.AC2.2: Create a BfTree with WAL enabled. Force a full page eviction (insert enough data to fill a page, then trigger eviction). Verify eviction completes and data is still readable.

The test should create a tree with a small circular buffer (`cb_size_byte` set low, e.g., 4096-8192) to force frequent evictions, insert records, and verify correctness after eviction cycles.

**Verification:**

Run: `cargo test`
Expected: All tests pass. Eviction with WAL enabled transitions to Base without merge/writeback.

**Commit:** `feat: simplify CB eviction when WAL enabled — no heap alloc, no disk I/O`
<!-- END_TASK_1 -->
