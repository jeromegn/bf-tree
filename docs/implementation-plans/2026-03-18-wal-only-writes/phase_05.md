# WAL-Only Writes Implementation Plan — Phase 5: Flush-Time Splits

**Goal:** When a page overflows during flush merge, split it and update the tree structure.

**Architecture:** Extend `flush_mem_pages()` to detect page overflow after merging records. When overflow occurs, traverse to the parent inner node, compute a split key, allocate a sibling page, split records between the two pages, and update the parent. Uses the same `split_with_key()` and `alloc_base_page_and_lock()` machinery as the existing inline split path in `try_merge_mini_page()` (mini_page_op.rs:947-1013). Handle `NeedRestart` / optimistic lock failures by retrying the entire page flush.

**Tech Stack:** Rust

**Scope:** 7 phases from original design (phase 5 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC4: Background flush materializes ops into DB pages
- **wal-only-writes.AC4.2 Success:** Flush handles page overflow with correct split
- **wal-only-writes.AC4.5 Edge:** Split during flush correctly updates inner nodes

---

<!-- START_TASK_1 -->
### Task 1: Add split logic to flush_mem_pages when page overflows

**Verifies:** wal-only-writes.AC4.2, wal-only-writes.AC4.5

**Files:**
- Modify: `src/tree.rs` (extend flush_mem_pages method)

**Implementation:**

The current `flush_mem_pages()` from Phase 4 skips records when overflow is detected. Replace that with split logic modeled on `try_merge_mini_page()` (mini_page_op.rs:947-1013).

The overflow handling in flush_mem_pages should:

1. **Detect overflow:** When `base_ref.insert()` returns false, the page is full.
2. **Consolidate first:** Call `base_ref.consolidate_inner(OpType::Insert, None, true, false, None)` to reclaim space from deleted/phantom records. Retry the insert. If it succeeds, continue.
3. **Split if still full:**
   a. Release the current leaf_entry (drop the write lock).
   b. Traverse to the leaf again using `traverse_to_leaf` with the first key of the remaining records.
   c. Re-acquire write lock via `get_mut`.
   d. Re-load base page (`load_base_page_mut`).
   e. Re-insert all records from the drained batch (some may have already been inserted before overflow — `insert` handles duplicates by updating in place, so re-inserting is safe).
   f. If still overflows: compute split key, allocate sibling, split, update parent.

**Alternative simpler approach** (recommended for initial implementation):

Instead of the complex retry-with-traversal, handle overflow inline:

```rust
// Inside the per-page loop in flush_mem_pages (using Phase 4's two-phase API):
for (page_offset, pid_id, oldest_lsn) in candidates {
    let pid = PageID::from_id(pid_id);
    let mut leaf_entry = self.mapping_table().get_mut(&pid);

    let records = match mem_pages.take_page(page_offset) {
        Some(r) => r,
        None => continue,
    };

    // Retry loop for NeedRestart during split
    loop {
        let result = self.flush_single_page(pid, &records);
        match result {
            Ok(()) => break,
            Err(TreeError::NeedRestart) => continue,
            Err(e) => panic!("flush_single_page failed: {:?}", e),
        }
    }
    max_lsn = max_lsn.max(oldest_lsn);
    flushed_count += 1;
}
```

Note: The `take_page()` call should happen inside the write lock as per Phase 4's pattern. The exact placement within `flush_single_page` may need adjustment — the key constraint is that `take_page()` must execute while the page table write lock is held to prevent stale reads.

Extract a `flush_single_page` method:

```rust
fn flush_single_page(
    &self,
    pid: PageID,
    records: &[(Vec<u8>, Vec<u8>, OpType)],
) -> Result<(), TreeError> {
    let mut leaf_entry = self.mapping_table().get_mut(&pid);
    let base_ref = leaf_entry.load_base_page_mut();

    // Try inserting all records
    let mut overflow_idx = None;
    for (i, (key, value, op_type)) in records.iter().enumerate() {
        if !base_ref.insert(key, value, *op_type, self.config.max_fence_len) {
            // Try consolidate first
            base_ref.consolidate_inner(OpType::Insert, None, true, false, None);
            if !base_ref.insert(key, value, *op_type, self.config.max_fence_len) {
                overflow_idx = Some(i);
                break;
            }
        }
    }

    if overflow_idx.is_none() {
        // All records merged, Drop writes to disk
        return Ok(());
    }

    // Page overflow — need to split
    let overflow_at = overflow_idx.unwrap();
    let overflow_key = &records[overflow_at].0;

    // Need parent for inner node update. Traverse to find parent.
    // Drop leaf_entry first to avoid lock ordering issues.
    drop(leaf_entry);

    // Re-traverse to get parent
    let (_found_pid, parent) = self.traverse_to_leaf(overflow_key, true)?;

    let mut leaf_entry = self.mapping_table().get_mut(&pid);
    let base_ref = leaf_entry.load_base_page_mut();

    // Compute split key — get_split_key(false) returns (Vec<u8>, u16) for non-cache-only mode
    let (split_key, _) = base_ref.get_split_key(false);

    let parent = parent.ok_or(TreeError::NeedRestart)?;
    parent.check_version()?;
    let mut x_parent = parent.upgrade().map_err(|(_, e)| e)?;

    if !x_parent.as_ref().have_space_for(&split_key) {
        x_parent.as_mut().meta.set_split_flag();
        return Err(TreeError::NeedRestart);
    }

    let (sibling_pid, mut sibling_entry) = self.storage.alloc_base_page_and_lock();
    let sibling_ref = sibling_entry.load_base_page_mut();

    base_ref.split_with_key(sibling_ref, &split_key, false);
    x_parent.as_mut().insert(&split_key, sibling_pid);

    drop(x_parent);

    // Now insert remaining records into the appropriate page
    for (key, value, op_type) in &records[overflow_at..] {
        if key.as_slice() >= split_key.as_slice() {
            let ok = sibling_ref.insert(key, value, *op_type, self.config.max_fence_len);
            assert!(ok, "Record should fit after split");
        } else {
            let ok = base_ref.insert(key, value, *op_type, self.config.max_fence_len);
            assert!(ok, "Record should fit after split");
        }
    }

    // Both leaf_entry and sibling_entry drop here, writing to disk
    Ok(())
}
```

**Important notes:**

1. **`get_split_key(false)`:** At `src/nodes/leaf_node.rs:473`, returns `(Vec<u8>, u16)`. The first element is the split key, the second is its position. The existing split code in `try_merge_mini_page` uses `get_merge_split_key(mini_page)` which takes a mini page reference. For flush, we don't have a mini page, so we use `get_split_key(false)` on the base page directly (with records already merged up to the overflow point).

2. **`consolidate_inner` signature:** At `src/nodes/leaf_node.rs:1375`: `consolidate_inner(&mut self, new_optype: OpType, new_high_fence: Option<&[u8]>, skip_tombstone: bool, cache_only: bool, skip_key: Option<&[u8]>)`. Call as `base_ref.consolidate_inner(OpType::Insert, None, true, false, None)`.

3. **Lock ordering:** Drop leaf_entry before traverse_to_leaf to avoid holding a child lock while traversing (which acquires parent locks). Re-acquire after traversal.

4. **NeedRestart retry:** If parent check fails or parent is full, return NeedRestart. The caller retries the entire page flush.

5. **Double-insert safety:** Records already inserted before overflow are re-checked when merging into the split pages. `LeafNode::insert` handles duplicate keys by updating in place, so re-inserting is safe.

**Testing:**

Tests must verify each AC listed above:
- wal-only-writes.AC4.2: Create a tree with small leaf pages (e.g., 512 bytes). Insert enough records to a single page that it will overflow during flush merge. Call flush_mem_pages(). Verify both the original and sibling pages exist and contain the correct records.
- wal-only-writes.AC4.5: After a flush-time split, insert a new record that routes to the sibling page (key > split_key). Verify it's stored correctly, proving the inner node was updated.

**Verification:**

Run: `cargo test`
Expected: All tests pass. Overflow during flush produces correctly split pages with updated inner nodes.

**Commit:** `feat: handle page overflow with splits during flush_mem_pages`
<!-- END_TASK_1 -->
