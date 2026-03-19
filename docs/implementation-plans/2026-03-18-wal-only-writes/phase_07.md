# WAL-Only Writes Implementation Plan — Phase 7: Integration and Benchmark Validation

**Goal:** Full system runs the 120s read-write benchmark without stalling on macOS/APFS.

**Architecture:** Add public API methods (`evict()`, `sync_data()`) to BfTree for benchmark consumption. Make `mem_pages` field publicly accessible for monitoring. Update the benchmark harness at `../rust-storage-bench/src/db/builder.rs` to use the new flush/checkpoint API. Tune flush batch size and trigger thresholds.

**Tech Stack:** Rust, macOS/APFS

**Scope:** 7 phases from original design (phase 7 of 7)

**Codebase verified:** 2026-03-18

---

## Acceptance Criteria Coverage

This phase implements and tests:

### wal-only-writes.AC6: Benchmark completes without stalling
- **wal-only-writes.AC6.1 Success:** 120s read-write benchmark with sustained throughput
- **wal-only-writes.AC6.2 Success:** Memory usage stays bounded
- **wal-only-writes.AC6.3 Success:** drop_writeback counter is zero (excluding root leaf)

---

<!-- START_SUBCOMPONENT_A (tasks 1-3) -->
<!-- START_TASK_1 -->
### Task 1: Add public API methods for benchmark integration

**Files:**
- Modify: `src/tree.rs` (add evict, sync_data methods; make mem_pages public)

**Implementation:**

**Step 1: Make `mem_pages` field public** for benchmark monitoring:

Change the field declaration from:
```rust
pub(crate) mem_pages: Option<MemPageStore>,
```
to:
```rust
pub mem_pages: Option<MemPageStore>,
```

Also make `MemPageStore`, `total_bytes()`, and `page_count()` public:

In `src/mem_page_store.rs`, change:
```rust
pub(crate) struct MemPageStore {
```
to:
```rust
pub struct MemPageStore {
```

And make `total_bytes()` and `page_count()` `pub` (they may already be pub from Phase 1).

**Step 2: Add `evict()` public method:**

```rust
/// Trigger CB eviction. Public API for background eviction threads.
pub fn evict(&self) {
    let _ = self.evict_from_circular_buffer();
}
```

**Step 3: Add `sync_data()` method:**

```rust
/// Sync the DB file to disk (fsync).
pub fn sync_data(&self) {
    self.storage.flush();
}
```

Check if `LeafStorage` has a `flush()` method. If not, add one that calls `self.vfs.flush()`:

```rust
// In src/storage.rs, add to LeafStorage impl:
pub(crate) fn flush(&self) {
    self.page_table.vfs.flush();
}
```

**Step 4: Export `mem_page_store` module** in lib.rs:

Change from:
```rust
mod mem_page_store;
```
to:
```rust
pub mod mem_page_store;
```

And add to the public exports:
```rust
pub use mem_page_store::MemPageStore;
```

**Verification:**

Run: `cargo check`
Expected: Compiles with new public API.

**Commit:** `feat: add public API methods for benchmark integration`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 2: Update benchmark harness for flush/checkpoint

**Files:**
- Modify: `../rust-storage-bench/src/db/builder.rs:389-468` (BfTree backend section)

**Implementation:**

The benchmark harness at `../rust-storage-bench/src/db/builder.rs:428-466` already has the structure for background flush + checkpoint. Update it to use the correct method names:

- Replace `tree.flush_wal_index()` with `tree.flush_mem_pages(usize::MAX)` (or a bounded batch)
- Ensure `tree.checkpoint()` is called with a `max_flush_pages` argument
- Verify `tree.mem_pages` is accessible (now public)
- Verify `tree.evict()` works (now public)

The existing benchmark code (from wal-improve branch reference):
```rust
// Background thread 2: WAL index flush, checkpoint, reporting
if tree.mem_pages.total_bytes() > 64 * 1024 * 1024 {
    let flushed = tree.flush_wal_index();  // Rename to flush_mem_pages
    tree.sync_data();
}
tree.checkpoint();
```

Should become:
```rust
if let Some(ref mem_pages) = tree.mem_pages {
    if mem_pages.total_bytes() > 64 * 1024 * 1024 {
        let (flushed, _) = tree.flush_mem_pages(usize::MAX);
        tree.sync_data();
        eprintln!("flushed {flushed} pages");
    }
}
tree.checkpoint(64); // Flush up to 64 pages during checkpoint
```

**Verification:**

Run: `cd ../rust-storage-bench && cargo check --features bf_tree`
Expected: Compiles with bf-tree using new API.

**Commit:** `feat: update benchmark harness for wal-only-writes API`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 3: Run 120s benchmark and validate

**Verifies:** wal-only-writes.AC6.1, wal-only-writes.AC6.2, wal-only-writes.AC6.3

**Files:** No code changes — benchmark execution and tuning.

**Implementation:**

Run the benchmark with BfTree backend:

```bash
cd ../rust-storage-bench
cargo run --release --features bf_tree -- \
  --backend bf_tree \
  --duration 120 \
  --cache-size 67108864 \
  --value-size 100 \
  --key-count 10000000 \
  --read-ratio 0.5
```

(Adjust arguments based on the benchmark's actual CLI — check `src/args.rs` for exact flag names.)

**Validation criteria:**
1. **Sustained throughput (AC6.1):** No multi-second gaps in the ops/sec output. Throughput should remain within 2x of peak throughout the 120s run.
2. **Bounded memory (AC6.2):** Monitor `mem_pages.total_bytes()` and `mem_pages.page_count()` in the periodic reporting. Both should stay bounded (not grow linearly with total inserts). After each flush cycle, mem_store size should drop.
3. **Zero drop_writeback (AC6.3):** Check `write_amp::report()` output. The `drop_writeback` counter should be zero (or negligible — only root leaf on first insert). All DB writes should go through `flush_mem_pages`.

**If stalls occur:** Tune flush thresholds:
- Lower the 64MB flush trigger
- Increase flush frequency (shorter sleep interval)
- Use smaller batch sizes in checkpoint
- Profile to identify bottleneck (lock contention, disk I/O, etc.)

**Verification:**

Run the benchmark for 120s. Check output for:
- Consistent throughput (no stalls)
- Bounded mem_store size
- Zero drop_writeback in write_amp report

**Commit:** `feat: validate 120s benchmark with wal-only writes — no stalls`
<!-- END_TASK_3 -->
<!-- END_SUBCOMPONENT_A -->
