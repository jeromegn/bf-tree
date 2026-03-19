# WAL-Only Writes: Test Requirements

## Overview

This document maps every acceptance criterion from the WAL-only writes design to either an automated test or a documented human verification step. Each criterion is traced to the implementation phase that introduces it.

Conventions:
- **Test file paths** follow existing project conventions: integration tests in `src/tests/tree.rs`, unit tests co-located with modules or in `src/tests/`, stress tests in `src/tests/concurrent.rs`.
- **Test infrastructure** uses `tempfile` for ephemeral directories, `proptest` for property-based testing, standard `cargo test`.
- All WAL-enabled tests require a `Config` with `file_path` set to a tempdir path and `enable_write_ahead_log(Arc::new(WalConfig::new(...)))` called.

---

## AC1: Insert path produces zero DB file writes (Phase 1)

### AC1.1: Insert records produce zero `drop_writeback` bytes

| Field | Value |
|-------|-------|
| **Criterion** | When WAL is enabled, `LeafEntryXLocked::Drop` never calls `file_handle.write()` for insert operations. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_insert_no_drop_writeback` |
| **Approach** | Create a BfTree with WAL enabled (non-cache-only, tempdir for DB and WAL paths). Insert 100+ records. Verify all records are readable. If `metrics-rt` feature is available, assert `drop_writeback` counter is zero. Otherwise, this is a functional correctness test. |

### AC1.2: Full page overflow in CB does not trigger disk write

| Field | Value |
|-------|-------|
| **Criterion** | When a CB mini page overflows to a full page, the insert path still produces no DB write. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_insert_full_page_no_disk_write` |
| **Approach** | Create a BfTree with WAL enabled, small CB (`cb_size_byte` = 8192), and small leaf pages (4096 bytes). Insert records of moderate size to a single key range until the mini page overflows to a full page. Verify reads return correct values. |

### AC1.3: Root leaf insert writes through (only exception)

| Field | Value |
|-------|-------|
| **Criterion** | The very first insert (root leaf, pid=0) works correctly with WAL enabled. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_root_leaf_insert` |
| **Approach** | Create a BfTree with WAL enabled. Insert a single record. Read it back. Verify correctness. |

---

## AC2: CB eviction creates no heap allocations (Phase 2)

### AC2.1: Mini page eviction transitions to Base with no heap alloc

| Field | Value |
|-------|-------|
| **Criterion** | When WAL is enabled, evicting a mini page from CB calls `change_to_base_loc()` directly without `try_merge_mini_page()`. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_eviction_mini_page_no_heap_alloc` |
| **Approach** | Create a BfTree with WAL enabled and a very small CB (`cb_size_byte` = 4096). Insert enough records across different keys to force mini page eviction. Verify all records remain readable after eviction (data is in MemPageStore). |

### AC2.2: Full page eviction transitions to Base with no heap alloc

| Field | Value |
|-------|-------|
| **Criterion** | When WAL is enabled, evicting a full page from CB calls `change_to_base_loc()` instead of `merge_full_page()`. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_eviction_full_page_no_heap_alloc` |
| **Approach** | Create a BfTree with WAL enabled and a small CB. Insert enough data to a single page to cause it to become a full page in CB, then insert to other pages to force eviction of the full page. Verify reads still return correct data. |

---

## AC3: Reads return correct data for pending WAL keys (Phase 3)

### AC3.1: Key inserted via WAL+mem_store is readable before flush

| Field | Value |
|-------|-------|
| **Criterion** | A key written through WAL+MemPageStore can be read even when the page has been evicted from CB and no flush has occurred. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_read_unflushed_key_from_mem_store` |
| **Approach** | Create a BfTree with WAL enabled and a small CB to force eviction. Insert records. Force eviction by inserting enough different-page records. Read the evicted key -- should return the value from MemPageStore. |

### AC3.2: Key deleted via WAL+mem_store returns NotFound before flush

| Field | Value |
|-------|-------|
| **Criterion** | A key that was inserted and then deleted via WAL+MemPageStore returns `Deleted`/`NotFound` on read. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_read_deleted_key_from_mem_store` |
| **Approach** | Create a BfTree with WAL enabled. Insert a key. Force a flush. Delete the key (now in MemPageStore as a Delete op). Force CB eviction. Read the key -- should return `Deleted`. |

### AC3.3: Key updated multiple times returns latest value from mem_store

| Field | Value |
|-------|-------|
| **Criterion** | When the same key is inserted multiple times (v1, v2, v3), MemPageStore deduplicates to the latest value. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_read_latest_value_after_multi_update` |
| **Approach** | Create a BfTree with WAL enabled and small CB. Insert key K with value "v1". Update K to "v2". Update K to "v3". Force CB eviction. Read K -- should return "v3". |

### AC3 Property-Based Test (bonus)

| Field | Value |
|-------|-------|
| **Criterion** | For any sequence of insert/delete/read operations with WAL enabled, reads always return the same result as a HashMap model. |
| **Test type** | Integration (proptest) |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_insert_read_delete_proptest` |
| **Approach** | Reuse the existing `tree_insert_read_delete_scan` pattern but with a WAL-enabled `Config`. Small CB to force evictions. |

---

## AC4: Background flush materializes ops into DB pages (Phases 4-5)

### AC4.1: Flushed page on disk contains all merged records

| Field | Value |
|-------|-------|
| **Criterion** | After calling `flush_mem_pages()`, base pages on disk contain all records that were in MemPageStore. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_flush_mem_pages_end_to_end` |
| **Approach** | Create a BfTree with WAL enabled. Insert N records. Call `flush_mem_pages(usize::MAX)`. Verify `mem_pages.page_count() == 0`. Read all N records back. |

### AC4.2: Flush handles page overflow with correct split

| Field | Value |
|-------|-------|
| **Criterion** | When accumulated MemPageStore records for a single page exceed the leaf page capacity, flush performs a split. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_flush_page_overflow_split` |
| **Approach** | Create a BfTree with WAL enabled and small leaf pages (512 or 1024 bytes). Insert many small records. Call `flush_mem_pages(usize::MAX)`. Verify all records are readable. Insert a new record and verify correctness. |

### AC4.3: Flush processes bounded batch, not entire mem_store

| Field | Value |
|-------|-------|
| **Criterion** | `flush_mem_pages(max_pages)` flushes at most `max_pages` pages. |
| **Test type** | Unit |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_flush_bounded_batch` |
| **Approach** | Create a BfTree with WAL enabled. Insert records across many distinct pages. Call `flush_mem_pages(2)`. Verify that `mem_pages.page_count()` decreased by 2. |

### AC4.4: Flush selects oldest-LSN pages first

| Field | Value |
|-------|-------|
| **Criterion** | When flushing a bounded batch, pages with the oldest LSN are selected first. |
| **Test type** | Unit |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_flush_oldest_lsn_first` |
| **Approach** | Create a BfTree with WAL enabled. Insert records to page A, then page B, then page C. Call `flush_mem_pages(1)`. Verify page A was flushed while B and C remain. |

### AC4.5: Split during flush correctly updates inner nodes

| Field | Value |
|-------|-------|
| **Criterion** | After a flush-time split, subsequent inserts route correctly to both the original and sibling pages. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_flush_split_inner_node_update` |
| **Approach** | Same setup as AC4.2. After flush-time split, insert new records with keys spanning both sides of the split key. Read all records and verify correctness. |

---

## AC5: WAL checkpoint reclaims flushed segments (Phase 6)

### AC5.1: WAL segments reclaimed after their records are flushed

| Field | Value |
|-------|-------|
| **Criterion** | After `checkpoint()`, WAL internal state reflects that space has been reclaimed. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_checkpoint_reclaims_space` |
| **Approach** | Create a BfTree with WAL enabled. Insert a batch. Call `checkpoint(usize::MAX)`. Check WAL file size on disk -- should be 0 or very small (truncated). |

### AC5.2: WAL file size stays bounded during sustained inserts

| Field | Value |
|-------|-------|
| **Criterion** | During a sustained insert workload with periodic checkpoints, the WAL file size does not grow linearly. |
| **Test type** | Integration |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_file_size_bounded_with_checkpoints` |
| **Approach** | Run a loop: insert 1000 records, call `checkpoint(usize::MAX)`, record WAL file size. Repeat 10 times. Assert maximum WAL file size is less than 2x single-batch size. |

---

## AC6: Benchmark completes without stalling (Phase 7)

### AC6.1: 120s read-write benchmark with sustained throughput

| Field | Value |
|-------|-------|
| **Criterion** | The benchmark runs for 120 seconds without multi-second throughput gaps on macOS/APFS. |
| **Test type** | **Human verification** |
| **Justification** | Depends on macOS/APFS-specific I/O behavior that cannot be reproduced in unit/integration tests. |
| **Verification approach** | Run: `cd ../rust-storage-bench && cargo run --release --features bf_tree -- --backend bf_tree --duration 120 --cache-size 67108864 --value-size 100 --key-count 10000000 --read-ratio 0.5`. **Pass:** throughput within 2x of peak, no gaps > 3s. |

### AC6.2: Memory usage stays bounded

| Field | Value |
|-------|-------|
| **Criterion** | During sustained inserts with background flush, `mem_pages.total_bytes()` does not grow linearly. |
| **Test type** | Integration + **Human verification** |
| **Test file** | `src/tests/tree.rs` |
| **Test name** | `test_wal_memory_bounded_with_flush` |
| **Automated approach** | Run 10 rounds of: insert 1000 records, call `flush_mem_pages(usize::MAX)`. After each flush, assert `mem_pages.page_count() == 0`. |
| **Human verification** | During AC6.1 benchmark, monitor `mem_pages.total_bytes()`. **Pass:** never exceeds 2x flush trigger threshold. |

### AC6.3: drop_writeback counter is zero (excluding root leaf)

| Field | Value |
|-------|-------|
| **Criterion** | During WAL-enabled operation, the `drop_writeback` metric counter is zero. |
| **Test type** | **Human verification** |
| **Justification** | Requires `metrics-rt` feature flag and full benchmark harness. |
| **Verification approach** | During AC6.1 benchmark, check `write_amp::report()` output. **Pass:** `drop_writeback` is 0. |

---

## Test Matrix Summary

| AC ID | Criterion | Test Type | Automated | Test Name |
|-------|-----------|-----------|-----------|-----------|
| AC1.1 | Zero drop_writeback on insert | Integration | Yes | `test_wal_insert_no_drop_writeback` |
| AC1.2 | Full page overflow no disk write | Integration | Yes | `test_wal_insert_full_page_no_disk_write` |
| AC1.3 | Root leaf insert works | Integration | Yes | `test_wal_root_leaf_insert` |
| AC2.1 | Mini page eviction no heap alloc | Integration | Yes | `test_wal_eviction_mini_page_no_heap_alloc` |
| AC2.2 | Full page eviction no heap alloc | Integration | Yes | `test_wal_eviction_full_page_no_heap_alloc` |
| AC3.1 | Read unflushed key from mem_store | Integration | Yes | `test_wal_read_unflushed_key_from_mem_store` |
| AC3.2 | Read deleted key returns NotFound | Integration | Yes | `test_wal_read_deleted_key_from_mem_store` |
| AC3.3 | Multi-update returns latest value | Integration | Yes | `test_wal_read_latest_value_after_multi_update` |
| AC3.* | Proptest model check with WAL | Integration | Yes | `test_wal_insert_read_delete_proptest` |
| AC4.1 | Flushed pages contain merged records | Integration | Yes | `test_wal_flush_mem_pages_end_to_end` |
| AC4.2 | Flush handles overflow with split | Integration | Yes | `test_wal_flush_page_overflow_split` |
| AC4.3 | Flush respects max_pages bound | Unit | Yes | `test_wal_flush_bounded_batch` |
| AC4.4 | Flush selects oldest LSN first | Unit | Yes | `test_wal_flush_oldest_lsn_first` |
| AC4.5 | Split updates inner nodes correctly | Integration | Yes | `test_wal_flush_split_inner_node_update` |
| AC5.1 | WAL checkpoint reclaims space | Integration | Yes | `test_wal_checkpoint_reclaims_space` |
| AC5.2 | WAL file size stays bounded | Integration | Yes | `test_wal_file_size_bounded_with_checkpoints` |
| AC6.1 | 120s benchmark no stalls | **Human** | No | Manual benchmark run |
| AC6.2 | Memory usage stays bounded | Partial | Partial | `test_wal_memory_bounded_with_flush` |
| AC6.3 | drop_writeback counter zero | **Human** | No | Benchmark write_amp report |

---

## MemPageStore Unit Tests

In addition to integration tests, `src/mem_page_store.rs` should have co-located unit tests:

| Test Name | What It Tests |
|-----------|---------------|
| `test_mem_page_store_upsert_dedup` | Same key twice replaces old value; `total_bytes` adjusts |
| `test_mem_page_store_get_found` | `get()` returns `Found(value)` for inserted key |
| `test_mem_page_store_get_deleted` | `get()` returns `Deleted` for `OpType::Delete` key |
| `test_mem_page_store_get_missing` | `get()` returns `None` for unknown key |
| `test_mem_page_store_remove_page` | `remove_page()` removes records and adjusts `total_bytes` |
| `test_mem_page_store_select_oldest` | `select_oldest(n)` returns pages sorted by `oldest_lsn`, truncated to `n` |
| `test_mem_page_store_take_page` | `take_page()` atomically removes and returns records; second call returns `None` |
| `test_mem_page_store_min_oldest_lsn` | `min_oldest_lsn()` returns minimum across all pages; `None` when empty |

---

## Human Verification Checklist

For criteria that cannot be fully automated (all verified in a single benchmark run):

- [ ] **AC6.1** -- Run 120s benchmark on macOS/APFS. Throughput within 2x of peak, no gaps > 3s.
- [ ] **AC6.2** -- Monitor `mem_pages.total_bytes()`. Never exceeds 2x flush trigger threshold.
- [ ] **AC6.3** -- Check write_amp report. `drop_writeback` is 0.

---

## Known Limitation: Range Scans

Range scans (`ScanIter`) are NOT updated to check MemPageStore. This is out of scope per the design document. No tests are needed for range scan correctness with MemPageStore.
