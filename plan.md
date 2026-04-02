# WRITE-PATH MAINTENANCE SIMPLIFICATION AND STABILIZATION PLAN

## Objective

Reduce hot-path maintenance overhead in zero-worker mode by collapsing overlapping maintenance triggers into a simpler, more predictable policy model, while preserving the ability to enable or disable a maintenance worker dynamically at runtime.


## Current Status Snapshot

- This branch is not starting from scratch. The code already contains a shared maintenance pressure classifier, centralized mem_pages watermarks, reason-specific background maintenance wakeups, an emergency-focused pre-append WAL relief path, and consolidated post-write or post-batch maintenance hooks.
- The branch is now back to a green baseline. As of April 1, 2026, `cargo test -q` passes with:
  - `200 passed, 0 failed, 3 ignored` in the main suite
  - `9 passed, 0 failed` in the secondary suite
- The hottest write-path regressions fixed in this pass were:
  - foreground WAL relief now evicts dirty hot pages even before a page-delta backlog exists, so zero-worker mode does not stall waiting for the wrong kind of deferred state
  - bounded page-delta flush no longer holds `maintenance_candidate_cooldowns` across materialization, so slow-candidate cooldown marking cannot self-deadlock the foreground assist path
- Treat this document as a stabilization record plus a remaining-work checklist, not as a claim that every benchmark or tuning pass is complete.


## Codebase Anchors

- `src/tree.rs` remains the core control plane for write-path behavior, maintenance classification, cooperative assists, deferred drain, and maintenance worker coordination.
- `src/config.rs` remains the main policy surface for WAL budgeting, mem_pages limits, overlay behavior, and maintenance-related tuning.
- `src/mem_page_store.rs`, `src/page_delta_log.rs`, `src/snapshot.rs`, and `src/wal/mod.rs` now sit on the critical path for the observed regressions, so this plan must treat them as first-class stabilization targets rather than side files.
- Runtime worker enable or disable is already structurally supported, so the design target is still one engine with mode-dependent action mapping, not two separate maintenance architectures.


## What Appears Implemented Already

1. Shared pressure classification exists in the tree control plane and already combines WAL, page-delta, and mem_pages pressure into a common decision layer.
2. Normal foreground maintenance is routed through a single post-write or post-batch decision point, while pre-append relief appears intended to be emergency-oriented.
3. `write_batch()` no longer appears to perform repeated steady-state maintenance checks around every record append.
4. Background maintenance wakeups already use reason-specific bits instead of a single generic request flag.
5. mem_pages policy already has a soft or hard watermark concept, but the behavioral consequences of those tiers still need correctness and performance validation.


## Safety Invariants

1. WAL-before-visibility ordering must hold whenever WAL is enabled. A write must not become externally visible before its durable intent has been appended.
2. Batch atomicity must hold across restart and recovery paths. A batch must be observed as fully committed or fully absent, never partially applied.
3. WAL reclaim safety must hold. Any updates to `oldest_live_pos`, deferred references, or external-value pinning must never permit reclamation of still-live data.
4. mem_pages flush ordering must remain correct. When batches are drained, requeued, sealed, or replayed, newest-vs-oldest ordering and per-page accounting must stay coherent.
5. Worker mode transitions must be interpretation-stable. Enabling or disabling the maintenance worker at runtime must not change the meaning of pressure state, only the selected action.
6. Soft pressure must stay advisory and hard pressure must stay protective. The system can defer or signal under soft pressure, but hard pressure must still bound resource growth.


## Regression Buckets To Stabilize First

1. mem_pages oldest-LSN and replacement accounting
   Signals:
   `test_mem_page_store_min_oldest_lsn_updates_when_oldest_key_is_replaced`
   Likely focus:
   `src/mem_page_store.rs`

2. mem_pages flush, sealing, requeue, and bounded-batch behavior
   Signals:
   `test_flush_mem_pages_ac4_3_bounded_batch`
   `test_flush_mem_pages_partial_packed_sealed_requeue_stays_sealed`
   `test_flush_mem_pages_ac4_4_oldest_lsn_first`
   `test_flush_mem_pages_proactively_seals_active_generation_under_soft_pressure`
   Likely focus:
   `src/tree.rs`
   `src/mem_page_store.rs`
   `src/page_delta_log.rs`

3. WAL memory bounding and reclaim progress
   Signals:
   `test_wal_memory_bounded_with_flush`
   Likely focus:
   `src/tree.rs`
   `src/config.rs`
   `src/wal/mod.rs`

4. Restart, metadata, and recovery correctness
   Signals:
   `test_metadata_restart_with_wal_delta`
   `test_restart_then_write_more`
   Likely focus:
   `src/snapshot.rs`
   `src/tree.rs`
   `src/wal/mod.rs`

5. End-to-end behavioral confidence under mixed operations
   Signals:
   `test_wal_insert_read_delete_proptest`
   Likely focus:
   cross-cutting validation after the targeted fixes above land


## Execution Plan

1. Reproduce and bucket the current failures
   Status:
   completed
   Notes:
   the failing clusters were reproduced, bucketed, and reduced to concrete write-path and recovery defects. The branch is now back to a green `cargo test -q` baseline.

2. Stabilize correctness before further simplification
   Status:
   completed
   Tasks:
   mem_pages ordering, replacement tracking, sealing, requeue, recovery, and WAL-bounding regressions were fixed until the previously failing test set passed again.

3. Audit the remaining policy edges for accidental double work
   Status:
   partial
   Tasks:
   the worst known edge is fixed: foreground WAL relief no longer waits for page-delta backlog before evicting dirty hot pages, and bounded flush no longer self-deadlocks while marking slow candidates. A final audit for redundant emergency plus post-write work is still worth doing.

4. Confirm worker-on and worker-off modes share one pressure interpretation
   Status:
   partial
   Tasks:
   ensure the shared classifier is authoritative and that mode only changes the chosen action, not the thresholds or backlog interpretation.

5. Revisit mem_pages soft or hard behavior after correctness is restored
   Status:
   partial
   Tasks:
   verify that soft pressure signals housekeeping and bounded assists, while hard pressure is the only place that should force sustained writer backpressure.

6. Remove stale threshold sprawl and leftover branch-specific heuristics
   Status:
   partial
   Tasks:
   centralize derived thresholds and eliminate any remaining policy behavior that bypasses the shared classifier unless it is a deliberate emergency valve.

7. Re-tune defaults only after correctness and policy shape are stable
   Status:
   partial
   Tasks:
   initial worker-off vs worker-on soak data is now available, but defaults should not be re-tuned again until the batch-path benchmarks are added alongside the insert-path soak results.

8. Publish explicit benchmark identities instead of one implicit compromise mode
   Status:
   partial
   Tasks:
   validate and document at least two intended operating identities:
   `light zero-worker`
   `throughput worker-on`


## Verification Matrix

Each matrix cell should be checked for both correctness and performance counters before calling this refactor complete.

| Mode | Write path | Correctness gates | Pressure and maintenance counters | Performance outputs |
| --- | --- | --- | --- | --- |
| Worker off | `insert()` | targeted unit tests, WAL visibility ordering, recovery sanity | WAL live bytes, WAL segment count, cooperative assist count, mem_pages pressure wait loops | throughput, write p50, write p99, read p50, read p99 |
| Worker off | `write_batch()` | batch atomicity tests, restart and recovery tests | same as above, plus batch-level maintenance decisions per batch | batch throughput, write p50, write p99 |
| Worker on | `insert()` | targeted unit tests plus runtime worker toggle coverage | worker wake reasons, checkpoint pages flushed, mem_pages pressure wait loops, deferred drain waits | throughput, write p50, write p99, read p50, read p99 |
| Worker on | `write_batch()` | batch atomicity plus worker-on recovery coverage | same as above, plus maintenance wakeups per batch and post-batch checkpoint activity | batch throughput, write p50, write p99 |


## Current Validation Artifacts

### Correctness

1. Full suite:
   `cargo test -q`
   Result:
   `200 passed, 0 failed, 3 ignored` and `9 passed, 0 failed`
   Runtime:
   `87.90s` plus `2.78s`

2. Targeted regressions added or re-run in this stabilization pass:
   `test_foreground_wal_pressure_relief_evicts_hot_pages_before_page_delta_backlog_exists`
   `test_bounded_page_delta_flush_drops_cooldown_lock_before_marking_slow_candidates`
   `test_deferred_page_delta_admission_keeps_newly_offloaded_wal_blobs_live`

3. Hot bug classification:
   the bounded page-delta flush hang was accidental steady-state work, not deliberate emergency behavior. The mutex was being held across candidate selection and then re-locked while marking a slow candidate cooldown.


### Performance

Short soak comparison captured on April 1, 2026 using `benches/steady_state_soak.rs` with:
`BFTREE_SOAK_SECONDS=10`
`BFTREE_SOAK_INTERVAL_SECONDS=5`
`BFTREE_SOAK_PRELOAD=50000`
`BFTREE_SOAK_WRITERS=2`
`BFTREE_SOAK_READERS=2`

| Identity | Worker mode | Command delta | Writes | Reads | Write p50 / p99 | Read p50 / p99 | Peak WAL live | Maintenance notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `light zero-worker` | worker off | `BFTREE_SOAK_CHECKPOINT_THREADS=0` | `702140` total, about `70.2k/s` | `47937116` total, about `4.79M/s` | `3043ns / 35423ns` | `458ns / 3667ns` | `224MB` | run now exits cleanly; WAL stayed near pressure ceiling and foreground checkpointing did `60` checkpoint cycles in the second interval with `79.00ms` average |
| `throughput worker-on` | worker on | `BFTREE_SOAK_CHECKPOINT_THREADS=1` | `1148013` total, about `114.8k/s` | `43526216` total, about `4.35M/s` | `11463ns / 44639ns` | `417ns / 3667ns` | `190MB` | run now exits cleanly; worker kept WAL live bytes lower with many small checkpoints (`5635` then `1791` interval checkpoint cycles at `1.90ms` and `2.89ms` average) |

Remaining gap:
the insert-path soak identity comparison is now recorded, but dedicated `write_batch()` performance numbers are still pending. Correctness coverage for `write_batch()` is green; performance coverage still needs a separate benchmark pass.


## Required Validation Artifacts

1. Completed on April 1, 2026:
   a green `cargo test -q` run.
2. Completed for the current hot regressions:
   a targeted regression suite for:
   single inserts, batch writes, restart and recovery, mem_pages flush ordering, and worker enable or disable transitions.
3. Partially completed on April 1, 2026:
   a short benchmark comparison for `light zero-worker` vs `throughput worker-on` now exists for the insert path and reports throughput, write p50, write p99, read p50, read p99, peak WAL live bytes, and checkpoint behavior.
   Still missing:
   dedicated `write_batch()` performance coverage in the same format.
4. Completed for the bounded flush hang:
   a brief note on whether the slow path was deliberate emergency behavior or accidental steady-state work.


## Potential Risks And Mitigations

1. Risk:
   pressure simplification may have already hidden a correctness dependency that used to live in an ad hoc branch.
   Mitigation:
   fix failing tests first, then simplify further only behind explicit invariants and reproducible validation.

2. Risk:
   batch simplification may improve hot-path cost while weakening reclaim progress during sustained ingest.
   Mitigation:
   track WAL live bytes, reclaim progress, and emergency-trigger frequency alongside throughput rather than judging only latency.

3. Risk:
   soft or hard mem_pages watermarks may now be conceptually cleaner but operationally wrong for sealing or replay behavior.
   Mitigation:
   validate mem_pages semantics with focused tests before tuning defaults.

4. Risk:
   worker-mode signaling may still be too coarse even with reason bits if the downstream action selection remains checkpoint-heavy.
   Mitigation:
   measure wake reasons, actual worker actions, and no-progress loops separately.

5. Risk:
   dynamic worker transitions may still contain state handoff gaps that do not appear in single-mode testing.
   Mitigation:
   add explicit transition coverage rather than assuming worker-off and worker-on tests are enough.


## Recommended Execution Order

1. Restore correctness for the current failing tests.
2. Audit the remaining write-path and deferred-drain edges for accidental double work.
3. Confirm one shared pressure interpretation across worker-off and worker-on modes.
4. Re-validate mem_pages soft or hard behavior after the correctness fixes.
5. Re-tune defaults only after both correctness and policy shape are stable.
6. Benchmark and document the two intended runtime identities explicitly.
