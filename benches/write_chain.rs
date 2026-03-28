use std::sync::Arc;
use std::time::Duration;

use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};

use bf_tree::{BfTree, Config, WalAppendBench, WalConfig, WriteBatch};

const CACHE_SIZE: usize = 64 * 1024 * 1024;
const WAL_BUDGET: usize = 256 * 1024 * 1024;
const WAL_SEGMENT_SIZE: usize = 64 * 1024 * 1024;
const MEM_PAGES_MAX_PAGES: usize = 512 * 1024;
const PRESSURE_WAL_BUDGET: usize = 2 * 1024 * 1024;
const PRESSURE_SEGMENT_SIZE: usize = 1 * 1024 * 1024;
const PRESSURE_WAL_OVERCOMMIT: usize = PRESSURE_SEGMENT_SIZE / 2;

#[derive(Clone, Copy)]
struct BenchInput {
    batch: usize,
    value_size: usize,
}

fn bench_input_name(input: BenchInput) -> String {
    format!("batch{}_value{}", input.batch, input.value_size)
}

fn make_value(value_size: usize) -> Vec<u8> {
    vec![0x5Au8; value_size]
}

fn make_keys(batch: usize) -> Vec<Vec<u8>> {
    (0..batch)
        .map(|i| format!("key_{i:08}").into_bytes())
        .collect()
}

fn make_tree_config(db_path: &str, wal_path: Option<&str>) -> Config {
    let mut config = Config::new(db_path, CACHE_SIZE);
    config.cb_min_record_size(4);
    config.mem_pages_max_pages(MEM_PAGES_MAX_PAGES);
    config.evict_target_size(64 * 1024);

    if let Some(wal_path) = wal_path {
        let mut wal_config = WalConfig::new(wal_path);
        wal_config
            .total_budget(WAL_BUDGET)
            .max_segment_size(WAL_SEGMENT_SIZE);
        config.enable_write_ahead_log(Arc::new(wal_config));
    }

    config
}

fn fill_until_next_append_rotates(bench: &WalAppendBench, key: &[u8], value: &[u8]) -> usize {
    let required = bench.required_bytes_for_insert(key, value);
    let mut appended = 0usize;
    while bench.segment_file_size().saturating_sub(bench.active_len()) > required {
        bench.append_insert(key, value);
        appended += 1;
    }
    appended
}

fn fill_until_next_append_exceeds_budget(
    bench: &WalAppendBench,
    key: &[u8],
    value: &[u8],
) -> (usize, usize) {
    let required = bench.required_bytes_for_insert(key, value);
    let first = bench.append_insert_sample(key, value);
    bench.set_oldest_live_pos(Some(first.wal_pos as u64));

    let mut last_active_wal_pos = first.wal_pos;
    let mut appended = 1usize;
    while bench.used_bytes() + required <= bench.append_limit() {
        let sample = bench.append_insert_sample(key, value);
        last_active_wal_pos = sample.wal_pos;
        appended += 1;
    }

    (appended, last_active_wal_pos)
}

fn bench_wal_append_only(c: &mut Criterion) {
    let mut group = c.benchmark_group("wal_append_only");
    group.sample_size(20);

    for &input in &[
        BenchInput {
            batch: 1_024,
            value_size: 64,
        },
        BenchInput {
            batch: 1_024,
            value_size: 256,
        },
        BenchInput {
            batch: 4_096,
            value_size: 64,
        },
    ] {
        group.throughput(Throughput::Elements(input.batch as u64));
        group.bench_with_input(
            BenchmarkId::new("append_insert", bench_input_name(input)),
            &input,
            |b, &input| {
                b.iter_batched(
                    || {
                        let dir = tempfile::tempdir().unwrap();
                        let wal_path = dir.path().join("bench_wal");
                        let bench =
                            WalAppendBench::new(&wal_path, WAL_BUDGET, Some(WAL_SEGMENT_SIZE));
                        let keys = make_keys(input.batch);
                        let value = make_value(input.value_size);
                        (dir, bench, keys, value)
                    },
                    |(dir, bench, keys, value)| {
                        for key in &keys {
                            bench.append_insert(black_box(key), black_box(&value));
                        }
                        drop(dir);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
    }

    group.finish();
}

fn bench_wal_append_pressure(c: &mut Criterion) {
    let mut group = c.benchmark_group("wal_append_pressure");
    group.sample_size(10);

    for value_size in [64usize, 256usize] {
        let key = b"pressure_key".to_vec();
        let value = make_value(value_size);

        group.bench_with_input(
            BenchmarkId::new("cross_segment", format!("value{value_size}")),
            &value_size,
            |b, _| {
                b.iter_batched(
                    || {
                        let dir = tempfile::tempdir().unwrap();
                        let wal_path = dir.path().join("pressure_wal");
                        let bench = WalAppendBench::new(
                            &wal_path,
                            PRESSURE_WAL_BUDGET,
                            Some(PRESSURE_SEGMENT_SIZE),
                        );
                        let _ = fill_until_next_append_rotates(&bench, &key, &value);
                        (dir, bench)
                    },
                    |(dir, bench)| {
                        black_box(bench.append_insert_sample(black_box(&key), black_box(&value)));
                        drop(dir);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        group.bench_with_input(
            BenchmarkId::new("budget_reclaim", format!("value{value_size}")),
            &value_size,
            |b, _| {
                b.iter_batched(
                    || {
                        let dir = tempfile::tempdir().unwrap();
                        let wal_path = dir.path().join("pressure_wal");
                        let bench = WalAppendBench::new(
                            &wal_path,
                            PRESSURE_WAL_BUDGET,
                            Some(PRESSURE_SEGMENT_SIZE),
                        );
                        let (_appended, last_active_wal_pos) =
                            fill_until_next_append_exceeds_budget(&bench, &key, &value);
                        bench.set_oldest_live_pos(Some(last_active_wal_pos as u64));
                        (dir, bench)
                    },
                    |(dir, bench)| {
                        black_box(bench.append_insert_sample(black_box(&key), black_box(&value)));
                        drop(dir);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        group.bench_with_input(
            BenchmarkId::new("budget_wait", format!("value{value_size}")),
            &value_size,
            |b, _| {
                b.iter_batched(
                    || {
                        let dir = tempfile::tempdir().unwrap();
                        let wal_path = dir.path().join("pressure_wal");
                        let bench = WalAppendBench::new(
                            &wal_path,
                            PRESSURE_WAL_BUDGET,
                            Some(PRESSURE_SEGMENT_SIZE),
                        );
                        let (_appended, last_active_wal_pos) =
                            fill_until_next_append_exceeds_budget(&bench, &key, &value);
                        (dir, bench, last_active_wal_pos)
                    },
                    |(dir, bench, last_active_wal_pos)| {
                        let releaser = {
                            let bench = bench.clone();
                            std::thread::spawn(move || {
                                std::thread::sleep(Duration::from_micros(50));
                                bench.set_oldest_live_pos(Some(last_active_wal_pos as u64));
                            })
                        };
                        let sample = bench.append_insert_sample(black_box(&key), black_box(&value));
                        releaser.join().unwrap();
                        black_box(sample);
                        drop(dir);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
    }

    group.finish();
}

fn bench_wal_append_parallel_pressure(c: &mut Criterion) {
    let mut group = c.benchmark_group("wal_append_parallel_pressure");
    group.sample_size(10);

    const WRITERS: usize = 2;
    const APPENDS_PER_WRITER: usize = 64;

    for value_size in [64usize, 256usize] {
        let key = Arc::new(b"pressure_key".to_vec());
        let value = Arc::new(make_value(value_size));

        for &(name, overcommit) in &[
            ("budget_wait_w2", 0usize),
            ("budget_wait_w2_overcommit", PRESSURE_WAL_OVERCOMMIT),
        ] {
            group.throughput(Throughput::Elements((WRITERS * APPENDS_PER_WRITER) as u64));
            group.bench_with_input(
                BenchmarkId::new(name, format!("value{value_size}")),
                &value_size,
                |b, _| {
                    b.iter_batched(
                        || {
                            let dir = tempfile::tempdir().unwrap();
                            let wal_path = dir.path().join("pressure_wal");
                            let bench = WalAppendBench::new_with_overcommit(
                                &wal_path,
                                PRESSURE_WAL_BUDGET,
                                Some(PRESSURE_SEGMENT_SIZE),
                                overcommit,
                            );
                            let _ = fill_until_next_append_exceeds_budget(&bench, &key, &value);
                            (dir, bench)
                        },
                        |(dir, bench)| {
                            let releaser = {
                                let bench = bench.clone();
                                std::thread::spawn(move || {
                                    for _ in 0..(WRITERS * APPENDS_PER_WRITER + 8) {
                                        std::thread::sleep(Duration::from_micros(50));
                                        let current = bench.current_wal_pos();
                                        bench.set_oldest_live_pos(Some(current));
                                    }
                                })
                            };

                            let mut writers = Vec::with_capacity(WRITERS);
                            for _ in 0..WRITERS {
                                let bench = bench.clone();
                                let key = Arc::clone(&key);
                                let value = Arc::clone(&value);
                                writers.push(std::thread::spawn(move || {
                                    let mut total_wait_ns = 0u64;
                                    let mut total_wait_loops = 0u64;
                                    for _ in 0..APPENDS_PER_WRITER {
                                        let sample = bench.append_insert_sample(
                                            black_box(key.as_slice()),
                                            black_box(value.as_slice()),
                                        );
                                        total_wait_ns += sample.wait_ns;
                                        total_wait_loops += sample.wait_loops;
                                    }
                                    (total_wait_ns, total_wait_loops)
                                }));
                            }

                            let mut total_wait_ns = 0u64;
                            let mut total_wait_loops = 0u64;
                            for writer in writers {
                                let (wait_ns, wait_loops) = writer.join().unwrap();
                                total_wait_ns += wait_ns;
                                total_wait_loops += wait_loops;
                            }
                            releaser.join().unwrap();
                            black_box((total_wait_ns, total_wait_loops));
                            drop(dir);
                        },
                        BatchSize::LargeInput,
                    );
                },
            );
        }
    }

    group.finish();
}

fn bench_tree_insert_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("tree_insert_batch");
    group.sample_size(20);

    for &(name, with_wal) in &[
        ("insert_loop_no_wal", false),
        ("insert_loop_with_wal", true),
        ("write_batch_no_wal", false),
        ("write_batch_with_wal", true),
    ] {
        for &input in &[
            BenchInput {
                batch: 256,
                value_size: 64,
            },
            BenchInput {
                batch: 1_024,
                value_size: 64,
            },
        ] {
            group.throughput(Throughput::Elements(input.batch as u64));
            group.bench_with_input(
                BenchmarkId::new(name, bench_input_name(input)),
                &input,
                |b, &input| {
                    b.iter_batched(
                        || {
                            let dir = tempfile::tempdir().unwrap();
                            let db_path = dir.path().join("bench.db");
                            let wal_path = dir.path().join("bench_wal");
                            let config = if with_wal {
                                make_tree_config(
                                    db_path.to_str().unwrap(),
                                    Some(wal_path.to_str().unwrap()),
                                )
                            } else {
                                make_tree_config(db_path.to_str().unwrap(), None)
                            };
                            let tree = BfTree::with_config(config, None).unwrap();
                            let keys = make_keys(input.batch);
                            let value = make_value(input.value_size);
                            (dir, tree, keys, value)
                        },
                        |(dir, tree, keys, value)| {
                            if name.starts_with("write_batch") {
                                let mut batch = WriteBatch::with_capacity(keys.len());
                                for key in &keys {
                                    batch.insert(key, &value);
                                }
                                tree.write_batch(black_box(batch)).unwrap();
                            } else {
                                for key in &keys {
                                    black_box(tree.insert(black_box(key), black_box(&value)));
                                }
                            }
                            drop(tree);
                            drop(dir);
                        },
                        BatchSize::LargeInput,
                    );
                },
            );
        }
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_wal_append_only,
    bench_wal_append_pressure,
    bench_wal_append_parallel_pressure,
    bench_tree_insert_batch
);
criterion_main!(benches);
