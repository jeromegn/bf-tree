use std::sync::Arc;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

use bf_tree::{BfTree, Config, WalConfig};

fn make_config(db_path: &str, wal_path: &str, wal_size: usize) -> Config {
    let mut config = Config::new(db_path, 64 * 1024 * 1024);
    config.cb_min_record_size(4);
    let mut wal_config = WalConfig::new(wal_path);
    wal_config.segment_size(wal_size);
    config.enable_write_ahead_log(Arc::new(wal_config));
    config
}

fn bench_full_wal_recovery(c: &mut Criterion) {
    let mut group = c.benchmark_group("full_wal_recovery");
    group.sample_size(10);

    for &num_entries in &[1_000, 10_000, 100_000, 1_000_000] {
        group.bench_with_input(
            BenchmarkId::new("entries", num_entries),
            &num_entries,
            |b, &n| {
                b.iter_with_setup(
                    || {
                        let dir = tempfile::tempdir().unwrap();
                        let db_path = dir.path().join("bench.db");
                        let wal_path = dir.path().join("bench_wal");
                        let wal_size = (n * 128).max(4 * 1024 * 1024);

                        {
                            let config = make_config(
                                db_path.to_str().unwrap(),
                                wal_path.to_str().unwrap(),
                                wal_size,
                            );
                            let tree = BfTree::with_config(config, None).unwrap();
                            for i in 0..n {
                                let key = format!("key_{:010}", i);
                                let value = format!("value_{:010}_{:050}", i, i);
                                tree.insert(key.as_bytes(), value.as_bytes());
                            }
                            // No persist — full WAL recovery on reopen
                        }

                        (dir, db_path, wal_path, wal_size)
                    },
                    |(dir, db_path, wal_path, wal_size)| {
                        let config = make_config(
                            db_path.to_str().unwrap(),
                            wal_path.to_str().unwrap(),
                            wal_size,
                        );
                        let tree = black_box(BfTree::with_config(config, None).unwrap());
                        drop(tree);
                        drop(dir);
                    },
                );
            },
        );
    }

    group.finish();
}

fn bench_snapshot_restart(c: &mut Criterion) {
    let mut group = c.benchmark_group("snapshot_restart");
    group.sample_size(10);

    for &num_entries in &[1_000, 10_000, 100_000, 1_000_000] {
        group.bench_with_input(
            BenchmarkId::new("entries", num_entries),
            &num_entries,
            |b, &n| {
                b.iter_with_setup(
                    || {
                        let dir = tempfile::tempdir().unwrap();
                        let db_path = dir.path().join("bench.db");
                        let wal_path = dir.path().join("bench_wal");
                        let wal_size = (n * 128).max(4 * 1024 * 1024);

                        {
                            let config = make_config(
                                db_path.to_str().unwrap(),
                                wal_path.to_str().unwrap(),
                                wal_size,
                            );
                            let tree = BfTree::with_config(config, None).unwrap();
                            for i in 0..n {
                                let key = format!("key_{:010}", i);
                                let value = format!("value_{:010}_{:050}", i, i);
                                tree.insert(key.as_bytes(), value.as_bytes());
                            }
                            // Persist — snapshot written, fast restart on reopen
                            tree.persist();
                        }

                        (dir, db_path, wal_path, wal_size)
                    },
                    |(dir, db_path, wal_path, wal_size)| {
                        let config = make_config(
                            db_path.to_str().unwrap(),
                            wal_path.to_str().unwrap(),
                            wal_size,
                        );
                        let tree = black_box(BfTree::with_config(config, None).unwrap());
                        drop(tree);
                        drop(dir);
                    },
                );
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_full_wal_recovery, bench_snapshot_restart);
criterion_main!(benches);
