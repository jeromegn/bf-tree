use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

use bf_tree::{MemPageStore, OpType};

fn populate_store(store: &MemPageStore, num_pages: usize, records_per_page: usize) {
    for page in 0..num_pages {
        for r in 0..records_per_page {
            let key = format!("page{:06}_key{:04}", page, r);
            let value = format!("value_{:08}", page * records_per_page + r);
            // Simulate varying WAL positions — older pages have lower positions
            let wal_pos = (page * 1000 + r) as u64;
            store.upsert(
                page,
                key.as_bytes(),
                value.as_bytes(),
                OpType::Insert,
                wal_pos,
                page as u64,
            );
        }
    }
}

fn bench_select_oldest(c: &mut Criterion) {
    let mut group = c.benchmark_group("select_oldest");

    for &num_pages in &[1_000, 10_000, 50_000, 100_000] {
        let store = MemPageStore::new();
        populate_store(&store, num_pages, 3);

        group.bench_with_input(
            BenchmarkId::new("pages", num_pages),
            &num_pages,
            |b, _| {
                b.iter(|| {
                    black_box(store.select_oldest(256));
                });
            },
        );
    }

    group.finish();
}

fn bench_min_oldest_lsn(c: &mut Criterion) {
    let mut group = c.benchmark_group("min_oldest_lsn");

    for &num_pages in &[1_000, 10_000, 50_000, 100_000] {
        let store = MemPageStore::new();
        populate_store(&store, num_pages, 3);

        group.bench_with_input(
            BenchmarkId::new("pages", num_pages),
            &num_pages,
            |b, _| {
                b.iter(|| {
                    black_box(store.min_oldest_lsn());
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_select_oldest, bench_min_oldest_lsn);
criterion_main!(benches);
