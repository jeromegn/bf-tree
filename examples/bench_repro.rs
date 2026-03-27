//! Reproduces the rust-storage-bench ingestion path with BfTree + WAL.
//! Run: cargo run --release --example bench_repro

use bf_tree::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
    // --- Match benchmark's BfTree setup exactly ---
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path()).unwrap();

    let file_path = dir.path().join("bf_tree.db");
    let file_path_str = file_path.to_str().unwrap();

    let cache_size: usize = (64 * 1024 * 1024_u64 as usize).next_power_of_two();
    let mut config = Config::new(file_path_str, cache_size);

    let wal_path = dir.path().join("bf_tree_wal");
    let mut wal_config = WalConfig::new(wal_path.to_str().unwrap());
    wal_config.segment_size(64 * 1024 * 1024); // 64 MiB
                                               // flush_interval left at default (1ms) — same as benchmark with the line commented out
    config.enable_write_ahead_log(Arc::new(wal_config));
    config.evict_target_size(64 * 1024); // 64KB for high-concurrency

    let tree = Arc::new(BfTree::with_config(config, None).unwrap());

    // --- Background thread 1: eviction ---
    {
        let tree = Arc::clone(&tree);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(10));
            tree.evict();
        });
    }

    // --- Background thread 2: flush/checkpoint/reporting ---
    {
        let tree = Arc::clone(&tree);
        std::thread::spawn(move || {
            let start = Instant::now();
            let mut tick = 0u64;
            loop {
                std::thread::sleep(Duration::from_millis(50));
                tick += 1;

                if let Some(ref mem_pages) = tree.mem_pages {
                    if mem_pages.total_bytes() > 64 * 1024 * 1024 {
                        let pages = mem_pages.page_count();
                        let bytes = mem_pages.total_bytes();
                        let t = Instant::now();
                        let (flushed, _) = tree.flush_mem_pages(usize::MAX);
                        tree.sync_data();
                        eprintln!(
                            "flushed {flushed}/{pages} pages, {:.1}MB in {:?}",
                            bytes as f64 / 1048576.0,
                            t.elapsed()
                        );
                    }
                }

                tree.checkpoint(64);

                if tick % 100 == 0 {
                    if let Some(ref mem_pages) = tree.mem_pages {
                        eprintln!(
                            "mem_pages: {:.1}MB/{} (time: {:?})",
                            mem_pages.total_bytes() as f64 / 1048576.0,
                            mem_pages.page_count(),
                            start.elapsed()
                        );
                    }
                }
            }
        });
    }

    // --- Ingest: match benchmark (1M items, 8 threads for read-write phase) ---
    let total = 1_000_000u64;
    let value = vec![42u8; 64]; // --value-size 64

    // Debug: check how many unique pages exist after ingestion
    eprintln!("Starting ingestion of {total} items (single-threaded, then 8-thread read-write)...");
    let start = Instant::now();
    let count = std::sync::atomic::AtomicU64::new(0);

    // Single-threaded ingestion (matching benchmark's ingest())
    // Keys: u64 big-endian bytes (8 bytes), matching x.to_be_bytes()
    for i in 0..total {
        let key = (i as u64).to_be_bytes();
        tree.insert(&key, &value);
        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let c = count.load(std::sync::atomic::Ordering::Relaxed);
        if c % 100_000 == 0 {
            eprintln!(
                "Ingested {c}/{total} in {:?} ({:.0} ops/sec)",
                start.elapsed(),
                c as f64 / start.elapsed().as_secs_f64()
            );
        }
    }

    let final_count = count.load(std::sync::atomic::Ordering::Relaxed);
    if let Some(ref mem_pages) = tree.mem_pages {
        eprintln!(
            "After ingestion: mem_pages={:.1}MB/{} pages",
            mem_pages.total_bytes() as f64 / 1048576.0,
            mem_pages.page_count(),
        );
    }
    eprintln!(
        "Done! Ingested {final_count} items in {:?} ({:.0} ops/sec)",
        start.elapsed(),
        final_count as f64 / start.elapsed().as_secs_f64()
    );
}
