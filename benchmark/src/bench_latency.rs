use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bf_tree::BfTree;
use hdrhistogram::Histogram;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde::Deserialize;

use crate::bench_e2e::install_value_to_buffer;
use crate::common::{Distribution, Sampler};

#[derive(Debug, Clone, Deserialize)]
pub struct LatencyWorkloadMix {
    pub read: u64,
    pub update: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LatencyBenchConfig {
    pub name: String,
    pub threads: Vec<usize>,
    pub warmup_secs: u64,
    pub measure_secs: u64,
    pub record_cnt: usize,
    pub memory_size_mb: usize,
    pub key_len: usize,
    pub distribution: String,
    pub workload_mix: LatencyWorkloadMix,
    pub read_promotion_rate: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LatencyBenchFile {
    #[serde(rename = "LatencyBench")]
    pub benches: Vec<LatencyBenchConfig>,
}

struct ThreadResult {
    read_hist: Histogram<u64>,
    write_hist: Histogram<u64>,
    ops: u64,
}

fn parse_distribution(s: &str) -> Distribution {
    if s == "Uniform" {
        Distribution::Uniform
    } else if let Some(rest) = s.strip_prefix("Zipf_") {
        let skew: f64 = rest.parse().expect("bad Zipf skew");
        Distribution::Zipf(skew)
    } else if let Some(rest) = s.strip_prefix("HotSpot_") {
        let skew: f64 = rest.parse().expect("bad HotSpot skew");
        Distribution::HotSpot(skew)
    } else {
        panic!("Unknown distribution: {s}");
    }
}

fn run_single(config: &LatencyBenchConfig, thread_count: usize) {
    let memory_size = config.memory_size_mb * 1024 * 1024;
    assert!(config.key_len % 8 == 0, "key_len must be multiple of 8");

    let dir = tempfile::tempdir().expect("failed to create tempdir");
    let file_path = dir.path().join("bench_data");

    let mut bf_config = bf_tree::Config::new(file_path.to_str().unwrap(), memory_size);
    bf_config.read_promotion_rate(config.read_promotion_rate);
    let tree = Arc::new(BfTree::with_config(bf_config, None).unwrap());

    // Load phase
    let load_threads = thread_count.max(4);
    let records_per_thread = config.record_cnt / load_threads;
    assert_eq!(config.record_cnt % load_threads, 0, "record_cnt must be divisible by load thread count");

    let load_start = Instant::now();
    std::thread::scope(|s| {
        for t in 0..load_threads {
            let tree = &tree;
            let key_len = config.key_len;
            s.spawn(move || {
                let mut buffer = vec![0usize; key_len / 8];
                let start = t * records_per_thread;
                let end = start + records_per_thread;
                for i in start..end {
                    let key = install_value_to_buffer(&mut buffer, i);
                    tree.insert(key, key);
                }
            });
        }
    });
    let load_elapsed = load_start.elapsed();
    eprintln!(
        "  loaded {} records in {:.2}s ({:.0} ops/s)",
        config.record_cnt,
        load_elapsed.as_secs_f64(),
        config.record_cnt as f64 / load_elapsed.as_secs_f64()
    );

    let dist = parse_distribution(&config.distribution);
    let read_pct = config.workload_mix.read;
    let running = Arc::new(AtomicBool::new(false));
    let measuring = Arc::new(AtomicBool::new(false));

    // Benchmark phase
    let results: Vec<ThreadResult> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..thread_count)
            .map(|tid| {
                let tree = Arc::clone(&tree);
                let running = Arc::clone(&running);
                let measuring = Arc::clone(&measuring);
                let sampler = Sampler::from(&dist, 0..config.record_cnt);
                let key_len = config.key_len;

                s.spawn(move || {
                    let mut rng = SmallRng::seed_from_u64(tid as u64 + 42);
                    let mut key_buffer = vec![0usize; key_len / 8];
                    let mut value_buffer = vec![0u8; key_len];

                    // Histograms: 1ns to 10s range, 3 significant digits
                    let mut read_hist =
                        Histogram::<u64>::new_with_bounds(1, 10_000_000_000, 3).unwrap();
                    let mut write_hist =
                        Histogram::<u64>::new_with_bounds(1, 10_000_000_000, 3).unwrap();
                    let mut ops = 0u64;

                    // Spin until told to start
                    while !running.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }

                    while running.load(Ordering::Relaxed) {
                        let key_id = sampler.sample(&mut rng);
                        let key = install_value_to_buffer(&mut key_buffer, key_id);

                        let is_read = rand::Rng::random_range(&mut rng, 0u64..100) < read_pct;

                        let start = Instant::now();
                        if is_read {
                            let _ = tree.read(key, &mut value_buffer);
                        } else {
                            tree.insert(key, key);
                        }
                        let elapsed_ns = start.elapsed().as_nanos() as u64;

                        if measuring.load(Ordering::Relaxed) {
                            if is_read {
                                let _ = read_hist.record(elapsed_ns);
                            } else {
                                let _ = write_hist.record(elapsed_ns);
                            }
                            ops += 1;
                        }
                    }

                    ThreadResult {
                        read_hist,
                        write_hist,
                        ops,
                    }
                })
            })
            .collect();

        // Signal start
        running.store(true, Ordering::Release);

        // Warmup
        std::thread::sleep(Duration::from_secs(config.warmup_secs));

        // Start measuring
        measuring.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_secs(config.measure_secs));

        // Stop
        running.store(false, Ordering::Release);

        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Merge histograms
    let mut read_hist = Histogram::<u64>::new_with_bounds(1, 10_000_000_000, 3).unwrap();
    let mut write_hist = Histogram::<u64>::new_with_bounds(1, 10_000_000_000, 3).unwrap();
    let mut total_ops = 0u64;

    for r in &results {
        read_hist.add(&r.read_hist).unwrap();
        write_hist.add(&r.write_hist).unwrap();
        total_ops += r.ops;
    }

    let throughput = total_ops as f64 / config.measure_secs as f64;

    println!("  throughput: {throughput:.0} ops/s ({thread_count} threads)");
    println!();

    if read_hist.len() > 0 {
        print_histogram("  READ ", &read_hist);
    }
    if write_hist.len() > 0 {
        print_histogram("  WRITE", &write_hist);
    }
    println!();
}

fn format_ns(ns: u64) -> String {
    if ns < 1_000 {
        format!("{ns}ns")
    } else if ns < 1_000_000 {
        format!("{:.1}us", ns as f64 / 1_000.0)
    } else if ns < 1_000_000_000 {
        format!("{:.2}ms", ns as f64 / 1_000_000.0)
    } else {
        format!("{:.2}s", ns as f64 / 1_000_000_000.0)
    }
}

fn print_histogram(label: &str, hist: &Histogram<u64>) {
    println!(
        "{label}  n={:<10} min={:<10} mean={:<10} p50={:<10} p90={:<10} p99={:<10} p999={:<10} p9999={:<10} max={}",
        hist.len(),
        format_ns(hist.min()),
        format_ns(hist.mean() as u64),
        format_ns(hist.value_at_percentile(50.0)),
        format_ns(hist.value_at_percentile(90.0)),
        format_ns(hist.value_at_percentile(99.0)),
        format_ns(hist.value_at_percentile(99.9)),
        format_ns(hist.value_at_percentile(99.99)),
        format_ns(hist.max()),
    );
}

pub fn run_latency_bench(configs: Vec<LatencyBenchConfig>) {
    for config in &configs {
        for &thread_count in &config.threads {
            println!(
                "=== {} ({}t, {}r/{}w, {}MB, {} records, dist={}) ===",
                config.name,
                thread_count,
                config.workload_mix.read,
                config.workload_mix.update,
                config.memory_size_mb,
                config.record_cnt,
                config.distribution,
            );
            run_single(config, thread_count);
        }
    }
}
