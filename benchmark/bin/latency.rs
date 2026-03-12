use benchmark::bench_latency::{LatencyBenchFile, run_latency_bench};
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    let config_str =
        std::fs::read_to_string("bench_latency.toml").expect("Failed to read bench_latency.toml");
    let config: LatencyBenchFile =
        toml::from_str(&config_str).expect("Failed to parse bench_latency.toml");
    run_latency_bench(config.benches);
}
