use bf_tree::{BfTree, Config, WalConfig};
use std::sync::Arc;

fn main() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("test.db");
    let wal_path = dir.path().join("test_wal");

    let mut config = Config::new(db_path.to_str().unwrap(), 64 * 1024 * 1024);
    config.cb_min_record_size(4);
    let mut wal_config = WalConfig::new(wal_path.to_str().unwrap());
    wal_config.segment_size(512 * 1024 * 1024);
    config.enable_write_ahead_log(Arc::new(wal_config));
    config.evict_target_size(64 * 1024);

    let tree = BfTree::with_config(config, None).unwrap();

    for i in 0..1_000_000u64 {
        let key = format!("{:016}", i);
        let value = vec![0u8; 64];
        tree.insert(key.as_bytes(), &value);
    }

    let (leaves, inners) = tree.tree_stats();

    println!("Leaf pages:  {}", leaves);
    println!("Inner nodes: {}", inners);
    println!(
        "Mapping table: {} entries x 16 bytes = {} KB",
        leaves,
        leaves * 16 / 1024
    );
    println!(
        "Inner nodes:   {} x 4096 bytes = {} KB",
        inners,
        inners * 4096 / 1024
    );
    println!(
        "Total index:   {} KB ({:.1} MB)",
        (leaves * 16 + inners * 4096) / 1024,
        (leaves * 16 + inners * 4096) as f64 / 1048576.0
    );

    let db_size = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
    println!("DB file:       {:.1} MB", db_size as f64 / 1048576.0);
}
