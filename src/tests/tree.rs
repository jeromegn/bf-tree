// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::hint::black_box;
use std::{collections::HashMap, ops::Range};

use crate::nodes::leaf_node::LeafReadResult;
use crate::{BfTree, Config as BfTreeConfig};
use proptest::{
    prelude::*,
    test_runner::{Config, TestRunner},
};
use proptest_derive::Arbitrary;

#[derive(Clone, Arbitrary, Debug)]
enum TreeOp {
    Insert,
    Delete,
    Read,
}

fn tree_insert_read_delete_scan(
    input: Vec<(Vec<u8>, Vec<u8>, TreeOp)>,
    bf_tree_config: BfTreeConfig,
) {
    let mut model = HashMap::<Vec<u8>, Vec<u8>>::new();
    let tree = BfTree::with_config(bf_tree_config, None).unwrap();

    let mut out_buffer = vec![0u8; tree.config.cb_max_record_size]; // Buffer for reading from tree

    let mut current_idx = 0;

    for (k, v, op) in input.iter() {
        match op {
            TreeOp::Insert => {
                tree.insert(k, v);
                model.insert(k.to_owned(), v.to_owned());
            }
            TreeOp::Delete => {
                let _ = tree.delete(k);
                model.remove(k);
            }
            TreeOp::Read => {
                let rt = tree.read(k, &mut out_buffer);
                match model.get(k) {
                    Some(model_v) => match rt {
                        LeafReadResult::Found(v) => {
                            assert_eq!(model_v.len(), v as usize);
                            assert_eq!(&out_buffer[0..model_v.len()], model_v);
                        }
                        _ => {
                            if !tree.cache_only {
                                panic!("Missing key");
                            }
                        }
                    },
                    None => match rt {
                        LeafReadResult::Found(_) => {
                            panic!("Phantom key");
                        }
                        _ => {}
                    },
                }
            }
        }
        current_idx += 1;
    }
    black_box(current_idx);
}

fn leaf_insert_read_inner(len_range: Range<usize>, bf_tree_config: &BfTreeConfig) {
    let config = Config {
        cases: 1,
        max_local_rejects: 1,
        max_global_rejects: 1,
        source_file: Some("src/tests/tree.rs"),
        verbose: 0,
        ..Config::default()
    };

    let strategy = if bf_tree_config.cb_min_record_size <= bf_tree_config.cb_max_record_size - 16 {
        proptest::collection::vec(
            (
                proptest::collection::vec(any::<u8>(), 1..16), // Key
                proptest::collection::vec(
                    any::<u8>(),
                    bf_tree_config.cb_min_record_size..(bf_tree_config.cb_max_record_size - 16),
                ), // Value
                any::<TreeOp>(),
            ),
            len_range, // Length of the list
        )
    } else {
        proptest::collection::vec(
            (
                proptest::collection::vec(any::<u8>(), 16), // Key
                proptest::collection::vec(any::<u8>(), bf_tree_config.cb_max_record_size - 16), // Value
                any::<TreeOp>(),
            ),
            len_range, // Length of the list
        )
    };

    let test = |input: Vec<(Vec<u8>, Vec<u8>, TreeOp)>| {
        tree_insert_read_delete_scan(input, bf_tree_config.clone());
        Ok(())
    };

    let mut runner = TestRunner::new(config);
    runner.run(&strategy, test).expect("Test Failed");
}

#[test]
fn test_tree_insert_read_1() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 3072;
    config.cb_max_record_size = 3072;
    config.leaf_page_size = 8192;
    config.cache_only = true;

    leaf_insert_read_inner(1000..10000, &config);
}

#[test]
fn test_tree_insert_read_2() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 32;
    config.cb_max_record_size = 2016;
    config.leaf_page_size = 4096;
    config.cache_only = true;

    leaf_insert_read_inner(500..5000, &config);
}

#[test]
fn test_tree_insert_read_3() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 64;
    config.cb_max_record_size = 2016;
    config.leaf_page_size = 4096;
    config.cache_only = true;

    leaf_insert_read_inner(1000..10000, &config);
}

#[test]
fn test_tree_insert_read_4() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 64;
    config.cb_max_record_size = 2048;
    config.leaf_page_size = 16384;
    config.cache_only = false;

    leaf_insert_read_inner(500..5000, &config);
}

#[test]
fn test_tree_insert_read_5() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 64;
    config.cb_max_record_size = 2048;
    config.leaf_page_size = 16384;
    config.cache_only = false;

    leaf_insert_read_inner(1000..10000, &config);
}

#[test]
fn test_tree_insert_read_6() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 11268;
    config.cb_max_record_size = 11268;
    config.leaf_page_size = 32768;
    config.cache_only = false;

    leaf_insert_read_inner(500..5000, &config);
}

#[test]
fn test_tree_insert_read_7() {
    let mut config = BfTreeConfig::default();
    config.cb_size_byte(8 * 1024);
    config.cb_min_record_size = 32;
    config.cb_max_record_size = 1952;
    config.leaf_page_size = 4096;
    config.cache_only = false;

    leaf_insert_read_inner(1000..10000, &config);
}

#[test]
fn test_tree_insert_read_8() {
    let mut config = BfTreeConfig::default();
    config.cb_size_byte(16 * 1024);
    config.cb_min_record_size = 32;
    config.cb_max_record_size = 1952;
    config.leaf_page_size = 4096;
    config.cache_only = true;

    leaf_insert_read_inner(1000..10000, &config);
}

#[test]
fn test_tree_insert_read_9() {
    let mut config = BfTreeConfig::default();
    config.cb_size_byte(16 * 1024);
    config.cb_min_record_size = 2028;
    config.cb_max_record_size = 2028;
    config.leaf_page_size = 4096;
    config.cache_only = true;

    leaf_insert_read_inner(1000..10000, &config);
}

#[test]
fn test_wal_checkpoint_reclaims_space() {
    // Test that checkpoint reclaims space when all records are flushed.
    // This verifies AC5.1: WAL segments are reclaimed after their records are flushed.

    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("test_checkpoint.db");
    let wal_path = temp_dir.path().join("test_checkpoint.wal");

    // Create tree with WAL enabled, small WAL segment size for easier testing
    let mut config = BfTreeConfig::default();
    config.cache_only = false;
    config.file_path = db_path.clone();
    config.storage_backend = crate::StorageBackend::Std;

    // Configure WAL with small segment size
    let mut wal_config = WalConfig::new(wal_path.clone());
    wal_config.segment_size = 16384; // Small segment size
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();

    // Insert initial batch of records
    let num_batches = 3;
    let records_per_batch = 20;
    for batch in 0..num_batches {
        for i in 0..records_per_batch {
            let key = format!("key_{:04}_{:04}", batch, i);
            let value = vec![42u8; 256]; // Small values
            tree.insert(key.as_bytes(), &value);
        }

        // Checkpoint after each batch
        let flushed = tree.checkpoint(usize::MAX);
        assert!(flushed > 0 || batch == 0, "Expected pages to be flushed in batch {}", batch);
    }

    // Verify all records are still readable after checkpoints
    let mut out_buffer = vec![0u8; tree.config.cb_max_record_size];
    for batch in 0..num_batches {
        for i in 0..records_per_batch {
            let key = format!("key_{:04}_{:04}", batch, i);
            let result = tree.read(key.as_bytes(), &mut out_buffer);
            match result {
                LeafReadResult::Found(len) => {
                    assert_eq!(len, 256, "Record size mismatch for {}", key);
                    assert_eq!(&out_buffer[0..256], vec![42u8; 256].as_slice());
                }
                _ => panic!("Record {} not found after checkpoint", key),
            }
        }
    }

    // Check that WAL file size is bounded (not growing linearly)
    let final_wal_size = std::fs::metadata(&wal_path)
        .map(|m| m.len())
        .unwrap_or(0);

    // The WAL file should exist and have some data, but not grow indefinitely
    // With checkpoints, file should be much smaller than without
    assert!(final_wal_size > 0, "WAL file should have data");
    assert!(
        final_wal_size < (num_batches * records_per_batch * 600) as u64,
        "WAL file size {} should be bounded (not linear growth)",
        final_wal_size
    );
}

#[test]
fn test_wal_checkpoint_bounded_file_growth() {
    // Test that WAL file size stays bounded during sustained insert + checkpoint cycles.
    // This verifies AC5.2: WAL file size stays bounded during sustained inserts.

    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("test_bounded_growth.db");
    let wal_path = temp_dir.path().join("test_bounded_growth.wal");

    let mut config = BfTreeConfig::default();
    config.cache_only = false;
    config.file_path = db_path.clone();
    config.storage_backend = crate::StorageBackend::Std;

    // Configure WAL with small segment size
    let mut wal_config = WalConfig::new(wal_path.clone());
    wal_config.segment_size = 8192; // Small segment
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();

    // Track WAL file size across multiple checkpoint cycles
    let mut max_wal_size = 0u64;

    for cycle in 0..5 {
        // Insert a batch and checkpoint
        for i in 0..15 {
            let key = format!("cycle_{:02}_key_{:04}", cycle, i);
            let value = vec![99u8; 128];
            tree.insert(key.as_bytes(), &value);
        }

        let flushed = tree.checkpoint(usize::MAX);

        let wal_size = std::fs::metadata(&wal_path)
            .map(|m| m.len())
            .unwrap_or(0);

        max_wal_size = max_wal_size.max(wal_size);

        // After checkpoint, file should be relatively small
        // (truncated after all records are flushed)
        println!("Cycle {}: flushed={}, wal_size={}", cycle, flushed, wal_size);
    }

    // The maximum WAL file size should be much smaller than
    // (total_records * avg_record_size)
    let total_records = 5 * 15;
    let avg_record_size = 128 + 64; // value + overhead
    let if_unbounded = (total_records * avg_record_size) as u64;

    assert!(
        max_wal_size < if_unbounded,
        "WAL file growth should be bounded: max_size={}, unbounded_would_be={}",
        max_wal_size,
        if_unbounded
    );
}
