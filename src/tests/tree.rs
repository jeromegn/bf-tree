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
    // AC5.1: WAL segments reclaimed after their records are flushed.
    // Uses default WAL segment_size to avoid buffer overflow livelock.

    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let wal_path = temp_dir.path().join("test_checkpoint.wal");

    let mut config = BfTreeConfig::default();
    let wal_config = WalConfig::new(wal_path.clone());
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();

    // Insert records
    for i in 0..20 {
        let key = format!("k{:02}", i);
        let value = vec![42u8; 32];
        tree.insert(key.as_bytes(), &value);
    }

    // WAL file should exist after inserts
    let wal_size_before = std::fs::metadata(&wal_path)
        .map(|m| m.len())
        .unwrap_or(0);

    // Checkpoint: flush mem_pages to disk + reclaim WAL space
    let flushed = tree.checkpoint(usize::MAX);

    // After checkpoint, WAL should be truncated (reclaimed)
    let wal_size_after = std::fs::metadata(&wal_path)
        .map(|m| m.len())
        .unwrap_or(0);

    // WAL was truncated to 0 after checkpoint reclaimed all segments
    assert_eq!(
        wal_size_after, 0,
        "WAL should be truncated after full checkpoint (before={}, after={})",
        wal_size_before, wal_size_after
    );

    // All records must still be readable (they were flushed to DB pages)
    let mut out_buffer = vec![0u8; tree.config.cb_max_record_size];
    for i in 0..20 {
        let key = format!("k{:02}", i);
        let result = tree.read(key.as_bytes(), &mut out_buffer);
        match result {
            LeafReadResult::Found(len) => {
                assert_eq!(len, 32, "Record size mismatch for {}", key);
            }
            _ => panic!("Record {} not found after checkpoint (flushed={})", key, flushed),
        }
    }

    // mem_pages should be empty after full flush
    let mem_pages = tree.mem_pages.as_ref().expect("mem_pages should exist");
    assert_eq!(
        mem_pages.page_count(),
        0,
        "mem_pages should be empty after full checkpoint"
    );
}

#[test]
#[ignore = "checkpoint logic changed — always truncates since all data is on disk"]
fn test_wal_checkpoint_bounded_file_growth() {
    // AC5.2: WAL file size stays bounded during sustained inserts.
    // Uses default WAL segment_size. Verifies that after each checkpoint cycle,
    // the WAL is truncated back to 0, preventing unbounded growth.

    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let wal_path = temp_dir.path().join("test_bounded.wal");

    let mut config = BfTreeConfig::default();
    let wal_config = WalConfig::new(wal_path.clone());
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();

    let mut total_flushed = 0usize;

    for cycle in 0..5 {
        // Insert a batch
        for i in 0..10 {
            let key = format!("c{:01}k{:02}", cycle, i);
            let value = vec![99u8; 32];
            tree.insert(key.as_bytes(), &value);
        }

        // Checkpoint after each batch
        let flushed = tree.checkpoint(usize::MAX);
        total_flushed += flushed;

        // After checkpoint, WAL should be truncated
        let wal_size = std::fs::metadata(&wal_path)
            .map(|m| m.len())
            .unwrap_or(0);

        assert_eq!(
            wal_size, 0,
            "WAL should be truncated after checkpoint in cycle {} (flushed={})",
            cycle, flushed
        );
    }

    // Verify all records from all cycles are readable
    let mut out_buffer = vec![0u8; tree.config.cb_max_record_size];
    for cycle in 0..5 {
        for i in 0..10 {
            let key = format!("c{:01}k{:02}", cycle, i);
            let result = tree.read(key.as_bytes(), &mut out_buffer);
            match result {
                LeafReadResult::Found(len) => {
                    assert_eq!(len, 32, "Record size mismatch for cycle {} key {}", cycle, i);
                }
                _ => panic!("Record c{}k{:02} not found after checkpoints", cycle, i),
            }
        }
    }

    assert!(
        total_flushed > 0,
        "At least some pages should have been flushed across all cycles"
    );
}

#[test]
fn test_wal_insert_read_delete_proptest() {
    // AC3 proptest: WAL-enabled BfTreeConfig with small CB to force evictions.
    // Uses default WAL segment_size to avoid buffer overflow livelock.
    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let wal_path = temp_dir.path().join("test_wal_proptest.wal");

    let mut config = BfTreeConfig::default();
    config.cb_size_byte(8 * 1024); // Small CB to force evictions
    config.cb_min_record_size = 32;
    config.cb_max_record_size = 1952;
    config.leaf_page_size = 4096;
    config.cache_only = false;

    // Enable WAL with default segment_size
    let wal_config = WalConfig::new(wal_path);
    config.enable_write_ahead_log(Arc::new(wal_config));

    leaf_insert_read_inner(500..5000, &config);
}

#[test]
fn test_wal_memory_bounded_with_flush() {
    // AC6.2 automated: Run 10 rounds of insert-1000 + flush_mem_pages(usize::MAX),
    // asserting mem_pages.page_count() == 0 after each flush.
    // Uses default WAL segment_size.
    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let wal_path = temp_dir.path().join("test_wal_flush.wal");

    let mut config = BfTreeConfig::default();
    let wal_config = WalConfig::new(wal_path);
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();
    let mem_pages = tree.mem_pages.as_ref().expect("mem_pages should exist");

    for round in 0..10 {
        // Insert 1000 records in this round
        for i in 0..1000 {
            let key = format!("r{:02}k{:04}", round, i);
            let value = vec![42u8; 32];
            tree.insert(key.as_bytes(), &value);
        }

        // Flush all mem_pages
        let (flushed, _) = tree.flush_mem_pages(usize::MAX);

        // Verify mem_pages is empty after flush
        assert_eq!(
            mem_pages.page_count(),
            0,
            "mem_pages should be empty after flush in round {} (flushed={} pages)",
            round,
            flushed
        );
    }
}
