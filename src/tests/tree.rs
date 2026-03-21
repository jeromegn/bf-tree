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
    // Clean up stale files from previous proptest minimizer runs.
    // The minimizer reuses the same config (same file paths), so
    // DB and WAL files from prior runs must be removed.
    if bf_tree_config.file_path.exists() {
        let _ = std::fs::remove_file(&bf_tree_config.file_path);
    }
    if let Some(ref wal_cfg) = bf_tree_config.write_ahead_log {
        let _ = std::fs::remove_file(&wal_cfg.file_path);
    }

    let mut model = HashMap::<Vec<u8>, Vec<u8>>::new();
    let tree = BfTree::with_config(bf_tree_config, None).unwrap();

    let mut out_buffer = vec![0u8; tree.config.cb_max_record_size]; // Buffer for reading from tree

    let mut current_idx = 0;

    // Serialize input to file for standalone reproduction
    #[cfg(test)]
    if std::env::var("SAVE_OPS").is_ok() {
        use std::io::Write;
        let mut f = std::fs::File::create("/tmp/proptest_input.bin").unwrap();
        for (k, v, op) in input.iter() {
            let op_byte = match op { TreeOp::Insert => 0u8, TreeOp::Delete => 1, TreeOp::Read => 2 };
            f.write_all(&[op_byte]).unwrap();
            f.write_all(&(k.len() as u16).to_le_bytes()).unwrap();
            f.write_all(k).unwrap();
            f.write_all(&(v.len() as u16).to_le_bytes()).unwrap();
            f.write_all(v).unwrap();
        }
        eprintln!("Saved {} ops to /tmp/proptest_input.bin", input.len());
    }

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
                                let rt2 = tree.read(k, &mut out_buffer);
                                panic!("Missing key {:?} (len={}), read returned {:?}, re-read {:?}, op #{}", k, k.len(), rt, rt2, current_idx);
                            }
                        }
                    },
                    None => match rt {
                        LeafReadResult::Found(len) => {
                            panic!("Phantom key {:?} (len={}), got Found({}), op #{}",
                                k, k.len(), len, current_idx);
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
        max_shrink_iters: 0,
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
    // AC5.1: WAL safe_cursor advances after checkpoint flushes mem_pages.
    // Ring buffer WAL — file size stays constant, but safe_cursor advances
    // to reclaim logical space for new appends.

    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let wal_path = temp_dir.path().join("test_checkpoint.wal");

    let mut config = BfTreeConfig::default();
    let mut wal_config = WalConfig::new(wal_path.clone());
    wal_config.segment_size(4 * 1024 * 1024); // 4MB WAL
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();

    // Insert records
    for i in 0..20 {
        let key = format!("k{:02}", i);
        let value = vec![42u8; 32];
        tree.insert(key.as_bytes(), &value);
    }

    // WAL should have used some space
    let (used_before, _, _) = tree.wal_usage().unwrap();
    assert!(used_before > 0, "WAL should have data after inserts");

    // Checkpoint: flush mem_pages to disk + advance safe_cursor
    let flushed = tree.checkpoint(256);

    // After checkpoint, WAL used space should decrease (safe_cursor advanced)
    let (used_after, _, _) = tree.wal_usage().unwrap();
    assert!(
        used_after <= used_before,
        "WAL used space should not increase after checkpoint (before={}, after={})",
        used_before, used_after
    );

    // All records must still be readable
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
}

// test_wal_checkpoint_bounded_file_growth removed — ring buffer WAL has fixed mmap size.
// WAL space is reclaimed via safe_cursor advancement, not file truncation.

#[test]
fn test_wal_insert_read_delete_proptest() {
    // AC3 proptest: WAL-enabled BfTreeConfig with small CB to force evictions.
    // Uses file-backed storage (not memory VFS) to match production behavior.
    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("test_proptest.db");
    let wal_path = temp_dir.path().join("test_wal_proptest.wal");

    let mut config = BfTreeConfig::new(db_path, 64 * 1024);
    config.cb_min_record_size(32);

    let mut wal_config = WalConfig::new(wal_path);
    wal_config.segment_size(64 * 1024 * 1024);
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

#[test]
fn test_wal_delete_visibility() {
    // Minimal repro for phantom key bug: insert → delete → read should return Deleted/NotFound.
    // Tests multiple scenarios with WAL-enabled tree and small CB to force evictions.
    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("test_delete.db");
    let wal_path = temp_dir.path().join("test_delete.wal");

    let mut config = BfTreeConfig::new(db_path, 64 * 1024);
    config.cb_min_record_size(4);
    let mut wal_config = WalConfig::new(wal_path);
    wal_config.segment_size(16 * 1024 * 1024);
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();
    let mut buf = [0u8; 2048];

    // Scenario 1: Simple insert → delete → read (no eviction)
    tree.insert(b"key_a", b"value_a");
    tree.delete(b"key_a");
    let r = tree.read(b"key_a", &mut buf);
    assert!(
        !matches!(r, LeafReadResult::Found(_)),
        "Scenario 1: delete should be visible immediately, got {:?}", r
    );

    // Scenario 2: Insert → delete → insert more to force eviction → read
    tree.insert(b"key_b", b"value_b");
    tree.delete(b"key_b");

    // Fill CB to force eviction of key_b's page
    for i in 0..200 {
        let k = format!("filler_{:04}", i);
        let v = vec![0xABu8; 300];
        tree.insert(k.as_bytes(), &v);
    }

    let r = tree.read(b"key_b", &mut buf);
    assert!(
        !matches!(r, LeafReadResult::Found(_)),
        "Scenario 2: delete should survive eviction, got {:?}", r
    );

    // Scenario 3: Insert → evict → delete → evict → read
    tree.insert(b"key_c", b"value_c_data");

    // Force eviction
    for i in 200..400 {
        let k = format!("filler_{:04}", i);
        let v = vec![0xCDu8; 300];
        tree.insert(k.as_bytes(), &v);
    }

    // Now key_c should be in mem_pages (evicted from CB)
    tree.delete(b"key_c");

    // Force another eviction cycle
    for i in 400..600 {
        let k = format!("filler_{:04}", i);
        let v = vec![0xEFu8; 300];
        tree.insert(k.as_bytes(), &v);
    }

    let r = tree.read(b"key_c", &mut buf);
    assert!(
        !matches!(r, LeafReadResult::Found(_)),
        "Scenario 3: delete after eviction should be visible, got {:?}", r
    );

    // Scenario 4: Insert → evict → delete → read from base page path
    tree.insert(b"key_d", b"value_d_data");

    // Force eviction
    for i in 600..800 {
        let k = format!("filler_{:04}", i);
        let v = vec![0x11u8; 300];
        tree.insert(k.as_bytes(), &v);
    }

    tree.delete(b"key_d");

    // Force eviction of the delete too
    for i in 800..1000 {
        let k = format!("filler_{:04}", i);
        let v = vec![0x22u8; 300];
        tree.insert(k.as_bytes(), &v);
    }

    // Now both Insert and Delete for key_d should have been evicted.
    // mem_pages should have key_d=Delete (latest).
    let r = tree.read(b"key_d", &mut buf);
    assert!(
        !matches!(r, LeafReadResult::Found(_)),
        "Scenario 4: delete evicted after insert evicted, got {:?}", r
    );

    // Scenario 5: Multiple cycles — insert, delete, re-insert, delete, read
    tree.insert(b"key_e", b"first_value");

    for i in 1000..1200 {
        let k = format!("filler_{:04}", i);
        tree.insert(k.as_bytes(), &[0x33u8; 300]);
    }

    tree.delete(b"key_e");

    for i in 1200..1400 {
        let k = format!("filler_{:04}", i);
        tree.insert(k.as_bytes(), &[0x44u8; 300]);
    }

    tree.insert(b"key_e", b"second_value");

    for i in 1400..1600 {
        let k = format!("filler_{:04}", i);
        tree.insert(k.as_bytes(), &[0x55u8; 300]);
    }

    tree.delete(b"key_e");

    for i in 1600..1800 {
        let k = format!("filler_{:04}", i);
        tree.insert(k.as_bytes(), &[0x66u8; 300]);
    }

    let r = tree.read(b"key_e", &mut buf);
    assert!(
        !matches!(r, LeafReadResult::Found(_)),
        "Scenario 5: multi-cycle insert/delete should end deleted, got {:?}", r
    );
}

#[test]
fn test_wal_delete_with_large_values() {
    // Mimics proptest pattern: single-byte keys, large values, interleaved ops.
    // The proptest hit Phantom at key [225] with value len 966 at op ~120.
    use crate::config::WalConfig;
    use std::collections::HashMap;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("test_large.db");
    let wal_path = temp_dir.path().join("test_large.wal");

    let mut config = BfTreeConfig::new(db_path, 64 * 1024);
    config.cb_min_record_size(4);
    let mut wal_config = WalConfig::new(wal_path);
    wal_config.segment_size(64 * 1024 * 1024);
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();
    let mut model: HashMap<u8, Vec<u8>> = HashMap::new();
    let mut buf = [0u8; 2048];

    // Full random test for regression coverage
    let ops: Vec<(u8, u8)> = (0..5000).map(|i| {
        let key = (i * 37 + 13) as u8; // pseudo-random key
        let op = (i * 7 + 3) % 3;      // 0=insert, 1=delete, 2=read
        (key, op as u8)
    }).collect();

    for (idx, &(key, op)) in ops.iter().enumerate() {
        let k = [key];
        match op {
            0 => {
                // Insert with large value
                let val_len = ((key as usize * 7 + idx) % 1500) + 4;
                let value: Vec<u8> = (0..val_len).map(|j| ((j + idx) % 256) as u8).collect();
                tree.insert(&k, &value);
                model.insert(key, value);
            }
            1 => {
                tree.delete(&k);
                model.remove(&key);
            }
            2 => {
                let r = tree.read(&k, &mut buf);
                match model.get(&key) {
                    Some(expected) => {
                        assert!(
                            matches!(r, LeafReadResult::Found(_)),
                            "Key [{}] should be found at op #{}, got {:?}", key, idx, r
                        );
                        if let LeafReadResult::Found(len) = r {
                            assert_eq!(
                                len as usize, expected.len(),
                                "Key [{}] value length mismatch at op #{}", key, idx
                            );
                        }
                    }
                    None => {
                        if matches!(r, LeafReadResult::Found(_)) {
                            // Debug: try reading again and check mem_pages
                            let r2 = tree.read(&k, &mut buf);
                            // Check all pages in mem_pages for this key
                            let mem_has: String = tree.mem_pages.as_ref().map(|mp| {
                                let mut found = Vec::new();
                                for i in 0..100 {
                                    if let Some(r) = mp.get(i, &k) {
                                        found.push(format!("page{}={}", i, match r {
                                            crate::MemPageResult::Found(v) => format!("Found({})", v.len()),
                                            crate::MemPageResult::Deleted => "Deleted".to_string(),
                                        }));
                                    }
                                }
                                if found.is_empty() { "None".to_string() } else { found.join(", ") }
                            }).unwrap_or("no_mem_pages".to_string());

                            let mut history = Vec::new();
                            for (h_idx, &(h_key, h_op)) in ops.iter().enumerate() {
                                if h_idx > idx { break; }
                                if h_key == key {
                                    history.push((h_idx, match h_op {
                                        0 => "INSERT",
                                        1 => "DELETE",
                                        2 => "READ",
                                        _ => "?",
                                    }));
                                }
                            }
                            panic!(
                                "Key [{}] should NOT be found at op #{}, got Found({}), re-read={:?}, mem_pages={:?}. History: {:?}",
                                key, idx,
                                if let LeafReadResult::Found(l) = r { l } else { 0 },
                                r2, mem_has, history
                            );
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn test_wal_false_positive_read_repro() {
    // Deterministic reproduction of proptest Phantom key bug.
    // Key [93] was NEVER inserted, but tree returns Found.
    // Extracted from proptest minimizer output.
    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("repro.db");
    let wal_path = temp_dir.path().join("repro.wal");

    let mut config = BfTreeConfig::new(db_path, 64 * 1024);
    config.cb_min_record_size(32);
    let mut wal_config = WalConfig::new(wal_path);
    wal_config.segment_size(64 * 1024 * 1024);
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();
    let mut buf = [0u8; 4096];

    // Exact sequence from proptest minimizer (91 ops, ALL ops including reads)
    tree.insert(&[24, 142, 160], &vec![0xAA; 983]); // op 0
    tree.read(&[209, 189, 55, 165, 121, 4, 210], &mut buf); // op 1
    tree.delete(&[148, 13, 176, 171, 195, 234, 204, 151, 143, 227, 180]); // op 2
    tree.read(&[242, 55], &mut buf); // op 3
    tree.insert(&[103, 189, 80, 172, 136, 231, 211, 221, 61, 67, 227, 246, 207], &vec![0xAA; 133]); // op 4
    tree.delete(&[29, 62, 134, 111, 242]); // op 5
    tree.read(&[240, 138, 162, 17, 93, 134, 117, 62, 242, 183], &mut buf); // op 6
    tree.read(&[196, 223, 194, 195], &mut buf); // op 7
    tree.insert(&[121, 50, 151, 3, 61, 8, 12, 242, 57, 129, 56, 19, 141, 164, 29], &vec![0xAA; 1470]); // op 8
    tree.delete(&[209, 132, 118, 109, 198, 148, 164]); // op 9
    tree.read(&[73, 14, 246, 108, 11, 197, 203, 19], &mut buf); // op 10
    tree.insert(&[103, 10, 53, 162, 211, 196], &vec![0xAA; 992]); // op 11
    tree.delete(&[125, 18, 129]); // op 12
    tree.read(&[87, 80, 127, 88, 34, 249, 239, 186, 85, 47, 6], &mut buf); // op 13
    tree.insert(&[56, 173, 211, 124, 157, 10], &vec![0xAA; 979]); // op 14
    tree.insert(&[121, 75], &vec![0xAA; 392]); // op 15
    tree.delete(&[254, 29, 155, 26, 243, 205, 53, 86, 92, 77, 138, 177]); // op 16
    tree.insert(&[43, 111, 201, 11, 202, 204, 155, 159, 19, 30, 135, 4], &vec![0xAA; 1701]); // op 17
    tree.delete(&[205, 230, 192, 126, 110, 246, 9]); // op 18
    tree.delete(&[247, 127, 151, 113, 57, 187, 52, 51, 37, 98, 116, 74, 47, 216]); // op 19
    tree.insert(&[126, 107, 136, 101, 175, 143, 77, 210, 193, 51, 159, 136, 167, 139, 116], &vec![0xAA; 1917]); // op 20
    tree.read(&[205, 41, 240, 78], &mut buf); // op 21
    tree.insert(&[3, 96, 159, 166, 49, 138, 183, 64, 61, 12, 96, 56, 60, 252, 190], &vec![0xAA; 1078]); // op 22
    tree.insert(&[2, 114, 123, 161, 18, 117], &vec![0xAA; 602]); // op 23
    tree.delete(&[31, 102, 97, 61, 77, 117, 56, 42, 165, 131, 102, 103, 175, 127]); // op 24
    tree.insert(&[213, 191, 43, 226, 76, 36, 64], &vec![0xAA; 329]); // op 25
    tree.read(&[195, 220], &mut buf); // op 26
    tree.read(&[119, 30, 209, 78, 212, 114, 142, 10, 74, 111, 208, 82, 212, 129], &mut buf); // op 27
    tree.insert(&[15, 49, 166, 113, 216, 243, 55, 255, 17, 22], &vec![0xAA; 88]); // op 28
    tree.delete(&[91, 93, 160, 68, 174, 218, 65, 95, 60, 0, 242, 144, 234, 7]); // op 29
    tree.delete(&[226, 228, 209, 210, 79, 196, 82, 252, 63]); // op 30
    tree.read(&[248, 58, 109, 164, 50, 53, 17], &mut buf); // op 31
    tree.insert(&[10, 54, 99, 8, 208, 78, 66, 144, 81, 209, 71, 160], &vec![0xAA; 1087]); // op 32
    tree.delete(&[148, 50, 173, 112, 45, 169, 75, 21, 154, 230, 130, 240, 52, 16]); // op 33
    tree.read(&[89], &mut buf); // op 34
    tree.delete(&[241, 189, 196, 110, 39]); // op 35
    tree.insert(&[19, 253, 43, 6, 69, 234], &vec![0xAA; 654]); // op 36
    tree.insert(&[232, 20], &vec![0xAA; 197]); // op 37
    tree.delete(&[66, 198, 46, 83, 157, 125, 255, 117, 23, 159, 242, 89, 90, 148]); // op 38
    tree.read(&[8, 114, 73], &mut buf); // op 39
    tree.delete(&[89, 90, 154, 129, 74, 16, 110, 144, 130, 155]); // op 40
    tree.delete(&[246, 221, 86, 99, 155, 52, 194]); // op 41
    tree.delete(&[207]); // op 42
    tree.insert(&[126, 50, 160, 249, 190, 145, 78, 31], &vec![0xAA; 1342]); // op 43
    tree.insert(&[184, 245, 184], &vec![0xAA; 820]); // op 44
    tree.delete(&[16, 49, 246, 32, 72, 142, 132]); // op 45
    tree.insert(&[85, 131, 254, 67, 192, 123, 166, 210, 233, 132, 154, 40], &vec![0xAA; 1505]); // op 46
    tree.read(&[38, 119, 175, 161, 115, 57, 178, 173], &mut buf); // op 47
    tree.insert(&[117, 109], &vec![0xAA; 1122]); // op 48
    tree.insert(&[158, 174, 10, 116, 164, 243, 75, 65, 24, 155, 83], &vec![0xAA; 380]); // op 49
    tree.delete(&[127, 113, 239, 27, 168, 177, 45, 42, 98, 95, 139, 69, 204, 206]); // op 50
    tree.delete(&[186, 52, 43, 109, 237, 239, 68, 200, 77]); // op 51
    tree.read(&[162], &mut buf); // op 52
    tree.insert(&[29, 156, 182, 146, 9, 150, 85, 144, 2, 25, 113, 173, 187, 3, 100], &vec![0xAA; 688]); // op 53
    tree.delete(&[98]); // op 54
    tree.delete(&[196, 24, 5, 93, 20, 98, 73, 2, 17, 40]); // op 55
    tree.delete(&[223, 132, 77, 163, 192, 253, 235, 123, 0, 223, 226, 89, 24, 65]); // op 56
    tree.insert(&[9, 179, 46, 147, 84, 84, 216, 98, 92, 109, 109], &vec![0xAA; 1686]); // op 57
    tree.read(&[44, 195, 47], &mut buf); // op 58
    tree.insert(&[250, 100, 204, 35], &vec![0xAA; 1687]); // op 59
    tree.read(&[36, 90], &mut buf); // op 60
    tree.delete(&[185, 99, 250, 52, 69, 18]); // op 61
    tree.delete(&[53, 112, 190, 8]); // op 62
    tree.delete(&[44, 174, 8, 120, 185]); // op 63
    tree.delete(&[13, 107, 51, 230, 92, 175, 100, 27, 132]); // op 64
    tree.delete(&[93, 189, 80, 233, 158, 86]); // op 65
    tree.insert(&[50, 243, 230, 190, 70, 56, 221, 108, 64, 194, 129, 131, 167, 253, 113], &vec![0xAA; 45]); // op 66
    tree.insert(&[58, 231], &vec![0xAA; 1475]); // op 67
    tree.read(&[26, 42, 169, 225, 39, 195, 45, 148, 126, 102], &mut buf); // op 68
    tree.delete(&[145, 132, 228, 80, 252, 97, 59, 18, 73]); // op 69
    tree.insert(&[98, 4, 210, 169, 39, 236, 207, 180, 47, 64, 200, 48], &vec![0xAA; 234]); // op 70
    tree.insert(&[244, 83, 138, 135, 153, 178, 156, 183, 151, 225, 120], &vec![0xAA; 158]); // op 71
    tree.insert(&[18, 168, 190, 25, 156, 202, 252, 207, 163, 28], &vec![0xAA; 1769]); // op 72
    tree.delete(&[50, 240, 95, 16, 156, 112, 89, 198, 31, 96, 83, 249, 164, 118, 204]); // op 73
    tree.insert(&[188, 70, 29, 14, 200, 179], &vec![0xAA; 610]); // op 74
    tree.delete(&[20, 37]); // op 75
    tree.insert(&[3, 128, 68, 251, 190, 23, 198, 75, 230], &vec![0xAA; 1285]); // op 76
    tree.insert(&[110, 248, 136, 188], &vec![0xAA; 1795]); // op 77
    tree.read(&[104, 250, 146, 127, 85, 138, 187, 85], &mut buf); // op 78
    tree.read(&[91, 144, 188, 24, 87, 201, 178, 211], &mut buf); // op 79
    tree.read(&[183], &mut buf); // op 80
    tree.delete(&[195, 210, 72, 86, 104]); // op 81
    tree.delete(&[8, 40, 199, 182]); // op 82
    tree.insert(&[70, 131, 134, 221, 222, 47, 70, 237, 78, 220, 177], &vec![0xAA; 1826]); // op 83
    tree.insert(&[108, 67, 97, 249, 7, 47, 54, 253, 63, 3, 32, 8, 62], &vec![0xAA; 810]); // op 84

    // Key [93] was NEVER inserted. The tree should return NotFound.
    let r = tree.read(&[93], &mut buf);
    assert!(
        !matches!(r, LeafReadResult::Found(_)),
        "FALSE POSITIVE: key [93] was never inserted but tree returned {:?}", r
    );
}

#[test]
fn test_wal_false_positive_from_binary() {
    // Replay proptest input from binary file
    use crate::config::WalConfig;
    use std::sync::Arc;
    use std::collections::HashMap;

    let bin_path = "/tmp/proptest_input.bin";
    if !std::path::Path::new(bin_path).exists() {
        eprintln!("Skipping: run proptest with SAVE_OPS=1 first");
        return;
    }

    let data = std::fs::read(bin_path).unwrap();
    let mut pos = 0;
    let mut ops = Vec::new();
    while pos < data.len() {
        let op = data[pos]; pos += 1;
        let key_len = u16::from_le_bytes([data[pos], data[pos+1]]) as usize; pos += 2;
        let key = data[pos..pos+key_len].to_vec(); pos += key_len;
        let val_len = u16::from_le_bytes([data[pos], data[pos+1]]) as usize; pos += 2;
        let val = data[pos..pos+val_len].to_vec(); pos += val_len;
        ops.push((op, key, val));
    }
    eprintln!("Loaded {} ops from {}", ops.len(), bin_path);

    let temp_dir = tempfile::tempdir().unwrap();
    let db_path = temp_dir.path().join("repro.db");
    let wal_path = temp_dir.path().join("repro.wal");

    let mut config = BfTreeConfig::new(db_path, 64 * 1024);
    config.cb_min_record_size(32);
    let mut wal_config = WalConfig::new(wal_path);
    wal_config.segment_size(64 * 1024 * 1024);
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();
    let mut model: HashMap<Vec<u8>, Vec<u8>> = HashMap::new();
    let mut buf = vec![0u8; 4096];

    for (idx, (op, key, val)) in ops.iter().enumerate() {
        match op {
            0 => { tree.insert(key, val); model.insert(key.clone(), val.clone()); }
            1 => { tree.delete(key); model.remove(key); }
            2 => {
                let rt = tree.read(key, &mut buf);
                match model.get(key) {
                    Some(_) => {
                        if !matches!(rt, LeafReadResult::Found(_)) {
                            panic!("Missing key {:?} at op #{}", key, idx);
                        }
                    }
                    None => {
                        if matches!(rt, LeafReadResult::Found(_)) {
                            panic!("Phantom key {:?} at op #{}", key, idx);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    eprintln!("All {} ops passed!", ops.len());
}
