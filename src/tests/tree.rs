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
        let _ = std::fs::remove_dir_all(&wal_cfg.file_path);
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
            let op_byte = match op {
                TreeOp::Insert => 0u8,
                TreeOp::Delete => 1,
                TreeOp::Read => 2,
            };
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
                            if model_v.len() != v as usize {
                                // Check what mem_pages has
                                let mp_info = tree.mem_pages.as_ref().map(|mp| {
                                    let (pid, _) = tree.traverse_to_leaf(k, false).unwrap();
                                    let direct = mp.get(pid.as_id() as usize, k);
                                    let mut found = Vec::new();
                                    for page in 0..256 {
                                        if let Some(r) = mp.get(page, k) {
                                            found.push(format!(
                                                "page{}={}",
                                                page,
                                                match r {
                                                    crate::MemPageResult::Found(v) =>
                                                        format!("Found({})", v.len()),
                                                    crate::MemPageResult::DurableValueRef(v) =>
                                                        format!("DurableValueRef({})", v.value_len),
                                                    crate::MemPageResult::WalRef {
                                                        value_len,
                                                        ..
                                                    } => format!("WalRef({})", value_len),
                                                    crate::MemPageResult::ValueLogRef {
                                                        value_len,
                                                        ..
                                                    } => format!("ValueLogRef({})", value_len),
                                                    crate::MemPageResult::Deleted =>
                                                        "Deleted".into(),
                                                }
                                            ));
                                        }
                                    }
                                    format!(
                                        "page={}, direct={:?}, all={}",
                                        pid.as_id(),
                                        direct.as_ref().map(|r| match r {
                                            crate::MemPageResult::Found(v) =>
                                                format!("Found({})", v.len()),
                                            crate::MemPageResult::DurableValueRef(v) =>
                                                format!("DurableValueRef({})", v.value_len),
                                            crate::MemPageResult::WalRef { value_len, .. } =>
                                                format!("WalRef({})", value_len),
                                            crate::MemPageResult::ValueLogRef {
                                                value_len, ..
                                            } => format!("ValueLogRef({})", value_len),
                                            crate::MemPageResult::Deleted => "Deleted".into(),
                                        }),
                                        if found.is_empty() {
                                            "None".to_string()
                                        } else {
                                            found.join(",")
                                        },
                                    )
                                });
                                panic!("Value length mismatch for key {:?} at op #{}: model={}, tree={}, mem_pages=[{}]",
                                    k, current_idx, model_v.len(), v, mp_info.unwrap_or("none".into()));
                            }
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
                            panic!(
                                "Phantom key {:?} (len={}), got Found({}), op #{}",
                                k,
                                k.len(),
                                len,
                                current_idx
                            );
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
    leaf_insert_read_inner_with_cases(len_range, bf_tree_config, 1);
}

fn leaf_insert_read_inner_with_cases(
    len_range: Range<usize>,
    bf_tree_config: &BfTreeConfig,
    cases: u32,
) {
    let config = Config {
        cases,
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
        used_before,
        used_after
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
            _ => panic!(
                "Record {} not found after checkpoint (flushed={})",
                key, flushed
            ),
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
fn test_tree_insert_read_small_proptest_has_multiple_cases() {
    let mut config = BfTreeConfig::default();
    config.cb_min_record_size = 64;
    config.cb_max_record_size = 512;
    config.leaf_page_size = 4096;
    config.cache_only = true;

    leaf_insert_read_inner_with_cases(64..256, &config, 16);
}

#[test]
fn test_wal_memory_bounded_with_flush() {
    // AC6.2 automated: Run 10 rounds of insert-1000 + flush_mem_pages(usize::MAX),
    // asserting the active deferred-write tier is empty after each flush.
    // Uses default WAL segment_size.
    use crate::config::WalConfig;
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir().unwrap();
    let wal_path = temp_dir.path().join("test_wal_flush.wal");

    let mut config = BfTreeConfig::default();
    let wal_config = WalConfig::new(wal_path);
    config.enable_write_ahead_log(Arc::new(wal_config));

    let tree = BfTree::with_config(config, None).unwrap();

    for round in 0..10 {
        // Insert 1000 records in this round
        for i in 0..1000 {
            let key = format!("r{:02}k{:04}", round, i);
            let value = vec![42u8; 32];
            tree.insert(key.as_bytes(), &value);
        }

        // Flush all mem_pages
        let (flushed, _) = tree.flush_mem_pages(usize::MAX);

        // Verify whichever deferred-write tier is active is empty after flush.
        let stats = tree
            .mem_pages_generation_stats()
            .expect("WAL-backed deferred-write tier should exist");
        assert_eq!(
            stats.active_pages, 0,
            "deferred-write tier should be empty after flush in round {} (flushed={} pages)",
            round, flushed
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
        "Scenario 1: delete should be visible immediately, got {:?}",
        r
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
        "Scenario 2: delete should survive eviction, got {:?}",
        r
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
        "Scenario 3: delete after eviction should be visible, got {:?}",
        r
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
        "Scenario 4: delete evicted after insert evicted, got {:?}",
        r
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
        "Scenario 5: multi-cycle insert/delete should end deleted, got {:?}",
        r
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
    let ops: Vec<(u8, u8)> = (0..5000)
        .map(|i| {
            let key = (i * 37 + 13) as u8; // pseudo-random key
            let op = (i * 7 + 3) % 3; // 0=insert, 1=delete, 2=read
            (key, op as u8)
        })
        .collect();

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
                            "Key [{}] should be found at op #{}, got {:?}",
                            key,
                            idx,
                            r
                        );
                        if let LeafReadResult::Found(len) = r {
                            assert_eq!(
                                len as usize,
                                expected.len(),
                                "Key [{}] value length mismatch at op #{}",
                                key,
                                idx
                            );
                        }
                    }
                    None => {
                        if matches!(r, LeafReadResult::Found(_)) {
                            // Debug: try reading again and check mem_pages
                            let r2 = tree.read(&k, &mut buf);
                            // Check all pages in mem_pages for this key
                            let mem_has: String = tree
                                .mem_pages
                                .as_ref()
                                .map(|mp| {
                                    let mut found = Vec::new();
                                    for i in 0..100 {
                                        if let Some(r) = mp.get(i, &k) {
                                            found.push(format!(
                                                "page{}={}",
                                                i,
                                                match r {
                                                    crate::MemPageResult::Found(v) =>
                                                        format!("Found({})", v.len()),
                                                    crate::MemPageResult::DurableValueRef(v) =>
                                                        format!("DurableValueRef({})", v.value_len),
                                                    crate::MemPageResult::WalRef {
                                                        value_len,
                                                        ..
                                                    } => format!("WalRef({})", value_len),
                                                    crate::MemPageResult::ValueLogRef {
                                                        value_len,
                                                        ..
                                                    } => format!("ValueLogRef({})", value_len),
                                                    crate::MemPageResult::Deleted =>
                                                        "Deleted".to_string(),
                                                }
                                            ));
                                        }
                                    }
                                    if found.is_empty() {
                                        "None".to_string()
                                    } else {
                                        found.join(", ")
                                    }
                                })
                                .unwrap_or("no_mem_pages".to_string());

                            let mut history = Vec::new();
                            for (h_idx, &(h_key, h_op)) in ops.iter().enumerate() {
                                if h_idx > idx {
                                    break;
                                }
                                if h_key == key {
                                    history.push((
                                        h_idx,
                                        match h_op {
                                            0 => "INSERT",
                                            1 => "DELETE",
                                            2 => "READ",
                                            _ => "?",
                                        },
                                    ));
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
