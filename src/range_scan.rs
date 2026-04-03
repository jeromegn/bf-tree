// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use crate::{
    check_parent, counter,
    error::TreeError,
    mini_page_op::{
        upgrade_to_full_page, LeafEntrySLocked, LeafEntryXLocked, LeafOperations, MergeResult,
    },
    nodes::leaf_node::{GetScanRecordByPosResult, MiniPageNextLevel, OpType},
    storage::PageLocation,
    sync::RwLockReadGuard,
    utils::{inner_lock::ReadGuard, Backoff},
    BfTree,
};
use std::{collections::BTreeMap, sync::atomic::Ordering};

pub(crate) enum ScanError {
    NeedMergeMiniPage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanReturnField {
    Key,
    Value,
    KeyAndValue,
}

pub(crate) enum ScanPosition {
    Base(u32),
    Full(u32),
    // can't scan on mini page.
}

impl ScanPosition {
    fn move_to_next(&mut self) {
        match self {
            ScanPosition::Base(offset) => *offset += 1,
            ScanPosition::Full(offset) => *offset += 1,
        }
    }

    fn pos(&self) -> u32 {
        match self {
            ScanPosition::Base(offset) | ScanPosition::Full(offset) => *offset,
        }
    }
}

struct OverlayScanState {
    records: Vec<(Vec<u8>, Vec<u8>)>,
    pos: usize,
}

impl OverlayScanState {
    fn new(records: Vec<(Vec<u8>, Vec<u8>)>, start_key: &[u8]) -> Self {
        let pos = records
            .binary_search_by(|(key, _)| key.as_slice().cmp(start_key))
            .unwrap_or_else(|pos| pos);
        Self { records, pos }
    }

    fn next(
        &mut self,
        out_buffer: &mut [u8],
        return_field: ScanReturnField,
        end_key: &Option<Vec<u8>>,
    ) -> GetScanRecordByPosResult {
        if self.pos >= self.records.len() {
            return GetScanRecordByPosResult::EndOfLeaf;
        }

        let (key, value) = &self.records[self.pos];
        if let Some(bound_key) = end_key {
            if key.as_slice() > bound_key.as_slice() {
                return GetScanRecordByPosResult::BoundKeyExceeded;
            }
        }

        let key_len = key.len();
        let value_len = value.len();
        match return_field {
            ScanReturnField::Value => {
                out_buffer[..value_len].copy_from_slice(value);
            }
            ScanReturnField::Key => {
                out_buffer[..key_len].copy_from_slice(key);
            }
            ScanReturnField::KeyAndValue => {
                out_buffer[..key_len].copy_from_slice(key);
                out_buffer[key_len..key_len + value_len].copy_from_slice(value);
            }
        }

        self.pos += 1;
        GetScanRecordByPosResult::Found(key_len as u32, value_len as u32)
    }
}

fn overlay_scan_enabled(tree: &BfTree) -> bool {
    tree.wal.is_some()
}

fn build_overlay_scan_state(
    tree: &BfTree,
    page_id: usize,
    leaf: &crate::nodes::leaf_node::LeafNode,
    start_key: &[u8],
) -> OverlayScanState {
    let mut records = BTreeMap::<Vec<u8>, Vec<u8>>::new();

    for (key, value, op_type) in tree.materialize_leaf_records_resolved(leaf) {
        match op_type {
            OpType::Insert | OpType::Cache => {
                records.insert(key, value);
            }
            OpType::Delete | OpType::Phantom => {
                records.remove(&key);
            }
        }
    }

    if let Some(page_delta_log) = tree.page_delta_log.as_ref() {
        if let Some(page_records) = page_delta_log.snapshot_page(page_id) {
            for (key, value, op_type, _) in page_records {
                match op_type {
                    OpType::Insert | OpType::Cache => {
                        records.insert(key, tree.materialize_stored_value_owned(&value));
                    }
                    OpType::Delete | OpType::Phantom => {
                        records.remove(&key);
                    }
                }
            }
        }
    } else if let Some(mem_pages) = tree.mem_pages.as_ref() {
        if let Some(page_records) = mem_pages.snapshot_page(page_id) {
            for (key, value, op_type, _) in page_records {
                match op_type {
                    OpType::Insert | OpType::Cache => {
                        records.insert(key, tree.materialize_stored_value_owned(&value));
                    }
                    OpType::Delete | OpType::Phantom => {
                        records.remove(&key);
                    }
                }
            }
        }
    }

    if tree.tombstones_maybe_present.load(Ordering::Relaxed) {
        records.retain(|key, _| !tree.tombstones.contains(key));
    }

    OverlayScanState::new(records.into_iter().collect(), start_key)
}

fn resolve_scan_value_log_ref(
    tree: &BfTree,
    leaf: &crate::nodes::leaf_node::LeafNode,
    scan_position: &ScanPosition,
    return_field: ScanReturnField,
    out_buffer: &mut [u8],
    key_len: u32,
    value_len: u32,
) -> u32 {
    if matches!(return_field, ScanReturnField::Key) {
        return value_len;
    }

    let value_offset = match return_field {
        ScanReturnField::KeyAndValue => key_len as usize,
        ScanReturnField::Value | ScanReturnField::Key => 0,
    };
    tree.resolve_leaf_value_ref_by_pos(leaf, scan_position.pos(), out_buffer, value_offset)
        .unwrap_or(value_len)
}

// I think we only need s-lock. but we do x-lock because we can't downgrade a x-lock to s-lock yet.
// implementing the downgrade is more challenging than I thought.
// we currently keep both, but for performance we shouldn't hold the x-lock for too long.
enum ScanLock<'b> {
    S(LeafEntrySLocked<'b>),
    X(LeafEntryXLocked<'b>),
}

impl ScanLock<'_> {
    fn get_record_by_pos_with_bound(
        &self,
        pos: &ScanPosition,
        out_buffer: &mut [u8],
        return_field: ScanReturnField,
        end_key: &Option<Vec<u8>>,
    ) -> GetScanRecordByPosResult {
        match self {
            ScanLock::S(leaf) => {
                leaf.scan_record_by_pos_with_bound(pos, out_buffer, return_field, end_key)
            }
            ScanLock::X(leaf) => {
                leaf.scan_record_by_pos_with_bound(pos, out_buffer, return_field, end_key)
            }
        }
    }

    fn get_right_sibling(&mut self) -> Vec<u8> {
        match self {
            ScanLock::S(leaf) => leaf.get_right_sibling(),
            ScanLock::X(leaf) => leaf.get_right_sibling(),
        }
    }

    fn current_scan_leaf(&self) -> &crate::nodes::leaf_node::LeafNode {
        match self {
            ScanLock::S(leaf) => leaf.current_scan_leaf(),
            ScanLock::X(leaf) => leaf.current_scan_leaf(),
        }
    }
}

pub struct ScanIterMut<'a, 'b: 'a> {
    tree: &'b BfTree,
    _visibility_guard: RwLockReadGuard<'b, ()>,
    scan_cnt: usize,
    page_id: usize,

    scan_position: ScanPosition,

    leaf_lock: LeafEntryXLocked<'a>,
    overlay_state: Option<OverlayScanState>,

    return_field: ScanReturnField,

    end_key: Option<Vec<u8>>,
}

impl<'b> ScanIterMut<'_, 'b> {
    pub fn new_with_scan_count(
        tree: &'b BfTree,
        start_key: &'b [u8],
        scan_cnt: usize,
        return_field: ScanReturnField,
    ) -> Self {
        let visibility_guard = tree.commit_visibility_lock.read().unwrap();
        let backoff = Backoff::new();
        let mut aggressive_split = false;

        loop {
            let (page_id, scan_pos, lock) =
                match move_cursor_to_leaf_mut(tree, start_key, aggressive_split) {
                    Ok((page_id, pos, lock)) => (page_id, pos, lock),
                    Err(TreeError::Locked) => {
                        backoff.spin();
                        continue;
                    }
                    Err(TreeError::NeedRestart | TreeError::NeedRestartSplit) => {
                        aggressive_split = true;
                        backoff.spin();
                        continue;
                    }
                    Err(TreeError::CircularBufferFull) => {
                        _ = tree.evict_from_circular_buffer();
                        aggressive_split = true;
                        continue;
                    }
                };

            let overlay_state = overlay_scan_enabled(tree).then(|| {
                build_overlay_scan_state(tree, page_id, lock.current_scan_leaf(), start_key)
            });

            return Self {
                tree,
                _visibility_guard: visibility_guard,
                scan_cnt,
                page_id,
                scan_position: scan_pos,
                leaf_lock: lock,
                overlay_state,
                return_field,
                end_key: None,
            };
        }
    }

    pub fn new_with_end_key(
        tree: &'b BfTree,
        start_key: &'b [u8],
        end_key: &[u8],
        return_field: ScanReturnField,
    ) -> Self {
        let mut si = Self::new_with_scan_count(tree, start_key, usize::MAX, return_field);
        si.end_key = Some(end_key.to_vec());
        si
    }

    pub fn next(&mut self, out_buffer: &mut [u8]) -> Option<(usize, usize)> {
        if self.scan_cnt == 0 && self.end_key.is_none() {
            return None;
        }

        let next = match self.overlay_state.as_mut() {
            Some(overlay_state) => overlay_state.next(out_buffer, self.return_field, &self.end_key),
            None => self.leaf_lock.scan_record_by_pos_with_bound(
                &self.scan_position,
                out_buffer,
                self.return_field,
                &self.end_key,
            ),
        };

        match next {
            GetScanRecordByPosResult::Deleted => {
                self.scan_position.move_to_next();
                self.next(out_buffer)
            }
            GetScanRecordByPosResult::Found(key_len, value_len) => {
                let value_len = resolve_scan_value_log_ref(
                    self.tree,
                    self.leaf_lock.current_scan_leaf(),
                    &self.scan_position,
                    self.return_field,
                    out_buffer,
                    key_len,
                    value_len,
                );
                self.scan_position.move_to_next();
                self.scan_cnt -= 1;

                // since we are mut, we need to mark as dirty.
                match self.leaf_lock.get_page_location() {
                    PageLocation::Base(_offset) => {
                        self.leaf_lock.load_base_page_mut();
                    }
                    PageLocation::Full(_) => {
                        // do nothing.
                    }
                    PageLocation::Mini(_) => {
                        unreachable!()
                    }
                    PageLocation::Null => panic!("range_scan next on Null page"),
                }
                Some((key_len as usize, value_len as usize))
            }
            GetScanRecordByPosResult::EndOfLeaf => {
                // we need to load next leaf.
                let right_sibling = self.leaf_lock.get_right_sibling();

                if right_sibling.is_empty() {
                    self.scan_cnt = 0;
                    return None;
                }

                let backoff = Backoff::new();

                let mut aggressive_split = false;
                loop {
                    let (page_id, pos, lock) = match move_cursor_to_leaf_mut(
                        self.tree,
                        &right_sibling,
                        aggressive_split,
                    ) {
                        Ok((page_id, pos, lock)) => (page_id, pos, lock),
                        Err(TreeError::Locked) => {
                            backoff.spin();
                            continue;
                        }
                        Err(TreeError::CircularBufferFull) => {
                            // We can't call eviction here because we are holding a lock, which may happened to be evicted!
                            // It is safe bc circular buffer full is caused by promoting to full page, which is a performance concern not correctness.
                            //
                            aggressive_split = true;
                            continue;
                        }
                        Err(TreeError::NeedRestart | TreeError::NeedRestartSplit) => {
                            aggressive_split = true;
                            backoff.spin();
                            continue;
                        }
                    };
                    self.page_id = page_id;
                    self.scan_position = pos;
                    self.leaf_lock = lock;
                    self.overlay_state = overlay_scan_enabled(self.tree).then(|| {
                        build_overlay_scan_state(
                            self.tree,
                            self.page_id,
                            self.leaf_lock.current_scan_leaf(),
                            &right_sibling,
                        )
                    });
                    break;
                }
                self.next(out_buffer)
            }
            GetScanRecordByPosResult::BoundKeyExceeded => {
                self.scan_cnt = 0;
                None
            }
        }
    }
}

/// The scan iterator obtained from [BfTree::scan].
pub struct ScanIter<'a, 'b: 'a> {
    tree: &'b BfTree,
    _visibility_guard: RwLockReadGuard<'b, ()>,
    scan_cnt: usize,
    page_id: usize,

    scan_position: ScanPosition,

    leaf_lock: ScanLock<'a>,
    overlay_state: Option<OverlayScanState>,

    return_field: ScanReturnField,

    end_key: Option<Vec<u8>>,
}

impl<'b> ScanIter<'_, 'b> {
    pub fn new_with_scan_count(
        tree: &'b BfTree,
        start_key: &[u8],
        scan_cnt: usize,
        return_field: ScanReturnField,
    ) -> Self {
        let visibility_guard = tree.commit_visibility_lock.read().unwrap();
        let backoff = Backoff::new();
        let mut aggressive_split = false;

        loop {
            let (page_id, scan_pos, lock) =
                match move_cursor_to_leaf(tree, start_key, aggressive_split) {
                    Ok((page_id, pos, lock)) => (page_id, pos, lock),
                    Err(TreeError::Locked) => {
                        backoff.spin();
                        continue;
                    }
                    Err(TreeError::NeedRestart | TreeError::NeedRestartSplit) => {
                        aggressive_split = true;
                        backoff.spin();
                        continue;
                    }
                    Err(TreeError::CircularBufferFull) => {
                        _ = tree.evict_from_circular_buffer();
                        aggressive_split = true;
                        continue;
                    }
                };

            let overlay_state = overlay_scan_enabled(tree).then(|| {
                build_overlay_scan_state(tree, page_id, lock.current_scan_leaf(), start_key)
            });

            return Self {
                tree,
                _visibility_guard: visibility_guard,
                scan_cnt,
                page_id,
                scan_position: scan_pos,
                leaf_lock: lock,
                overlay_state,
                return_field,
                end_key: None,
            };
        }
    }

    pub fn new_with_end_key(
        tree: &'b BfTree,
        start_key: &[u8],
        end_key: &[u8],
        return_field: ScanReturnField,
    ) -> Self {
        let mut si = Self::new_with_scan_count(tree, start_key, usize::MAX, return_field);
        si.end_key = Some(end_key.to_vec());
        si
    }

    // Here we need to busy loop? Is that safe?
    /// Scan next value into `out_buffer`.
    /// next() terminates if 1) reached the last key. 2) scanned `scan_cnt` records, if set. 3) reached end_key, if set.
    /// Returns the length of the record fields copied into `out_buffer` or None if there is no more value.
    pub fn next(&mut self, out_buffer: &mut [u8]) -> Option<(usize, usize)> {
        if self.scan_cnt == 0 && self.end_key.is_none() {
            return None;
        }

        let next = match self.overlay_state.as_mut() {
            Some(overlay_state) => overlay_state.next(out_buffer, self.return_field, &self.end_key),
            None => self.leaf_lock.get_record_by_pos_with_bound(
                &self.scan_position,
                out_buffer,
                self.return_field,
                &self.end_key,
            ),
        };

        match next {
            GetScanRecordByPosResult::Deleted => {
                self.scan_position.move_to_next();
                self.next(out_buffer)
            }
            GetScanRecordByPosResult::Found(key_len, value_len) => {
                let value_len = resolve_scan_value_log_ref(
                    self.tree,
                    self.leaf_lock.current_scan_leaf(),
                    &self.scan_position,
                    self.return_field,
                    out_buffer,
                    key_len,
                    value_len,
                );
                self.scan_position.move_to_next();
                self.scan_cnt -= 1;
                Some((key_len as usize, value_len as usize))
            }
            GetScanRecordByPosResult::EndOfLeaf => {
                // we need to load next leaf.
                counter!(ScanGoNextLeaf);
                let right_sibling = self.leaf_lock.get_right_sibling();

                if right_sibling.is_empty() {
                    self.scan_cnt = 0;
                    return None;
                }

                let backoff = Backoff::new();

                let mut aggressive_split = false;
                loop {
                    let (page_id, pos, lock) =
                        match move_cursor_to_leaf(self.tree, &right_sibling, aggressive_split) {
                            Ok((page_id, pos, lock)) => (page_id, pos, lock),
                            Err(TreeError::Locked) => {
                                backoff.spin();
                                continue;
                            }
                            Err(TreeError::CircularBufferFull) => {
                                // We can't call eviction here becuase we are holding a lock, which may happened to be evicted!
                                // It is safe bc circular buffer full is caused by promoting to full page, which is a performance concern not correctness.
                                //
                                // Should we consider making the below function to be unsafe? To arise the awareness?
                                // _ = self.tree.evict_from_circular_buffer();
                                aggressive_split = true;
                                continue;
                            }
                            Err(TreeError::NeedRestart | TreeError::NeedRestartSplit) => {
                                aggressive_split = true;
                                backoff.spin();
                                continue;
                            }
                        };
                    self.page_id = page_id;
                    self.scan_position = pos;
                    self.leaf_lock = lock;
                    self.overlay_state = overlay_scan_enabled(self.tree).then(|| {
                        build_overlay_scan_state(
                            self.tree,
                            self.page_id,
                            self.leaf_lock.current_scan_leaf(),
                            &right_sibling,
                        )
                    });
                    break;
                }
                self.next(out_buffer)
            }
            GetScanRecordByPosResult::BoundKeyExceeded => {
                self.scan_cnt = 0;
                None
            }
        }
    }
}

fn promote_or_merge_mini_page<'a>(
    tree: &'a BfTree,
    key: &[u8],
    pid_id: u64,
    leaf: &mut LeafEntryXLocked<'a>,
    parent: ReadGuard<'a>,
) -> Result<ScanPosition, TreeError> {
    let page_loc = leaf.get_page_location();
    match page_loc {
        PageLocation::Full(_) => {
            unreachable!()
        }
        PageLocation::Base(offset) => {
            counter!(ScanPromoteBaseToFull);
            // upgrade this page to full page.
            let next_level = MiniPageNextLevel::new(*offset);
            let base_page_ref = leaf.load_base_page_from_buffer();
            let pos = base_page_ref.lower_bound(key);

            // Upgrade only if not empty
            if base_page_ref.meta.meta_count_without_fence() > 0 {
                let full_page_loc =
                    upgrade_to_full_page(&tree.storage, base_page_ref, next_level, pid_id)?;

                leaf.create_cache_page_loc(full_page_loc);

                Ok(ScanPosition::Full(pos as u32))
            } else {
                Ok(ScanPosition::Base(pos as u32))
            }
        }
        PageLocation::Mini(ptr) => {
            counter!(ScanMergeMiniPage);
            let mini_page = leaf.load_cache_page_mut(*ptr);
            // acquire the handle so that the eviction process with not contend with us.
            let h = tree.storage.begin_dealloc_mini_page(mini_page)?;
            let merge_result = leaf.try_merge_mini_page(
                &h,
                parent,
                &tree.storage,
                pid_id,
                tree.mem_pages.as_ref(),
                tree.page_delta_log.as_ref(),
                tree.durable_value_log.as_deref(),
                tree.sealed_overlay.as_ref(),
                None,
            )?;

            match merge_result {
                MergeResult::NoSplit => {
                    // if no split, we face two choices:
                    // (1) keep using the merged base page
                    // (2) upgrade this page to full page, so that future scans don't need to load base page.
                    //      this is done with probability to avoid polluting the cache.
                    if tree.should_promote_scan_page() {
                        // upgrade to full page
                        let base_offset = mini_page.next_level;
                        leaf.change_to_base_loc();
                        tree.storage.finish_dealloc_mini_page(h);

                        let base_page_ref = leaf.load_base_page_from_buffer();
                        let pos = base_page_ref.lower_bound(key);
                        if base_page_ref.meta.meta_count_without_fence() > 0 {
                            let full_page_loc = upgrade_to_full_page(
                                &tree.storage,
                                base_page_ref,
                                base_offset,
                                pid_id,
                            )?;

                            leaf.create_cache_page_loc(full_page_loc);
                            Ok(ScanPosition::Full(pos as u32))
                        } else {
                            Ok(ScanPosition::Base(pos as u32))
                        }
                    } else {
                        leaf.change_to_base_loc();
                        tree.storage.finish_dealloc_mini_page(h);
                        let base_ref = leaf.load_base_page_from_buffer();
                        let pos = base_ref.lower_bound(key);
                        Ok(ScanPosition::Base(pos as u32))
                    }
                }
                MergeResult::MergeAndSplit => {
                    // if split happens, the mini page contains records that does not belong to us, we need to drop it.
                    leaf.change_to_base_loc();
                    tree.storage.finish_dealloc_mini_page(h);

                    // we need to restart traverse to leaf, because merging splitted the base,
                    // which may cause us to land on the wrong leaf.
                    // retry on this might cause unnecessary IO (dropped the base), but it's rare.
                    Err(TreeError::NeedRestartSplit)
                }
            }
        }
        PageLocation::Null => panic!("promote_or_merge_mini_page on Null page"),
    }
}

fn move_cursor_to_leaf_mut<'a>(
    tree: &'a BfTree,
    key: &[u8],
    aggressive_split: bool,
) -> Result<(usize, ScanPosition, LeafEntryXLocked<'a>), TreeError> {
    let (pid, parent) = tree.traverse_to_leaf(key, aggressive_split)?;

    let mut leaf = tree.mapping_table().get_mut(&pid);

    check_parent!(tree, pid, parent);

    if let Ok(pos) = leaf.get_scan_position(key) {
        match pos {
            ScanPosition::Base(_) => {
                if !tree.should_promote_scan_page() {
                    return Ok((pid.as_id() as usize, pos, leaf));
                }
                // o.w. fall through and upgrade to full page.
            }
            ScanPosition::Full(_) => {
                return Ok((pid.as_id() as usize, pos, leaf));
            }
        }
    }

    // we need to merge mini page.

    let v = promote_or_merge_mini_page(tree, key, pid.as_id(), &mut leaf, parent.unwrap())?;
    Ok((pid.as_id() as usize, v, leaf))
}

fn move_cursor_to_leaf<'a>(
    tree: &'a BfTree,
    key: &[u8],
    aggressive_split: bool,
) -> Result<(usize, ScanPosition, ScanLock<'a>), TreeError> {
    let (pid, parent) = tree.traverse_to_leaf(key, aggressive_split)?;

    let mut leaf = tree.mapping_table().get(&pid);

    check_parent!(tree, pid, parent);

    if let Ok(pos) = leaf.get_scan_position(key) {
        match pos {
            ScanPosition::Base(_) => {
                counter!(ScanBasePage);
                if parent.is_none() || !tree.should_promote_scan_page() {
                    return Ok((pid.as_id() as usize, pos, ScanLock::S(leaf)));
                }
                // o.w. fall through and upgrade to full page.
            }
            ScanPosition::Full(_) => {
                counter!(ScanFullPage);
                return Ok((pid.as_id() as usize, pos, ScanLock::S(leaf)));
            }
        }
    }

    // we need to merge mini page.
    let mut x_leaf = leaf.try_upgrade().map_err(|_e| TreeError::Locked)?;

    let v = promote_or_merge_mini_page(tree, key, pid.as_id(), &mut x_leaf, parent.unwrap())?;
    Ok((pid.as_id() as usize, v, ScanLock::X(x_leaf)))
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use crate::utils::test_util::install_value_to_buffer;
    use crate::{config::WalConfig, BfTree, Config};
    use crate::{LeafInsertResult, ScanReturnField};
    use std::mem::size_of;
    use std::sync::Arc;

    #[test]
    fn test_scan_with_count() {
        let tree = BfTree::default();

        // Insert 1000 consecutive keys
        let key_len: usize = tree.config.max_fence_len / 2;
        let mut key_buffer = vec![0; key_len / size_of::<usize>()];

        let value_len: usize = 1024; // 1KB long values
        let mut value_buffer = vec![0; value_len / size_of::<usize>()];

        for i in 0..1_000 {
            let key = install_value_to_buffer(&mut key_buffer, i);
            let value = install_value_to_buffer(&mut value_buffer, i);
            if tree.insert(key, value) != LeafInsertResult::Success {
                panic!("Insert failed");
            }
        }

        // Scan with invalid count
        let mut start_key = install_value_to_buffer(&mut key_buffer, 0);
        let r = tree.scan_with_count(start_key, 0, ScanReturnField::Value);
        match r {
            Err(e) => {
                assert_eq!(e, crate::ScanIterError::InvalidCount);
            }
            _ => {
                panic!("Should not succeed");
            }
        }

        // Scan 100 at a time for 9 times
        let mut output_buffer = vec![0u8; key_len + value_len];
        let mut prev_key = vec![0u8; key_len];
        for _ in 0..9 {
            start_key = &prev_key.as_slice().as_ref();
            let mut scan_iter = tree
                .scan_with_count(start_key, 101, ScanReturnField::KeyAndValue)
                .expect("Scan failed");

            let mut cnt = 0;
            while let Some((kl, vl)) = scan_iter.next(&mut output_buffer) {
                let scanned_key = &output_buffer[0..kl];
                assert!(kl == key_len);

                if cnt != 0 {
                    let cmp_res = scanned_key.cmp(&prev_key);
                    if cmp_res == std::cmp::Ordering::Less {
                        panic!("Keys are not in order");
                    }
                    assert_eq!(cmp_res, std::cmp::Ordering::Greater);
                }

                prev_key[..kl].copy_from_slice(scanned_key);

                assert!(vl == value_len);
                cnt += 1;
            }
            assert!(cnt == 101);
        }

        // Scan 120 for the last 100 keys
        start_key = &prev_key.as_slice().as_ref();
        let mut scan_iter = tree
            .scan_with_count(start_key, 120, ScanReturnField::Key)
            .expect("Scan failed");
        let mut cnt = 0;

        while let Some((kl, vl)) = scan_iter.next(&mut output_buffer) {
            let scanned_key = &output_buffer[0..kl];
            assert!(kl == key_len);

            if cnt != 0 {
                let cmp_res = scanned_key.cmp(&prev_key);
                assert_eq!(cmp_res, std::cmp::Ordering::Greater);
            }
            prev_key[..kl].copy_from_slice(scanned_key);
            assert!(vl == 0);
            cnt += 1;
        }
        assert!(cnt == 100);
    }

    #[test]
    fn test_scan_with_end_key() {
        let tree = BfTree::default();

        // Insert 1000 consecutive keys
        let key_len: usize = tree.config.max_fence_len / 2;
        let mut key_buffer = vec![0; key_len / size_of::<usize>()];

        let value_len: usize = 1024; // 1KB long values
        let mut value_buffer = vec![0; value_len / size_of::<usize>()];

        for i in 0..1_000 {
            let key = install_value_to_buffer(&mut key_buffer, i);
            let value = install_value_to_buffer(&mut value_buffer, i);
            if tree.insert(key, value) != LeafInsertResult::Success {
                panic!("Insert failed");
            }
        }

        // Scan with invalid keys
        let mut start_key = install_value_to_buffer(&mut key_buffer, 1);
        let mut invalid_key_buffer: Vec<usize> = vec![0; key_len / size_of::<usize>() + 1];
        let mut invalid_key = install_value_to_buffer(&mut invalid_key_buffer, 1);

        let mut r = tree.scan_with_end_key(start_key, invalid_key, ScanReturnField::Value);
        match r {
            Err(e) => {
                assert_eq!(e, crate::ScanIterError::InvalidEndKey);
            }
            _ => {
                panic!("Should not succeed");
            }
        }

        invalid_key = install_value_to_buffer(&mut invalid_key_buffer, 0);

        r = tree.scan_with_end_key(invalid_key, start_key, ScanReturnField::Value);
        match r {
            Err(e) => {
                assert_eq!(e, crate::ScanIterError::InvalidStartKey);
            }
            _ => {
                panic!("Should not succeed");
            }
        }

        let mut end_key_buffer = vec![0; key_len / size_of::<usize>()];
        let mut end_key = install_value_to_buffer(&mut end_key_buffer, 0);

        r = tree.scan_with_end_key(start_key, end_key, ScanReturnField::Value);
        match r {
            Err(e) => {
                assert_eq!(e, crate::ScanIterError::InvalidKeyRange);
            }
            _ => {
                panic!("Should not succeed");
            }
        }

        start_key = install_value_to_buffer(&mut key_buffer, 0);
        end_key = install_value_to_buffer(&mut end_key_buffer, 777);

        let mut scan_iter = tree
            .scan_with_end_key(start_key, end_key, ScanReturnField::Key)
            .expect("Scan failed");
        let mut output_buffer = vec![0u8; key_len];
        let mut prev_key = vec![0u8; key_len];
        let mut cnt = 0;

        while let Some((kl, vl)) = scan_iter.next(&mut output_buffer) {
            let scanned_key = &output_buffer[0..kl];
            assert!(kl == key_len);

            if cnt != 0 {
                let cmp_res = scanned_key.cmp(&prev_key);
                assert_eq!(cmp_res, std::cmp::Ordering::Greater);
            }
            prev_key[..kl].copy_from_slice(scanned_key);

            let cmp_res = scanned_key.cmp(end_key);
            assert!(cmp_res == std::cmp::Ordering::Less || cmp_res == std::cmp::Ordering::Equal);

            assert!(vl == 0);
            cnt += 1;
        }

        let cmp_res = prev_key.as_slice().cmp(end_key);
        assert!(cmp_res == std::cmp::Ordering::Equal);
        assert!(cnt == 40);
    }

    #[test]
    fn test_scan_respects_page_delta_log_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("scan_overlay.db");
        let wal_path = dir.path().join("scan_overlay_wal");

        let mut config = Config::new(db_path.to_str().unwrap(), 1024 * 1024);
        let mut wal_config = WalConfig::new(wal_path.to_str().unwrap());
        wal_config.segment_size(4 * 1024 * 1024);
        config.enable_write_ahead_log(Arc::new(wal_config));

        let tree = BfTree::with_config(config, None).unwrap();

        assert_eq!(tree.insert(b"apple", b"red"), LeafInsertResult::Success);
        assert_eq!(tree.insert(b"carrot", b"orange"), LeafInsertResult::Success);
        assert_eq!(tree.insert(b"grape", b"purple"), LeafInsertResult::Success);

        let (pid, _parent) = tree.traverse_to_leaf(b"carrot", false).unwrap();
        let page_id = pid.as_id() as usize;
        let page_delta_log = tree
            .page_delta_log
            .as_ref()
            .expect("WAL-backed tree should expose page_delta_log");
        page_delta_log.append_page_records(
            page_id,
            pid.as_id(),
            vec![
                (
                    b"banana".to_vec(),
                    crate::value_log::StoredValue::inline(b"yellow".to_vec()),
                    crate::nodes::leaf_node::OpType::Insert,
                    1,
                ),
                (
                    b"carrot".to_vec(),
                    crate::value_log::StoredValue::inline(b"orange-2".to_vec()),
                    crate::nodes::leaf_node::OpType::Insert,
                    2,
                ),
                (
                    b"grape".to_vec(),
                    crate::value_log::StoredValue::inline(Vec::new()),
                    crate::nodes::leaf_node::OpType::Delete,
                    3,
                ),
            ],
        );

        let mut scan_iter = tree
            .scan_with_count(b"apple", 8, ScanReturnField::KeyAndValue)
            .expect("scan should succeed");
        let mut output = vec![0u8; 128];
        let mut actual = Vec::new();
        while let Some((key_len, value_len)) = scan_iter.next(&mut output) {
            actual.push((
                output[..key_len].to_vec(),
                output[key_len..key_len + value_len].to_vec(),
            ));
        }

        assert_eq!(
            actual,
            vec![
                (b"apple".to_vec(), b"red".to_vec()),
                (b"banana".to_vec(), b"yellow".to_vec()),
                (b"carrot".to_vec(), b"orange-2".to_vec()),
            ]
        );
    }
}
