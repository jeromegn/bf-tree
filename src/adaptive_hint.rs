// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use std::collections::VecDeque;

use crate::{
    nodes::LeafNode,
    sync::{Mutex, RwLock},
    utils::hash::{fx_hash_map, FxHashMap},
};

const INLINE_U64_SHARD_COUNT: usize = 64;
const TOTAL_HINT_CAPACITY: usize = 16 * 1024;
const TOTAL_PROBATION_CAPACITY: usize = TOTAL_HINT_CAPACITY * 4;
const HINTS_PER_SHARD: usize = TOTAL_HINT_CAPACITY / INLINE_U64_SHARD_COUNT;
const PROBATION_PER_SHARD: usize = TOTAL_PROBATION_CAPACITY / INLINE_U64_SHARD_COUNT;
const ADMISSION_THRESHOLD: u8 = 2;

#[derive(Clone)]
struct AdaptiveLeafHintEntry {
    pid_id: u64,
    low_fence: Box<[u8]>,
    high_fence: Box<[u8]>,
}

impl AdaptiveLeafHintEntry {
    fn from_leaf(pid_id: u64, leaf: &LeafNode) -> Self {
        let (low_fence, high_fence) = if leaf.has_fence() {
            (
                leaf.get_low_fence_key().into_boxed_slice(),
                leaf.get_high_fence_key().into_boxed_slice(),
            )
        } else {
            (Box::<[u8]>::default(), Box::<[u8]>::default())
        };
        Self {
            pid_id,
            low_fence,
            high_fence,
        }
    }

    #[inline]
    fn matches_key(&self, key: &[u8]) -> bool {
        let above_low = self.low_fence.is_empty() || self.low_fence.as_ref() <= key;
        let below_high = self.high_fence.is_empty() || key < self.high_fence.as_ref();
        above_low && below_high
    }
}

#[derive(Default)]
struct ProbationShard {
    counts: FxHashMap<u64, u8>,
    order: VecDeque<(u64, u8)>,
}

pub(crate) struct AdaptiveLeafHintCache {
    inline_u64_entries: Vec<RwLock<FxHashMap<u64, AdaptiveLeafHintEntry>>>,
    inline_u64_eviction_queues: Vec<Mutex<VecDeque<(u64, u64)>>>,
    inline_u64_probation: Vec<Mutex<ProbationShard>>,
}

impl AdaptiveLeafHintCache {
    pub(crate) fn new() -> Self {
        Self {
            inline_u64_entries: (0..INLINE_U64_SHARD_COUNT)
                .map(|_| RwLock::new(fx_hash_map()))
                .collect(),
            inline_u64_eviction_queues: (0..INLINE_U64_SHARD_COUNT)
                .map(|_| Mutex::new(VecDeque::new()))
                .collect(),
            inline_u64_probation: (0..INLINE_U64_SHARD_COUNT)
                .map(|_| Mutex::new(ProbationShard::default()))
                .collect(),
        }
    }

    #[inline]
    pub(crate) fn get(&self, key: &[u8]) -> Option<u64> {
        let inline_key = key_as_u64(key)?;
        let shard = self.inline_u64_entries[inline_u64_shard(inline_key)]
            .read()
            .unwrap();
        let entry = shard.get(&inline_key)?;
        entry.matches_key(key).then_some(entry.pid_id)
    }

    pub(crate) fn note_success_from_leaf(&self, key: &[u8], pid_id: u64, leaf: &LeafNode) {
        let Some(inline_key) = key_as_u64(key) else {
            return;
        };
        let shard_idx = inline_u64_shard(inline_key);

        {
            let shard = self.inline_u64_entries[shard_idx].read().unwrap();
            if shard
                .get(&inline_key)
                .is_some_and(|entry| entry.pid_id == pid_id && entry.matches_key(key))
            {
                return;
            }
        }

        let should_admit = {
            let mut probation = self.inline_u64_probation[shard_idx].lock().unwrap();
            let next_count = probation
                .counts
                .get(&inline_key)
                .copied()
                .unwrap_or(0)
                .saturating_add(1)
                .min(ADMISSION_THRESHOLD);
            if next_count >= ADMISSION_THRESHOLD {
                probation.counts.remove(&inline_key);
                true
            } else {
                probation.counts.insert(inline_key, next_count);
                probation.order.push_back((inline_key, next_count));
                while probation.counts.len() > PROBATION_PER_SHARD {
                    let Some((evict_key, evict_count)) = probation.order.pop_front() else {
                        break;
                    };
                    if probation.counts.get(&evict_key).copied() == Some(evict_count) {
                        probation.counts.remove(&evict_key);
                    }
                }
                false
            }
        };

        if !should_admit {
            return;
        }

        let entry = AdaptiveLeafHintEntry::from_leaf(pid_id, leaf);
        let needs_eviction = {
            let mut shard = self.inline_u64_entries[shard_idx].write().unwrap();
            shard.insert(inline_key, entry);
            shard.len() > HINTS_PER_SHARD
        };

        self.inline_u64_eviction_queues[shard_idx]
            .lock()
            .unwrap()
            .push_back((inline_key, pid_id));

        if needs_eviction {
            self.evict_shard(shard_idx);
        }
    }

    pub(crate) fn remove(&self, key: &[u8]) {
        let Some(inline_key) = key_as_u64(key) else {
            return;
        };
        let shard_idx = inline_u64_shard(inline_key);
        self.inline_u64_entries[shard_idx]
            .write()
            .unwrap()
            .remove(&inline_key);
        self.inline_u64_probation[shard_idx]
            .lock()
            .unwrap()
            .counts
            .remove(&inline_key);
    }

    fn evict_shard(&self, shard_idx: usize) {
        let mut queue = self.inline_u64_eviction_queues[shard_idx].lock().unwrap();
        let mut shard = self.inline_u64_entries[shard_idx].write().unwrap();
        while shard.len() > HINTS_PER_SHARD {
            let Some((evict_key, evict_pid)) = queue.pop_front() else {
                break;
            };
            if shard.get(&evict_key).map(|entry| entry.pid_id) == Some(evict_pid) {
                shard.remove(&evict_key);
            }
        }
    }

    #[cfg(test)]
    fn note_success_with_fences_for_test(
        &self,
        key: &[u8],
        pid_id: u64,
        low_fence: &[u8],
        high_fence: &[u8],
    ) {
        let Some(inline_key) = key_as_u64(key) else {
            return;
        };
        let shard_idx = inline_u64_shard(inline_key);
        let should_admit = {
            let mut probation = self.inline_u64_probation[shard_idx].lock().unwrap();
            let next_count = probation
                .counts
                .get(&inline_key)
                .copied()
                .unwrap_or(0)
                .saturating_add(1)
                .min(ADMISSION_THRESHOLD);
            if next_count >= ADMISSION_THRESHOLD {
                probation.counts.remove(&inline_key);
                true
            } else {
                probation.counts.insert(inline_key, next_count);
                false
            }
        };
        if !should_admit {
            return;
        }
        self.inline_u64_entries[shard_idx].write().unwrap().insert(
            inline_key,
            AdaptiveLeafHintEntry {
                pid_id,
                low_fence: low_fence.to_vec().into_boxed_slice(),
                high_fence: high_fence.to_vec().into_boxed_slice(),
            },
        );
    }
}

#[inline]
fn key_as_u64(key: &[u8]) -> Option<u64> {
    if key.len() != std::mem::size_of::<u64>() {
        return None;
    }
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(key);
    Some(u64::from_le_bytes(bytes))
}

#[inline]
fn inline_u64_shard(key: u64) -> usize {
    const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
    ((key.wrapping_mul(MIX)) as usize) & (INLINE_U64_SHARD_COUNT - 1)
}

#[cfg(test)]
mod tests {
    use super::AdaptiveLeafHintCache;

    #[test]
    fn adaptive_leaf_hint_requires_second_hit_for_admission() {
        let cache = AdaptiveLeafHintCache::new();
        let key = 7u64.to_le_bytes();

        assert_eq!(cache.get(&key), None);
        cache.note_success_with_fences_for_test(&key, 11, &[], &[]);
        assert_eq!(cache.get(&key), None);
        cache.note_success_with_fences_for_test(&key, 11, &[], &[]);
        assert_eq!(cache.get(&key), Some(11));
    }

    #[test]
    fn adaptive_leaf_hint_respects_fences_and_removal() {
        let cache = AdaptiveLeafHintCache::new();
        let key = 42u64.to_le_bytes();

        cache.note_success_with_fences_for_test(
            &key,
            9,
            &(40u64.to_le_bytes()),
            &(45u64.to_le_bytes()),
        );
        cache.note_success_with_fences_for_test(
            &key,
            9,
            &(40u64.to_le_bytes()),
            &(45u64.to_le_bytes()),
        );
        assert_eq!(cache.get(&key), Some(9));

        let outside = 99u64.to_le_bytes();
        assert_eq!(cache.get(&outside), None);

        cache.remove(&key);
        assert_eq!(cache.get(&key), None);
    }
}
