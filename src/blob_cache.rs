use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use byteview::ByteView;

use crate::utils::hash::{rapid_dash_map, RapidDashMap};
use crate::value_log::DurableValueRef;

#[derive(Clone, Copy, Debug, Default)]
pub struct BlobCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub second_chances: u64,
    pub evicted_bytes: u64,
    pub live_bytes: usize,
    pub capacity_bytes: usize,
}

impl BlobCacheStats {
    pub fn total_lookups(&self) -> u64 {
        self.hits.saturating_add(self.misses)
    }

    pub fn hit_percent(&self) -> f64 {
        let total = self.total_lookups();
        if total == 0 {
            0.0
        } else {
            (self.hits as f64 * 100.0) / total as f64
        }
    }
}

struct BlobCacheEntry {
    value: ByteView,
    recently_used: AtomicBool,
}

pub(crate) struct BlobCache {
    capacity_bytes: usize,
    live_bytes: AtomicUsize,
    hits: AtomicUsize,
    misses: AtomicUsize,
    inserts: AtomicUsize,
    evictions: AtomicUsize,
    second_chances: AtomicUsize,
    evicted_bytes: AtomicUsize,
    entries: RapidDashMap<DurableValueRef, BlobCacheEntry>,
    order: Mutex<VecDeque<DurableValueRef>>,
}

impl BlobCache {
    pub(crate) fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            live_bytes: AtomicUsize::new(0),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
            inserts: AtomicUsize::new(0),
            evictions: AtomicUsize::new(0),
            second_chances: AtomicUsize::new(0),
            evicted_bytes: AtomicUsize::new(0),
            entries: rapid_dash_map(),
            order: Mutex::new(VecDeque::new()),
        }
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub(crate) fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn get_copy(&self, value_ref: DurableValueRef, out: &mut [u8]) -> Option<usize> {
        let entry = match self.entries.get(&value_ref) {
            Some(entry) => entry,
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        let value = &entry.value().value;
        if out.len() < value.len() {
            return None;
        }
        entry.value().recently_used.store(true, Ordering::Relaxed);
        self.hits.fetch_add(1, Ordering::Relaxed);
        out[..value.len()].copy_from_slice(value);
        Some(value.len())
    }

    pub(crate) fn get_owned(&self, value_ref: DurableValueRef) -> Option<Vec<u8>> {
        let entry = match self.entries.get(&value_ref) {
            Some(entry) => entry,
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        entry.value().recently_used.store(true, Ordering::Relaxed);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(entry.value().value.to_vec())
    }

    pub(crate) fn get_shared(&self, value_ref: DurableValueRef) -> Option<ByteView> {
        let entry = match self.entries.get(&value_ref) {
            Some(entry) => entry,
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        entry.value().recently_used.store(true, Ordering::Relaxed);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(entry.value().value.clone())
    }

    pub(crate) fn insert(&self, value_ref: DurableValueRef, value: &[u8]) {
        if self.capacity_bytes == 0 || value.is_empty() || value.len() > self.capacity_bytes {
            return;
        }

        self.insert_shared(value_ref, ByteView::new(value));
    }

    pub(crate) fn insert_shared(&self, value_ref: DurableValueRef, value: ByteView) {
        if self.capacity_bytes == 0 || value.is_empty() || value.len() > self.capacity_bytes {
            return;
        }

        if self.entries.contains_key(&value_ref) {
            if let Some(entry) = self.entries.get(&value_ref) {
                entry.value().recently_used.store(true, Ordering::Relaxed);
            }
            return;
        }

        let value_len = value.len();
        if self
            .entries
            .insert(
                value_ref,
                BlobCacheEntry {
                    value,
                    // New entries start cold; only an actual read hit earns a second chance.
                    recently_used: AtomicBool::new(false),
                },
            )
            .is_some()
        {
            return;
        }

        self.inserts.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_add(value_len, Ordering::Relaxed);
        let mut order = self.order.lock().expect("blob cache order poisoned");
        order.push_back(value_ref);
        self.evict_locked(&mut order);
    }

    pub(crate) fn stats_and_reset(&self) -> BlobCacheStats {
        BlobCacheStats {
            hits: self.hits.swap(0, Ordering::Relaxed) as u64,
            misses: self.misses.swap(0, Ordering::Relaxed) as u64,
            inserts: self.inserts.swap(0, Ordering::Relaxed) as u64,
            evictions: self.evictions.swap(0, Ordering::Relaxed) as u64,
            second_chances: self.second_chances.swap(0, Ordering::Relaxed) as u64,
            evicted_bytes: self.evicted_bytes.swap(0, Ordering::Relaxed) as u64,
            live_bytes: self.live_bytes(),
            capacity_bytes: self.capacity_bytes(),
        }
    }

    fn evict_locked(&self, order: &mut VecDeque<DurableValueRef>) {
        while self.live_bytes.load(Ordering::Relaxed) > self.capacity_bytes {
            let Some(oldest) = order.pop_front() else {
                break;
            };
            let Some(entry) = self.entries.get(&oldest) else {
                continue;
            };
            if entry.value().recently_used.swap(false, Ordering::Relaxed) {
                drop(entry);
                self.second_chances.fetch_add(1, Ordering::Relaxed);
                order.push_back(oldest);
                continue;
            }
            drop(entry);
            if let Some((_, value)) = self.entries.remove(&oldest) {
                self.evictions.fetch_add(1, Ordering::Relaxed);
                self.evicted_bytes
                    .fetch_add(value.value.len(), Ordering::Relaxed);
                self.live_bytes
                    .fetch_sub(value.value.len(), Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BlobCache;
    use crate::value_log::DurableValueRef;

    #[test]
    fn blob_cache_keeps_values_within_capacity() {
        let cache = BlobCache::new(8);

        cache.insert(
            DurableValueRef {
                blob_pos: 1,
                value_len: 4,
            },
            b"abcd",
        );
        cache.insert(
            DurableValueRef {
                blob_pos: 2,
                value_len: 4,
            },
            b"efgh",
        );
        cache.insert(
            DurableValueRef {
                blob_pos: 3,
                value_len: 4,
            },
            b"ijkl",
        );

        let mut out = [0u8; 4];
        assert!(cache
            .get_copy(
                DurableValueRef {
                    blob_pos: 1,
                    value_len: 4,
                },
                &mut out
            )
            .is_none());
        assert_eq!(cache.live_bytes(), 8);
        let stats = cache.stats_and_reset();
        assert_eq!(stats.inserts, 3);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.live_bytes, 8);
        assert_eq!(
            cache.get_copy(
                DurableValueRef {
                    blob_pos: 2,
                    value_len: 4,
                },
                &mut out
            ),
            Some(4)
        );
        assert_eq!(&out, b"efgh");
        let stats = cache.stats_and_reset();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 0);
    }

    #[test]
    fn blob_cache_gives_recent_hits_a_second_chance() {
        let cache = BlobCache::new(8);

        let key1 = DurableValueRef {
            blob_pos: 1,
            value_len: 4,
        };
        let key2 = DurableValueRef {
            blob_pos: 2,
            value_len: 4,
        };
        let key3 = DurableValueRef {
            blob_pos: 3,
            value_len: 4,
        };

        cache.insert(key1, b"abcd");
        cache.insert(key2, b"efgh");

        let mut out = [0u8; 4];
        assert_eq!(cache.get_copy(key1, &mut out), Some(4));

        cache.insert(key3, b"ijkl");

        assert_eq!(cache.get_copy(key1, &mut out), Some(4));
        assert!(cache.get_copy(key2, &mut out).is_none());
        assert_eq!(cache.get_copy(key3, &mut out), Some(4));

        let stats = cache.stats_and_reset();
        assert!(stats.second_chances >= 1);
        assert_eq!(stats.evictions, 1);
    }
}
