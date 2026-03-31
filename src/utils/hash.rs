use dashmap::{DashMap, DashSet};
use fxhash::FxBuildHasher;
use rapidhash::fast::RandomState as RapidRandomState;
use std::collections::{HashMap, HashSet};

pub(crate) type RapidHashMap<K, V> = HashMap<K, V, RapidRandomState>;
pub(crate) type RapidHashSet<K> = HashSet<K, RapidRandomState>;
pub(crate) type RapidDashMap<K, V> = DashMap<K, V, RapidRandomState>;
pub(crate) type RapidDashSet<K> = DashSet<K, RapidRandomState>;

pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;
pub(crate) type FxDashMap<K, V> = DashMap<K, V, FxBuildHasher>;
pub(crate) type FxDashSet<K> = DashSet<K, FxBuildHasher>;

#[inline]
pub(crate) fn rapid_hash_map<K, V>() -> RapidHashMap<K, V> {
    RapidHashMap::with_hasher(RapidRandomState::default())
}

#[inline]
pub(crate) fn rapid_hash_map_with_capacity<K, V>(capacity: usize) -> RapidHashMap<K, V> {
    RapidHashMap::with_capacity_and_hasher(capacity, RapidRandomState::default())
}

#[inline]
pub(crate) fn rapid_hash_set<K>() -> RapidHashSet<K> {
    RapidHashSet::with_hasher(RapidRandomState::default())
}

#[inline]
pub(crate) fn rapid_hash_set_with_capacity<K>(capacity: usize) -> RapidHashSet<K> {
    RapidHashSet::with_capacity_and_hasher(capacity, RapidRandomState::default())
}

#[inline]
pub(crate) fn rapid_dash_map<K, V>() -> RapidDashMap<K, V>
where
    K: Eq + std::hash::Hash,
{
    RapidDashMap::with_hasher(RapidRandomState::default())
}

#[inline]
pub(crate) fn rapid_dash_set<K>() -> RapidDashSet<K>
where
    K: Eq + std::hash::Hash,
{
    RapidDashSet::with_hasher(RapidRandomState::default())
}

#[inline]
pub(crate) fn fx_hash_map<K, V>() -> FxHashMap<K, V> {
    FxHashMap::with_hasher(FxBuildHasher::default())
}

#[inline]
pub(crate) fn fx_hash_map_with_capacity<K, V>(capacity: usize) -> FxHashMap<K, V> {
    FxHashMap::with_capacity_and_hasher(capacity, FxBuildHasher::default())
}

#[inline]
pub(crate) fn fx_hash_set<K>() -> FxHashSet<K> {
    FxHashSet::with_hasher(FxBuildHasher::default())
}

#[inline]
pub(crate) fn fx_hash_set_with_capacity<K>(capacity: usize) -> FxHashSet<K> {
    FxHashSet::with_capacity_and_hasher(capacity, FxBuildHasher::default())
}

#[inline]
pub(crate) fn fx_dash_map<K, V>() -> FxDashMap<K, V>
where
    K: Eq + std::hash::Hash,
{
    FxDashMap::with_hasher(FxBuildHasher::default())
}

#[inline]
pub(crate) fn fx_dash_set<K>() -> FxDashSet<K>
where
    K: Eq + std::hash::Hash,
{
    FxDashSet::with_hasher(FxBuildHasher::default())
}
