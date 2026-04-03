#[cfg(feature = "internal-metrics")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

#[cfg(feature = "internal-metrics")]
pub const INTERNAL_METRICS_ENABLED: bool = true;
#[cfg(not(feature = "internal-metrics"))]
pub const INTERNAL_METRICS_ENABLED: bool = false;

#[cfg(feature = "internal-metrics")]
#[derive(Debug, Default)]
pub struct MetricU64(AtomicU64);

#[cfg(feature = "internal-metrics")]
impl MetricU64 {
    pub const fn new(value: u64) -> Self {
        Self(AtomicU64::new(value))
    }

    #[inline(always)]
    pub fn fetch_add(&self, value: u64, ordering: Ordering) -> u64 {
        self.0.fetch_add(value, ordering)
    }

    #[inline(always)]
    pub fn fetch_sub(&self, value: u64, ordering: Ordering) -> u64 {
        self.0.fetch_sub(value, ordering)
    }

    #[inline(always)]
    pub fn load(&self, ordering: Ordering) -> u64 {
        self.0.load(ordering)
    }

    #[inline(always)]
    pub fn swap(&self, value: u64, ordering: Ordering) -> u64 {
        self.0.swap(value, ordering)
    }

    #[inline(always)]
    pub fn store(&self, value: u64, ordering: Ordering) {
        self.0.store(value, ordering);
    }

    #[inline(always)]
    pub fn compare_exchange_weak(
        &self,
        current: u64,
        new: u64,
        success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64> {
        self.0.compare_exchange_weak(current, new, success, failure)
    }
}

#[cfg(not(feature = "internal-metrics"))]
#[derive(Debug, Default)]
pub struct MetricU64;

#[cfg(not(feature = "internal-metrics"))]
impl MetricU64 {
    pub const fn new(_value: u64) -> Self {
        Self
    }

    #[inline(always)]
    pub fn fetch_add(&self, _value: u64, _ordering: Ordering) -> u64 {
        0
    }

    #[inline(always)]
    pub fn fetch_sub(&self, _value: u64, _ordering: Ordering) -> u64 {
        0
    }

    #[inline(always)]
    pub fn load(&self, _ordering: Ordering) -> u64 {
        0
    }

    #[inline(always)]
    pub fn swap(&self, _value: u64, _ordering: Ordering) -> u64 {
        0
    }

    #[inline(always)]
    pub fn store(&self, _value: u64, _ordering: Ordering) {}

    #[inline(always)]
    pub fn compare_exchange_weak(
        &self,
        current: u64,
        _new: u64,
        _success: Ordering,
        _failure: Ordering,
    ) -> Result<u64, u64> {
        Ok(current)
    }
}

#[cfg(all(test, feature = "internal-metrics"))]
mod tests {
    use super::{MetricU64, INTERNAL_METRICS_ENABLED};
    use std::sync::atomic::Ordering;

    #[test]
    fn metric_u64_tracks_values_when_enabled() {
        let metric = MetricU64::new(10);
        assert!(INTERNAL_METRICS_ENABLED);
        assert_eq!(metric.fetch_add(5, Ordering::Relaxed), 10);
        assert_eq!(metric.load(Ordering::Relaxed), 15);
        assert_eq!(
            metric.compare_exchange_weak(15, 20, Ordering::Relaxed, Ordering::Relaxed),
            Ok(15)
        );
        assert_eq!(metric.load(Ordering::Relaxed), 20);
        assert_eq!(metric.swap(7, Ordering::Relaxed), 20);
        assert_eq!(metric.load(Ordering::Relaxed), 7);
    }
}

#[cfg(all(test, not(feature = "internal-metrics")))]
mod tests {
    use super::{MetricU64, INTERNAL_METRICS_ENABLED};
    use std::sync::atomic::Ordering;

    #[test]
    fn metric_u64_is_noop_when_disabled() {
        let metric = MetricU64::new(10);
        assert!(!INTERNAL_METRICS_ENABLED);
        assert_eq!(metric.fetch_add(5, Ordering::Relaxed), 0);
        assert_eq!(metric.fetch_sub(5, Ordering::Relaxed), 0);
        assert_eq!(metric.load(Ordering::Relaxed), 0);
        assert_eq!(
            metric.compare_exchange_weak(0, 1, Ordering::Relaxed, Ordering::Relaxed),
            Ok(0)
        );
        metric.store(99, Ordering::Relaxed);
        assert_eq!(metric.swap(7, Ordering::Relaxed), 0);
        assert_eq!(metric.load(Ordering::Relaxed), 0);
    }
}
