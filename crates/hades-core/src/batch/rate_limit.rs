//! Token-bucket rate limiter.

use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use tokio::time::sleep;
use tracing::trace;

/// Token-bucket rate limiter.
#[derive(Debug)]
pub struct RateLimiter {
    /// Minimum delay between permits.
    min_delay: Duration,
    /// Tracks last permit time.
    last_permit: Mutex<Option<Instant>>,
}

impl RateLimiter {
    /// Create a new rate limiter.
    ///
    /// `requests_per_sec` of 0.0 or negative means unlimited (no delay).
    pub fn new(requests_per_sec: f64) -> Self {
        let min_delay = if requests_per_sec > 0.0 {
            Duration::from_secs_f64(1.0 / requests_per_sec)
        } else {
            Duration::ZERO
        };
        Self {
            min_delay,
            last_permit: Mutex::new(None),
        }
    }

    /// Wait until the rate limit allows the next request.
    ///
    /// If called faster than the configured rate, sleeps for the
    /// remaining interval.
    pub async fn acquire(&self) {
        if self.min_delay.is_zero() {
            return;
        }

        let mut last = self.last_permit.lock().await;
        if let Some(prev) = *last {
            let elapsed = prev.elapsed();
            if elapsed < self.min_delay {
                let wait = self.min_delay - elapsed;
                trace!(wait_ms = wait.as_millis(), "rate limit: waiting");
                sleep(wait).await;
            }
        }
        *last = Some(Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_rate_limit_acquire() {
        // 10 req/sec → 100ms between permits.
        let limiter = RateLimiter::new(10.0);
        let start = Instant::now();
        limiter.acquire().await; // first: no wait
        limiter.acquire().await; // second: should wait ~100ms
        let elapsed = start.elapsed();
        // Should be at least ~90ms (allowing some scheduling slack).
        assert!(elapsed >= Duration::from_millis(80), "elapsed: {elapsed:?}");
    }

    #[tokio::test]
    async fn test_rate_limit_unlimited() {
        let limiter = RateLimiter::new(0.0);
        let start = Instant::now();
        limiter.acquire().await;
        limiter.acquire().await;
        limiter.acquire().await;
        // Should be nearly instant.
        assert!(start.elapsed() < Duration::from_millis(10));
    }
}
