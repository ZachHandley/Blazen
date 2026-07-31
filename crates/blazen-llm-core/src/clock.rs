//! Injectable wall-clock abstraction.
//!
//! LLM agent loops frequently need a sense of "now" — for relative dates,
//! deadlines, freshness checks, and rendering timestamps into a prompt. Reading
//! the real system clock directly couples those primitives to wall time, which
//! makes them impossible to test deterministically and impossible to anchor to a
//! caller-chosen timezone.
//!
//! The [`Clock`] trait abstracts the wall clock behind a `Send + Sync + 'static`
//! object so it can be captured into a workflow `StepFn`
//! (`Arc<dyn Fn ...>`). [`SystemClock`] reads the real clock; [`FixedClock`]
//! returns a frozen instant for tests.

/// Injectable wall-clock. `Send + Sync + 'static` so it can be captured into the
/// workflow `StepFn` (`Arc<dyn Fn ...>`).
pub trait Clock: Send + Sync + 'static {
    /// Current instant as epoch milliseconds (UTC-anchored).
    fn now_epoch_ms(&self) -> i64;
    /// IANA timezone name times should be RENDERED in (e.g. `"UTC"`,
    /// `"America/New_York"`).
    fn timezone(&self) -> &str;
}

/// A [`Clock`] backed by the real system wall clock.
pub struct SystemClock {
    tz: String,
}

impl SystemClock {
    /// Construct a system clock that renders times in UTC.
    #[must_use]
    pub fn utc() -> Self {
        Self { tz: "UTC".into() }
    }

    /// Construct a system clock that renders times in the given IANA timezone.
    #[must_use]
    pub fn with_timezone(tz: impl Into<String>) -> Self {
        Self { tz: tz.into() }
    }
}

impl Clock for SystemClock {
    fn now_epoch_ms(&self) -> i64 {
        chrono::Utc::now().timestamp_millis()
    }

    fn timezone(&self) -> &str {
        &self.tz
    }
}

/// A [`Clock`] frozen at a fixed instant — for deterministic tests.
pub struct FixedClock {
    fixed_epoch_ms: i64,
    tz: String,
}

impl FixedClock {
    /// Construct a clock frozen at `epoch_ms`, rendering in the given IANA
    /// timezone.
    #[must_use]
    pub fn at(epoch_ms: i64, tz: impl Into<String>) -> Self {
        Self {
            fixed_epoch_ms: epoch_ms,
            tz: tz.into(),
        }
    }
}

impl Clock for FixedClock {
    fn now_epoch_ms(&self) -> i64 {
        self.fixed_epoch_ms
    }

    fn timezone(&self) -> &str {
        &self.tz
    }
}

/// A [`Clock`] whose instant is caller-advanced — for stepped / deterministic
/// turn-driving.
///
/// Unlike [`FixedClock`], which is frozen for its whole lifetime, an
/// `AdvancingClock` holds its instant in an [`AtomicI64`](std::sync::atomic::AtomicI64)
/// so the caller can move time forward between turns via [`set_epoch_ms`](Self::set_epoch_ms)
/// while the clock is shared (e.g. behind `Arc<dyn Clock>`). Each read of
/// [`now_epoch_ms`](Clock::now_epoch_ms) reflects the latest instant that was set.
pub struct AdvancingClock {
    epoch_ms: std::sync::atomic::AtomicI64,
    tz: String,
}

impl AdvancingClock {
    /// Construct an advancing clock seeded at `epoch_ms`, rendering in the given
    /// IANA timezone.
    #[must_use]
    pub fn new(epoch_ms: i64, tz: impl Into<String>) -> Self {
        Self {
            epoch_ms: std::sync::atomic::AtomicI64::new(epoch_ms),
            tz: tz.into(),
        }
    }

    /// Advance (or reset) the clock to `ms`. Subsequent reads of
    /// [`now_epoch_ms`](Clock::now_epoch_ms) observe this value.
    pub fn set_epoch_ms(&self, ms: i64) {
        self.epoch_ms.store(ms, std::sync::atomic::Ordering::SeqCst);
    }
}

impl Clock for AdvancingClock {
    fn now_epoch_ms(&self) -> i64 {
        self.epoch_ms.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn timezone(&self) -> &str {
        &self.tz
    }
}

/// Render this clock's `now` as RFC 3339 in its timezone (falls back to a UTC
/// render on an unknown timezone).
#[must_use]
pub fn render_now_rfc3339(clock: &dyn Clock) -> String {
    let dt = chrono::DateTime::from_timestamp_millis(clock.now_epoch_ms())
        .unwrap_or_else(chrono::Utc::now);
    match clock.timezone().parse::<chrono_tz::Tz>() {
        Ok(tz) => dt.with_timezone(&tz).to_rfc3339(),
        Err(_) => dt.to_rfc3339(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_clock_utc_timezone_is_utc() {
        let clock = SystemClock::utc();
        assert_eq!(clock.timezone(), "UTC");
    }

    #[test]
    fn system_clock_with_timezone_round_trips() {
        let clock = SystemClock::with_timezone("America/New_York");
        assert_eq!(clock.timezone(), "America/New_York");
    }

    #[test]
    fn fixed_clock_returns_fixed_ms() {
        // 2021-01-01T00:00:00Z
        let clock = FixedClock::at(1_609_459_200_000, "UTC");
        assert_eq!(clock.now_epoch_ms(), 1_609_459_200_000);
    }

    #[test]
    fn fixed_clock_renders_utc() {
        // 2021-01-01T00:00:00Z
        let clock = FixedClock::at(1_609_459_200_000, "UTC");
        assert_eq!(render_now_rfc3339(&clock), "2021-01-01T00:00:00+00:00");
    }

    #[test]
    fn fixed_clock_renders_new_york_offset() {
        // 2021-01-01T00:00:00Z -> 2020-12-31T19:00:00-05:00 in EST.
        let clock = FixedClock::at(1_609_459_200_000, "America/New_York");
        assert_eq!(render_now_rfc3339(&clock), "2020-12-31T19:00:00-05:00");
    }

    #[test]
    fn advancing_clock_seeds_and_advances() {
        use std::sync::Arc;

        // Seeded value is observed, including through `Arc<dyn Clock>`.
        let clock: Arc<dyn Clock> = Arc::new(AdvancingClock::new(1_609_459_200_000, "UTC"));
        assert_eq!(clock.now_epoch_ms(), 1_609_459_200_000);
        assert_eq!(clock.timezone(), "UTC");

        // Hold a concrete handle to drive time forward while shared as a trait
        // object.
        let driver = Arc::new(AdvancingClock::new(0, "UTC"));
        let viewer: Arc<dyn Clock> = driver.clone();
        assert_eq!(viewer.now_epoch_ms(), 0);

        driver.set_epoch_ms(1_609_459_200_000);
        assert_eq!(viewer.now_epoch_ms(), 1_609_459_200_000);

        driver.set_epoch_ms(2_000_000_000_000);
        assert_eq!(viewer.now_epoch_ms(), 2_000_000_000_000);
    }

    #[test]
    fn unknown_timezone_falls_back_to_utc() {
        // 2021-01-01T00:00:00Z, garbage tz name -> UTC render.
        let clock = FixedClock::at(1_609_459_200_000, "Not/AReal_Zone");
        assert_eq!(render_now_rfc3339(&clock), "2021-01-01T00:00:00+00:00");
    }
}
