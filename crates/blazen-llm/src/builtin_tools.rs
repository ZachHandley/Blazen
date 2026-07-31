//! Built-in tools and helpers that are always available to an agent loop.
//!
//! LLMs have no inherent knowledge of the current wall-clock time. This module
//! provides two complementary primitives an always-on `Bot` can use:
//!
//! * [`CurrentTimeTool`] — a [`Tool`] the model may *call* to fetch the current
//!   UTC timestamp on demand.
//! * [`current_time_system_note`] — a helper string the `Bot` can *prepend* to
//!   the system prompt each turn so the model always has the current time in
//!   context without a tool round-trip.
//!
//! Blazen workflows are not deterministic-replay, so reading the real clock
//! ([`chrono::Utc::now`]) inside these primitives is expected and safe.

use std::sync::Arc;

use crate::clock::{Clock, render_now_rfc3339};
use crate::error::BlazenError;
use crate::traits::Tool;
use crate::types::{ToolDefinition, ToolOutput};

/// Built-in `get_current_time` tool.
///
/// Returns the current date and time in RFC 3339 format, rendered in the
/// injected [`Clock`]'s timezone. The model can call this when it needs to
/// reason about "now" — relative dates, deadlines, scheduling, freshness
/// checks, and so on.
///
/// # Examples
///
/// ```no_run
/// use std::sync::Arc;
/// use blazen_llm::{CurrentTimeTool, SystemClock};
/// use blazen_llm::traits::Tool;
///
/// # async fn demo() {
/// let tool = CurrentTimeTool::new(Arc::new(SystemClock::utc()));
/// let out = tool.execute(serde_json::json!({})).await.unwrap();
/// # let _ = out;
/// # }
/// ```
pub struct CurrentTimeTool {
    clock: Arc<dyn Clock>,
}

impl CurrentTimeTool {
    /// Construct a current-time tool that reads the given [`Clock`].
    #[must_use]
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self { clock }
    }
}

/// Canonical name of the built-in current-time tool.
pub const CURRENT_TIME_TOOL_NAME: &str = "get_current_time";

#[async_trait::async_trait]
impl Tool for CurrentTimeTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: CURRENT_TIME_TOOL_NAME.to_owned(),
            description: "Returns the current UTC date and time in RFC3339 format.".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    async fn execute(
        &self,
        _arguments: serde_json::Value,
    ) -> Result<ToolOutput<serde_json::Value>, BlazenError> {
        Ok(serde_json::json!({
            "time": render_now_rfc3339(&*self.clock),
            "timezone": self.clock.timezone(),
        })
        .into())
    }
}

/// Produce a one-line system-context note carrying the current time.
///
/// Intended to be prepended to the system prompt each turn so the model always
/// has an up-to-date sense of "now" without spending a tool call. The time is
/// rendered in the injected [`Clock`]'s timezone.
#[must_use]
pub fn current_time_system_note(clock: &dyn Clock) -> String {
    format!(
        "Current time ({}): {}",
        clock.timezone(),
        render_now_rfc3339(clock)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::clock::{FixedClock, SystemClock};

    #[tokio::test]
    async fn current_time_tool_returns_parseable_rfc3339() {
        let tool = CurrentTimeTool::new(Arc::new(SystemClock::utc()));
        let out = tool
            .execute(serde_json::json!({}))
            .await
            .expect("execute should succeed");

        let value = out.data;
        let time = value
            .get("time")
            .and_then(serde_json::Value::as_str)
            .expect("output should contain a string `time` field");

        chrono::DateTime::parse_from_rfc3339(time)
            .expect("`time` field should be a valid RFC3339 timestamp");

        assert_eq!(
            value.get("timezone").and_then(serde_json::Value::as_str),
            Some("UTC"),
            "output should carry the clock timezone"
        );
    }

    #[tokio::test]
    async fn current_time_tool_renders_in_injected_timezone() {
        // 2021-01-01T00:00:00Z -> 2020-12-31T19:00:00-05:00 in EST.
        let tool = CurrentTimeTool::new(Arc::new(FixedClock::at(
            1_609_459_200_000,
            "America/New_York",
        )));
        let out = tool
            .execute(serde_json::json!({}))
            .await
            .expect("execute should succeed");

        assert_eq!(
            out.data.get("time").and_then(serde_json::Value::as_str),
            Some("2020-12-31T19:00:00-05:00")
        );
        assert_eq!(
            out.data.get("timezone").and_then(serde_json::Value::as_str),
            Some("America/New_York")
        );
    }

    #[test]
    fn system_note_contains_current_time_label() {
        let note = current_time_system_note(&SystemClock::utc());
        assert!(
            note.contains("Current time"),
            "system note should contain the `Current time` label, got: {note}"
        );
    }

    #[test]
    fn system_note_renders_fixed_clock_in_timezone() {
        let note = current_time_system_note(&FixedClock::at(1_609_459_200_000, "UTC"));
        assert_eq!(note, "Current time (UTC): 2021-01-01T00:00:00+00:00");
    }
}
