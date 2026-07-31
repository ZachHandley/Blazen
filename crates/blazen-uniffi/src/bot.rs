//! Always-on conversational [`Bot`] for the UniFFI bindings.
//!
//! Wraps upstream [`blazen_core::bot::Bot`] so foreign callers (Go, Swift,
//! Kotlin, Ruby) get the same persistent, event-driven agent the Rust API
//! exposes: configure it via [`BotBuilder`], [`build`](BotBuilder::build) it
//! into a running [`Bot`], drive it with [`send`](Bot::send), consume replies
//! via [`responses`](Bot::responses), and tear it down with
//! [`shutdown`](Bot::shutdown).
//!
//! ## Shape
//!
//! [`BotBuilder`] mirrors [`Agent`](crate::agent::Agent): all configuration is
//! supplied up front to the [`new`](BotBuilder::new) constructor (rather than a
//! fluent interior-mutability chain), and a separate async
//! [`build`](BotBuilder::build) wires the live workflow and starts its loop.
//! This avoids the awkward `&self` take/replace dance that a UniFFI builder
//! would otherwise need (UniFFI objects are shared `Arc` handles), and matches
//! the established `Agent::new(...)` + `Agent::run(...)` two-phase style.
//!
//! Tools are registered exactly as [`Agent`](crate::agent::Agent) does: a
//! `Vec<Tool>` of definitions plus a single foreign-implementable
//! [`ToolHandler`] dispatcher. The shared
//! [`build_core_tools`](crate::agent::build_core_tools) helper turns those into
//! `Arc<dyn blazen_llm::Tool>` objects the core [`BotBuilder`] accepts.
//!
//! ## Streaming replies
//!
//! [`responses`](Bot::responses) follows the same foreign-sink pattern as
//! [`WorkflowHandler::stream_events`](crate::workflow::WorkflowHandler::stream_events):
//! it consumes the core [`Bot::responses`](blazen_core::bot::Bot::responses)
//! stream on the shared Tokio runtime, marshals each
//! [`BotResponse`](blazen_core::bot::BotResponse) into the wire [`Event`] record
//! (`event_type = "blazen::BotResponse"`, `data_json = {"text": ...}`), invokes
//! [`WorkflowEventSink::on_event`] per reply, and fires
//! [`WorkflowEventSink::on_close`] exactly once when the stream ends.

use std::sync::Arc;
use std::time::Duration;

use blazen_core::bot::{Bot as CoreBot, BotResponse as CoreBotResponse};

use tokio_stream::StreamExt;

use crate::agent::{ToolHandler, build_core_tools};
use crate::concrete::bases::LlmProvider;
use crate::errors::{BlazenError, BlazenResult};
use crate::llm::Tool;
use crate::llm_adapter::UniffiLlmAdapter;
use crate::workflow::{Event, WorkflowEventSink};

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

/// Fluent-by-construction builder for a [`Bot`].
///
/// All configuration is supplied to [`new`](Self::new) up front (mirroring
/// [`Agent::new`](crate::agent::Agent)); [`build`](Self::build) then wires the
/// live workflow and starts its event loop, yielding a running [`Bot`].
#[derive(uniffi::Object)]
pub struct BotBuilder {
    provider: Arc<dyn LlmProvider>,
    system_prompt: Option<String>,
    tools: Vec<Tool>,
    tool_handler: Arc<dyn ToolHandler>,
    max_iterations: u32,
    history_tokens: u32,
    idle_timeout_ms: Option<u64>,
    cost_budget_usd: Option<f64>,
    inject_time: bool,
    summarize: bool,
}

#[uniffi::export]
impl BotBuilder {
    /// Build a [`BotBuilder`] with all knobs supplied up front.
    ///
    /// - `provider`: the LLM provider to drive (any per-engine class like
    ///   `OpenAiProvider`, `AnthropicProvider`, etc., or a custom `LlmProvider`
    ///   impl).
    /// - `system_prompt`: optional system prompt prepended to every agentic
    ///   turn.
    /// - `tools`: the tools the bot's agent may invoke. The names embedded in
    ///   each [`Tool`] must match the names the `tool_handler` dispatches on.
    /// - `tool_handler`: the foreign-language executor for tool calls (shared
    ///   with [`Agent`](crate::agent::Agent)).
    /// - `max_iterations`: cap on agentic tool-call rounds per turn.
    /// - `history_tokens`: conversation-memory `ChatWindow` token budget.
    /// - `idle_timeout_ms`: shut the bot down after this many milliseconds of
    ///   wall-time elapse with no message processed; `None` disables the idle
    ///   timeout.
    /// - `cost_budget_usd`: abort the bot once accumulated LLM cost exceeds
    ///   this USD ceiling; `None` disables the budget guard.
    /// - `inject_time`: when `true`, prepend the current UTC time to the system
    ///   prompt each turn and add the current-time tool.
    /// - `summarize`: when `true`, compact conversation history via LLM
    ///   summarization before each turn.
    #[uniffi::constructor]
    #[must_use]
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        system_prompt: Option<String>,
        tools: Vec<Tool>,
        tool_handler: Arc<dyn ToolHandler>,
        max_iterations: u32,
        history_tokens: u32,
        idle_timeout_ms: Option<u64>,
        cost_budget_usd: Option<f64>,
        inject_time: bool,
        summarize: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            provider,
            system_prompt,
            tools,
            tool_handler,
            max_iterations,
            history_tokens,
            idle_timeout_ms,
            cost_budget_usd,
            inject_time,
            summarize,
        })
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl BotBuilder {
    /// Build the bot: wire the live workflow and start its event loop.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if a tool definition is malformed or the
    /// underlying workflow fails to build or start.
    pub async fn build(self: Arc<Self>) -> BlazenResult<Arc<Bot>> {
        let core_model = UniffiLlmAdapter::into_core_model(Arc::clone(&self.provider));
        let core_tools = build_core_tools(&self.tools, &self.tool_handler)?;

        let mut builder = CoreBot::builder(core_model)
            .max_iterations(self.max_iterations)
            .history_tokens(self.history_tokens as usize)
            .inject_time(self.inject_time)
            .summarize(self.summarize);

        if let Some(prompt) = self.system_prompt.as_ref() {
            builder = builder.system_prompt(prompt.clone());
        }
        for tool in core_tools {
            builder = builder.tool(tool);
        }
        if let Some(ms) = self.idle_timeout_ms {
            builder = builder.idle_timeout(Duration::from_millis(ms));
        }
        if let Some(ceiling) = self.cost_budget_usd {
            builder = builder.cost_budget_usd(ceiling);
        }

        let core_bot = builder.build().await.map_err(BlazenError::from)?;
        Ok(Arc::new(Bot { inner: core_bot }))
    }
}

// ---------------------------------------------------------------------------
// Bot
// ---------------------------------------------------------------------------

/// A running, always-on conversational agent.
///
/// Created via [`BotBuilder::build`]. Drive it with [`send`](Self::send),
/// consume replies via [`responses`](Self::responses), and tear it down with
/// [`shutdown`](Self::shutdown).
///
/// The core [`Bot`](blazen_core::bot::Bot)'s methods take `&self`, so a plain
/// owned `inner` behind a shared `Arc` handle is all that is required — no
/// interior mutability is needed.
#[derive(uniffi::Object)]
pub struct Bot {
    inner: CoreBot,
}

#[uniffi::export]
impl Bot {
    /// Send a message into the bot, driving one agentic turn.
    ///
    /// Non-blocking: the turn runs on the bot's event loop; its reply arrives
    /// on the [`responses`](Self::responses) stream.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the bot's event loop has already exited
    /// (e.g. after [`shutdown`](Self::shutdown), an idle timeout, or a
    /// cost-budget breach).
    pub fn send(&self, text: String) -> BlazenResult<()> {
        self.inner.send(text).map_err(BlazenError::from)
    }

    /// Shut the bot down: terminate the live event loop.
    ///
    /// After this, [`send`](Self::send) will fail.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the event loop has already exited.
    pub fn shutdown(&self) -> BlazenResult<()> {
        self.inner.shutdown().map_err(BlazenError::from)
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl Bot {
    /// Stream the bot's [`BotResponse`](blazen_core::bot::BotResponse) replies
    /// to `sink` until the bot shuts down.
    ///
    /// Returns immediately; the pump runs on the shared Tokio runtime. Each
    /// reply is marshalled into the wire [`Event`] record
    /// (`event_type = "blazen::BotResponse"`, `data_json = {"text": ...}`) and
    /// delivered via [`WorkflowEventSink::on_event`]. Exactly one
    /// [`WorkflowEventSink::on_close`] fires when the stream ends.
    ///
    /// Each call subscribes from the current point in time (replies emitted
    /// before the call are not replayed), so subscribe before sending the
    /// first message to avoid missing its reply.
    ///
    /// # Errors
    ///
    /// Currently infallible; returns [`BlazenResult`] for forward
    /// compatibility and signature parity with the other streaming surfaces.
    pub async fn responses(self: Arc<Self>, sink: Arc<dyn WorkflowEventSink>) -> BlazenResult<()> {
        let mut stream = self.inner.responses();
        tokio::spawn(async move {
            while let Some(response) = stream.next().await {
                sink.on_event(bot_response_to_wire(&response));
            }
            sink.on_close();
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Marshal a core [`BotResponse`](blazen_core::bot::BotResponse) into the wire
/// [`Event`] record, matching the `{ event_type, data_json }` shape used across
/// the rest of the UniFFI surface.
fn bot_response_to_wire(response: &CoreBotResponse) -> Event {
    Event {
        event_type: "blazen::BotResponse".to_owned(),
        data_json: serde_json::json!({ "text": response.text }).to_string(),
    }
}
