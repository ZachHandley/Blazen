//! Always-on conversational [`Bot`] abstraction.
//!
//! A [`Bot`] is the original always-on preset: a persistent, event-driven agent
//! that sits idle until you [`send`](Bot::send) it a message, runs an LLM + tool
//! agentic turn, remembers the conversation across turns, and streams its
//! replies back via [`responses`](Bot::responses).
//!
//! It is now a thin preset over the more general
//! [`ContinualAgent`](crate::continual_agent::ContinualAgent): the builder
//! lowers its knobs into a [`BotConfig`](crate::continual_agent::BotConfig) plus
//! [`ContinualAgentParts`](crate::continual_agent::ContinualAgentParts)
//! subscribed to a single [`InboundMessage`] type, builds the agent under the
//! `"blazen-bot"` workflow name, and wraps the resulting
//! [`WorkflowHandler`](crate::handler::WorkflowHandler). The conversation
//! memory, time injection, summarization, idle timeout, and cost budget are all
//! handled by the shared `ContinualAgent` turn logic.
//!
//! The lifecycle controls of the underlying live workflow are exposed
//! directly: [`idle_timeout`](BotBuilder::idle_timeout),
//! [`cost_budget_usd`](BotBuilder::cost_budget_usd),
//! [`shutdown`](Bot::shutdown), and [`snapshot`](Bot::snapshot).

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use blazen_events::{AnyEvent, Event, StopEvent, register_event_deserializer};
use blazen_llm::{Model, SystemClock, Tool};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use tokio_stream::StreamExt;

use crate::continual_agent::{
    BotConfig, ContinualAgent, ContinualAgentParts, TickConfig, TimeConfig,
};
use crate::error::WorkflowError;
use crate::handler::WorkflowHandler;
use crate::snapshot::WorkflowSnapshot;

/// Default `ChatWindow` token budget when none is configured.
///
/// Re-exported from [`crate::continual_agent`] for back-compat.
pub use crate::continual_agent::DEFAULT_HISTORY_TOKENS;

/// Default maximum agentic tool-call iterations per turn.
///
/// Re-exported from [`crate::continual_agent`] for back-compat.
pub use crate::continual_agent::DEFAULT_MAX_ITERATIONS;

// ===========================================================================
// Events
// ===========================================================================

/// A message sent *into* the bot, driving one agentic turn.
///
/// Emit one with [`Bot::send`]. The bot's live loop downcasts it, runs the
/// agent against the conversation history, and emits a [`BotResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InboundMessage {
    /// The user-supplied message text.
    pub text: String,
}

impl Event for InboundMessage {
    fn event_type() -> &'static str {
        static REGISTER: std::sync::Once = std::sync::Once::new();
        REGISTER.call_once(|| {
            register_event_deserializer("blazen::InboundMessage", |value| {
                serde_json::from_value::<InboundMessage>(value)
                    .ok()
                    .map(|e| Box::new(e) as _)
            });
        });
        "blazen::InboundMessage"
    }

    fn event_type_id(&self) -> &'static str {
        "blazen::InboundMessage"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_boxed(&self) -> Box<dyn AnyEvent> {
        Box::new(self.clone())
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("InboundMessage serialization should never fail")
    }
}

/// The bot's reply, written to the event stream after each turn.
///
/// Consume these via [`Bot::responses`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotResponse {
    /// The assistant's reply text for this turn.
    pub text: String,
}

impl Event for BotResponse {
    fn event_type() -> &'static str {
        static REGISTER: std::sync::Once = std::sync::Once::new();
        REGISTER.call_once(|| {
            register_event_deserializer("blazen::BotResponse", |value| {
                serde_json::from_value::<BotResponse>(value)
                    .ok()
                    .map(|e| Box::new(e) as _)
            });
        });
        "blazen::BotResponse"
    }

    fn event_type_id(&self) -> &'static str {
        "blazen::BotResponse"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_boxed(&self) -> Box<dyn AnyEvent> {
        Box::new(self.clone())
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("BotResponse serialization should never fail")
    }
}

// ===========================================================================
// Builder
// ===========================================================================

/// Fluent builder for a [`Bot`].
///
/// Construct one with [`Bot::builder`]. All knobs have sensible defaults;
/// the only required input is the [`Model`].
pub struct BotBuilder {
    model: Arc<dyn Model>,
    system_prompt: Option<String>,
    tools: Vec<Arc<dyn Tool>>,
    max_iterations: u32,
    history_tokens: usize,
    idle_timeout: Option<Duration>,
    cost_budget_usd: Option<f64>,
    inject_time: bool,
    summarize: bool,
}

impl BotBuilder {
    /// Start a builder for the given chat [`Model`].
    #[must_use]
    fn new(model: Arc<dyn Model>) -> Self {
        Self {
            model,
            system_prompt: None,
            tools: Vec::new(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
            history_tokens: usize::try_from(DEFAULT_HISTORY_TOKENS).unwrap_or(usize::MAX),
            idle_timeout: None,
            cost_budget_usd: None,
            inject_time: true,
            summarize: false,
        }
    }

    /// Set the system prompt prepended to every agentic turn.
    #[must_use]
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Register a tool the bot's agent may call.
    #[must_use]
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.push(tool);
        self
    }

    /// Cap the number of agentic tool-call rounds per turn. Default: 10.
    #[must_use]
    pub fn max_iterations(mut self, n: u32) -> Self {
        self.max_iterations = n;
        self
    }

    /// Cap the conversation-memory [`ChatWindow`](blazen_llm::ChatWindow) at
    /// this many estimated tokens. Default: 8192.
    #[must_use]
    pub fn history_tokens(mut self, n: usize) -> Self {
        self.history_tokens = n;
        self
    }

    /// Shut the bot down after this much wall-time elapses with no message
    /// processed. Surfaces as
    /// [`WorkflowError::IdleTimeout`](crate::error::WorkflowError::IdleTimeout)
    /// on the run's terminal result.
    #[must_use]
    pub fn idle_timeout(mut self, dur: Duration) -> Self {
        self.idle_timeout = Some(dur);
        self
    }

    /// Abort the bot once accumulated LLM cost exceeds this USD ceiling.
    /// Surfaces as
    /// [`WorkflowError::CostBudgetExceeded`](crate::error::WorkflowError::CostBudgetExceeded).
    #[must_use]
    pub fn cost_budget_usd(mut self, ceiling: f64) -> Self {
        self.cost_budget_usd = Some(ceiling);
        self
    }

    /// When `true` (the default), prepend the current UTC time to the system
    /// prompt each turn and add the
    /// [`CurrentTimeTool`](blazen_llm::CurrentTimeTool) so the model can also
    /// fetch the time on demand.
    #[must_use]
    pub fn inject_time(mut self, enabled: bool) -> Self {
        self.inject_time = enabled;
        self
    }

    /// When `true`, compact the conversation history via LLM summarization
    /// before each turn (keeping recent messages verbatim) so long-running
    /// chats retain salient context instead of merely dropping old messages.
    /// Default: `false`.
    #[must_use]
    pub fn summarize(mut self, enabled: bool) -> Self {
        self.summarize = enabled;
        self
    }

    /// Build the bot: lower into a [`ContinualAgent`] and start its event loop.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the underlying workflow fails to build or
    /// start.
    pub async fn build(self) -> Result<Bot, WorkflowError> {
        let config = BotConfig {
            system_prompt: self.system_prompt,
            max_iterations: self.max_iterations,
            history_tokens: self.history_tokens as u64,
            idle_timeout_ms: self
                .idle_timeout
                .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            cost_budget_usd: self.cost_budget_usd,
            summarize: self.summarize,
            time: TimeConfig {
                enabled: self.inject_time,
                timezone: "UTC".to_owned(),
                fixed_epoch_ms: None,
            },
            tick: TickConfig {
                interval_ms: None,
                cron: None,
                use_time_timezone: false,
            },
            subscriptions: vec![InboundMessage::event_type().to_owned()],
            stream_agent_events: false,
        };

        let parts = ContinualAgentParts {
            model: self.model,
            clock: Arc::new(SystemClock::utc()),
            tools: self.tools,
            context_provider: None,
            reactions: HashMap::new(),
        };

        let agent = ContinualAgent::build_named("blazen-bot", config, parts).await?;
        Ok(Bot {
            handler: agent.into_handler(),
        })
    }
}

// ===========================================================================
// Bot
// ===========================================================================

/// A running, always-on conversational agent.
///
/// Created via [`Bot::builder`]. Drive it with [`send`](Self::send), consume
/// replies via [`responses`](Self::responses), and tear it down with
/// [`shutdown`](Self::shutdown).
pub struct Bot {
    handler: WorkflowHandler,
}

impl Bot {
    /// Start building a bot for the given chat [`Model`].
    #[must_use]
    pub fn builder(model: Arc<dyn Model>) -> BotBuilder {
        BotBuilder::new(model)
    }

    /// Send a message into the bot, driving one agentic turn.
    ///
    /// Non-blocking: the turn runs on the bot's event loop; its reply arrives
    /// on the [`responses`](Self::responses) stream.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if the bot's event loop has
    /// already exited (e.g. after [`shutdown`](Self::shutdown), an idle
    /// timeout, or a cost-budget breach).
    pub fn send(&self, text: impl Into<String>) -> Result<(), WorkflowError> {
        self.handler.emit(InboundMessage { text: text.into() })
    }

    /// Subscribe to the bot's [`BotResponse`] replies.
    ///
    /// Each call returns a fresh stream starting from the current point in
    /// time (replies emitted before subscription are not replayed). Borrows
    /// `&self`, so you can hold a stream and still call other methods.
    pub fn responses(&self) -> impl Stream<Item = BotResponse> + Send + Unpin + use<> {
        self.handler
            .stream_events()
            .filter_map(|boxed| boxed.as_any().downcast_ref::<BotResponse>().cloned())
    }

    /// Shut the bot down: terminate the live event loop.
    ///
    /// Emits a [`StopEvent`], which the live loop treats as its terminal
    /// event. After this, [`send`](Self::send) will fail with
    /// [`WorkflowError::ChannelClosed`].
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already
    /// exited.
    pub fn shutdown(&self) -> Result<(), WorkflowError> {
        self.handler.emit(StopEvent {
            result: serde_json::Value::Null,
        })
    }

    /// Capture a [`WorkflowSnapshot`] of the bot's current state (including
    /// its persisted conversation memory) without stopping the loop.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already
    /// exited.
    pub async fn snapshot(&self) -> Result<WorkflowSnapshot, WorkflowError> {
        self.handler.snapshot().await
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use blazen_llm::Model;
    use blazen_llm::error::BlazenError;
    use blazen_llm::types::{ModelRequest, ModelResponse, Role, StreamChunk};
    use futures_util::Stream;
    use tokio_stream::StreamExt;

    use super::*;

    /// A deterministic mock model: echoes the last user message back, prefixed
    /// with how many user messages it saw in the request — so the test can
    /// assert that conversation memory accumulates across turns.
    struct EchoModel {
        id: String,
        calls: AtomicUsize,
    }

    impl EchoModel {
        fn new() -> Self {
            Self {
                id: "echo-mock".to_owned(),
                calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl Model for EchoModel {
        fn model_id(&self) -> &str {
            &self.id
        }

        async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
            self.calls.fetch_add(1, Ordering::SeqCst);

            let user_count = request
                .messages
                .iter()
                .filter(|m| m.role == Role::User)
                .count();
            let last_user = request
                .messages
                .iter()
                .rev()
                .find(|m| m.role == Role::User)
                .and_then(|m| m.content.text_content())
                .unwrap_or_default();

            Ok(ModelResponse {
                content: Some(format!("[seen {user_count} user msgs] {last_user}")),
                tool_calls: vec![],
                reasoning: None,
                citations: vec![],
                artifacts: vec![],
                usage: None,
                model: "echo-mock".to_owned(),
                finish_reason: Some("stop".to_owned()),
                cost: None,
                timing: None,
                images: vec![],
                audio: vec![],
                videos: vec![],
                metadata: serde_json::Value::Null,
                dialects: blazen_llm::types::Dialects::default(),
            })
        }

        async fn stream(
            &self,
            _request: ModelRequest,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
        {
            Ok(Box::pin(futures_util::stream::empty()))
        }
    }

    /// Drive a real `send -> responses` round-trip across two turns, asserting
    /// the reply arrives AND that conversation memory persisted (the second
    /// turn's request carries more user messages than the first).
    #[tokio::test]
    async fn bot_send_receive_and_memory_persists() {
        let model = Arc::new(EchoModel::new());
        let bot = Bot::builder(model)
            .system_prompt("You are a test bot.")
            // Keep the turn cheap and deterministic; no time tool needed.
            .inject_time(false)
            .build()
            .await
            .expect("bot should build");

        // Subscribe BEFORE sending so we never miss the reply.
        let mut responses = bot.responses();

        // --- Turn 1 ---
        bot.send("hello").expect("send 1");
        let first = tokio::time::timeout(Duration::from_secs(5), responses.next())
            .await
            .expect("turn 1 should not time out")
            .expect("turn 1 should yield a BotResponse");

        // The mock echoes "[seen 1 user msgs] hello" — exactly one user message
        // (this turn's) was present in the request.
        assert!(
            first.text.contains("hello"),
            "first reply should echo the input, got: {}",
            first.text
        );
        assert!(
            first.text.contains("seen 1 user msgs"),
            "first turn should see exactly 1 user message, got: {}",
            first.text
        );

        // --- Turn 2 ---
        bot.send("how are you").expect("send 2");
        let second = tokio::time::timeout(Duration::from_secs(5), responses.next())
            .await
            .expect("turn 2 should not time out")
            .expect("turn 2 should yield a BotResponse");

        assert!(
            second.text.contains("how are you"),
            "second reply should echo the second input, got: {}",
            second.text
        );
        // Memory persisted: turn 2's request includes turn 1's user message,
        // turn 1's assistant reply, AND turn 2's user message -> 2 user msgs.
        assert!(
            second.text.contains("seen 2 user msgs"),
            "second turn should see 2 user messages (memory persisted), got: {}",
            second.text
        );

        bot.shutdown().expect("shutdown should succeed");
    }

    /// `build_system_prompt` composes the time note, injected context, and base
    /// prompt correctly. Exercises the generalized 3-arg signature now living
    /// in [`crate::continual_agent`].
    #[test]
    fn system_prompt_composition() {
        use crate::continual_agent::build_system_prompt;

        // Nothing -> None.
        assert!(build_system_prompt(None, "", None).is_none());

        // Base only -> base verbatim.
        assert_eq!(
            build_system_prompt(None, "", Some("hi")).as_deref(),
            Some("hi")
        );

        // Time only -> time note present.
        let time_only = build_system_prompt(Some("Current time (UTC): now".to_owned()), "", None)
            .expect("some");
        assert!(time_only.contains("Current time"));

        // Time + base -> time note then base, joined by a blank line.
        let both = build_system_prompt(
            Some("Current time (UTC): now".to_owned()),
            "",
            Some("base prompt"),
        )
        .expect("some");
        assert!(both.contains("Current time"));
        assert!(both.contains("base prompt"));

        // All three -> time note, injected, base in order.
        let all = build_system_prompt(
            Some("Current time (UTC): now".to_owned()),
            "injected",
            Some("base"),
        )
        .expect("some");
        assert_eq!(all, "Current time (UTC): now\n\ninjected\n\nbase");
    }

    /// A turn with no system prompt and no time injection still produces a
    /// reply (covers the `system_prompt == None` agent-config branch).
    #[tokio::test]
    async fn bot_works_without_system_prompt() {
        let model = Arc::new(EchoModel::new());
        let bot = Bot::builder(model)
            .inject_time(false)
            .build()
            .await
            .expect("bot should build");

        let mut responses = bot.responses();
        bot.send("ping").expect("send");
        let reply = tokio::time::timeout(Duration::from_secs(5), responses.next())
            .await
            .expect("should not time out")
            .expect("should yield a reply");
        assert!(reply.text.contains("ping"));

        bot.shutdown().expect("shutdown");
    }
}
