//! Functional integration tests for [`ContinualAgent`].
//!
//! These drive a real, live event loop end-to-end against deterministic mock
//! [`Model`]s (no API keys, no network). Every wait is bounded by a
//! [`tokio::time::timeout`] so a hang surfaces as a test failure instead of a
//! stuck suite, and time-sensitive assertions use a [`FixedClock`] so they never
//! race wall-clock.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio_stream::StreamExt;

use blazen_core::continual_agent::clock_from_time_config;
use blazen_core::step::StepOutput;
use blazen_core::{
    BotConfig, ContinualAgent, ContinualAgentParts, InboundMessage, Reaction, TickConfig,
    TimeConfig,
};
use blazen_events::{DynamicEvent, Event, TickEvent};
use blazen_llm::Model;
use blazen_llm::error::BlazenError;
use blazen_llm::types::{ModelRequest, ModelResponse, Role, StreamChunk};
use futures_util::Stream;

// ===========================================================================
// Mock models
// ===========================================================================

/// A deterministic mock model that echoes the last user message back, prefixed
/// with how many user messages it saw in the request (so memory accumulation is
/// observable across turns). Mirrors the `EchoModel` in `bot.rs`'s test module.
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

        Ok(canned(format!("[seen {user_count} user msgs] {last_user}")))
    }

    async fn stream(
        &self,
        _request: ModelRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
    {
        Ok(Box::pin(futures_util::stream::empty()))
    }
}

/// A mock model that captures the *system* prompt it received into a shared
/// slot, then replies with a fixed string. Lets tests assert on what the agent
/// composed and handed the model (time note + injected context + base prompt).
struct CapturingModel {
    id: String,
    /// The system-role message content from the most recent request.
    last_system: Arc<Mutex<Option<String>>>,
    reply: String,
}

impl CapturingModel {
    fn new(reply: impl Into<String>) -> (Self, Arc<Mutex<Option<String>>>) {
        let last_system = Arc::new(Mutex::new(None));
        let model = Self {
            id: "capturing-mock".to_owned(),
            last_system: Arc::clone(&last_system),
            reply: reply.into(),
        };
        (model, last_system)
    }
}

#[async_trait]
impl Model for CapturingModel {
    fn model_id(&self) -> &str {
        &self.id
    }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
        let system = request
            .messages
            .iter()
            .find(|m| m.role == Role::System)
            .and_then(|m| m.content.text_content());
        *self.last_system.lock().await = system;
        Ok(canned(self.reply.clone()))
    }

    async fn stream(
        &self,
        _request: ModelRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
    {
        Ok(Box::pin(futures_util::stream::empty()))
    }
}

/// Build a minimal canned [`ModelResponse`] carrying `content` and nothing else.
fn canned(content: String) -> ModelResponse {
    ModelResponse {
        content: Some(content),
        tool_calls: vec![],
        reasoning: None,
        citations: vec![],
        artifacts: vec![],
        usage: None,
        model: "mock".to_owned(),
        finish_reason: Some("stop".to_owned()),
        cost: None,
        timing: None,
        images: vec![],
        audio: vec![],
        videos: vec![],
        metadata: serde_json::Value::Null,
        dialects: blazen_llm::types::Dialects::default(),
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

/// A `BotConfig` with time injection disabled (cheap, deterministic turns) and
/// the given subscriptions.
fn config_no_time(subscriptions: Vec<String>) -> BotConfig {
    BotConfig {
        time: TimeConfig {
            enabled: false,
            timezone: "UTC".to_owned(),
            fixed_epoch_ms: None,
        },
        subscriptions,
        ..BotConfig::default()
    }
}

/// Parts with the given model, clock derived from `config.time`, no tools, no
/// context provider, and the given reactions.
fn parts_with(
    model: Arc<dyn Model>,
    config: &BotConfig,
    reactions: HashMap<String, Reaction>,
) -> ContinualAgentParts {
    ContinualAgentParts {
        model,
        clock: clock_from_time_config(&config.time),
        tools: Vec::new(),
        context_provider: None,
        reactions,
    }
}

/// Bounded wait for the next [`BotResponse`] off a responses stream.
async fn next_response<S>(stream: &mut S) -> blazen_core::BotResponse
where
    S: Stream<Item = blazen_core::BotResponse> + Unpin,
{
    tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("response should arrive within timeout")
        .expect("stream should yield a BotResponse")
}

// ===========================================================================
// 1. Custom-event -> agentic turn
// ===========================================================================

/// Emitting a subscribed custom `DynamicEvent` drives an agentic turn and the
/// model's reply (plus the event payload it rendered) lands on `responses()`.
#[tokio::test]
async fn custom_event_drives_agentic_turn() {
    let config = config_no_time(vec!["MarketTick".to_owned()]);
    let (model, _sys) = CapturingModel::new("AGENTIC REPLY");
    let parts = parts_with(Arc::new(model), &config, HashMap::new());

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");

    let mut responses = agent.responses();

    agent
        .emit(DynamicEvent::from_json(
            "MarketTick",
            serde_json::json!({ "price": 100 }),
        ))
        .expect("emit should enqueue");

    let reply = next_response(&mut responses).await;
    assert_eq!(
        reply.text, "AGENTIC REPLY",
        "the subscribed custom event should drive an agentic turn yielding the model reply"
    );

    agent.shutdown().expect("shutdown");
}

/// The custom event's JSON payload is rendered into the user message the model
/// receives (proves payload propagation into the turn, not just dispatch).
#[tokio::test]
async fn custom_event_payload_is_rendered_into_turn() {
    let config = config_no_time(vec!["MarketTick".to_owned()]);
    // CapturingModel records system; to inspect the USER message we use an
    // EchoModel which echoes the last user message text back on the stream.
    let model = Arc::new(EchoModel::new());
    let parts = parts_with(model, &config, HashMap::new());

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    agent
        .emit(DynamicEvent::from_json(
            "MarketTick",
            serde_json::json!({ "price": 4242 }),
        ))
        .expect("emit");

    let reply = next_response(&mut responses).await;
    // render_turn_input wraps a non-InboundMessage event in a JSON envelope
    // naming the type and embedding the serialized payload; EchoModel echoes it.
    assert!(
        reply.text.contains("MarketTick"),
        "rendered turn input should name the event type, got: {}",
        reply.text
    );
    assert!(
        reply.text.contains("4242"),
        "rendered turn input should embed the event payload, got: {}",
        reply.text
    );

    agent.shutdown().expect("shutdown");
}

// ===========================================================================
// 2. send(text) path
// ===========================================================================

/// `send(text)` emits an `InboundMessage`, drives a turn, and yields the reply.
#[tokio::test]
async fn send_text_drives_turn() {
    let config = config_no_time(vec![InboundMessage::event_type().to_owned()]);
    let model = Arc::new(EchoModel::new());
    let parts = parts_with(model, &config, HashMap::new());

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    agent.send("hello there").expect("send");
    let reply = next_response(&mut responses).await;

    assert!(
        reply.text.contains("hello there"),
        "reply should echo the sent text, got: {}",
        reply.text
    );
    assert!(
        reply.text.contains("seen 1 user msgs"),
        "first turn should carry exactly one user message, got: {}",
        reply.text
    );

    agent.shutdown().expect("shutdown");
}

// ===========================================================================
// 3. Per-turn context hook
// ===========================================================================

/// A `context_provider` closure injects a sentinel string into the system
/// prompt the model receives for the turn.
#[tokio::test]
async fn context_provider_injects_into_system_prompt() {
    const SENTINEL: &str = "SENTINEL_CTX_8f3a";

    let config = config_no_time(vec![InboundMessage::event_type().to_owned()]);
    let (model, last_system) = CapturingModel::new("ok");

    let provider: blazen_core::SharedContextProvider = Arc::new(
        |_ctx: &blazen_core::Context, _evt: &dyn blazen_events::AnyEvent| {
            Box::pin(async move { SENTINEL.to_owned() })
                as Pin<Box<dyn std::future::Future<Output = String> + Send>>
        },
    );

    let parts = ContinualAgentParts {
        model: Arc::new(model),
        clock: clock_from_time_config(&config.time),
        tools: Vec::new(),
        context_provider: Some(provider),
        reactions: HashMap::new(),
    };

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    agent.send("trigger").expect("send");
    let _ = next_response(&mut responses).await;

    let captured = last_system.lock().await.clone();
    let captured = captured.expect("model should have received a system prompt");
    assert!(
        captured.contains(SENTINEL),
        "per-turn context should be injected into the system prompt, got: {captured}"
    );

    agent.shutdown().expect("shutdown");
}

// ===========================================================================
// 4. Injectable FixedClock
// ===========================================================================

/// With `TimeConfig::fixed_epoch_ms` set, the time note in the system prompt
/// renders the FIXED instant, not wall-clock.
#[tokio::test]
async fn fixed_clock_renders_fixed_time_in_prompt() {
    // 2021-01-01T00:00:00Z
    let config = BotConfig {
        time: TimeConfig {
            enabled: true,
            timezone: "UTC".to_owned(),
            fixed_epoch_ms: Some(1_609_459_200_000),
        },
        subscriptions: vec![InboundMessage::event_type().to_owned()],
        ..BotConfig::default()
    };
    let (model, last_system) = CapturingModel::new("ok");
    let parts = parts_with(Arc::new(model), &config, HashMap::new());

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    agent.send("what time is it").expect("send");
    let _ = next_response(&mut responses).await;

    let captured = last_system
        .lock()
        .await
        .clone()
        .expect("model should have received a system prompt");
    assert!(
        captured.contains("Current time (UTC): 2021-01-01T00:00:00+00:00"),
        "the fixed clock instant should be rendered into the prompt, got: {captured}"
    );

    agent.shutdown().expect("shutdown");
}

// ===========================================================================
// 5. Interval tick
// ===========================================================================

/// With `tick.interval_ms` set and a `TickEvent` subscription, a turn fires
/// on its own (no external emit) within a bounded timeout.
#[tokio::test]
async fn interval_tick_self_drives_a_turn() {
    let config = BotConfig {
        time: TimeConfig {
            enabled: false,
            timezone: "UTC".to_owned(),
            fixed_epoch_ms: None,
        },
        tick: TickConfig {
            interval_ms: Some(50),
            cron: None,
            use_time_timezone: false,
        },
        subscriptions: vec![TickEvent::event_type().to_owned()],
        ..BotConfig::default()
    };
    let (model, _sys) = CapturingModel::new("TICK REPLY");
    let parts = parts_with(Arc::new(model), &config, HashMap::new());

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    // No emit/send: the only thing that can drive a turn is the interval tick.
    let reply = next_response(&mut responses).await;
    assert_eq!(
        reply.text, "TICK REPLY",
        "the interval tick should self-drive an agentic turn without external input"
    );

    agent.shutdown().expect("shutdown");
}

// ===========================================================================
// 6. snapshot -> resume
// ===========================================================================

/// Snapshotting after a turn and resuming preserves the conversation history:
/// a follow-up turn on the resumed agent sees the prior exchange's messages.
#[tokio::test]
async fn snapshot_then_resume_preserves_history() {
    let subscriptions = vec![InboundMessage::event_type().to_owned()];

    // --- Phase 1: build, send one message, capture the reply + snapshot ---
    let config1 = config_no_time(subscriptions.clone());
    let model1 = Arc::new(EchoModel::new());
    let parts1 = parts_with(model1, &config1, HashMap::new());

    let agent = ContinualAgent::build(config1.clone(), parts1)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    agent.send("first message").expect("send 1");
    let first = next_response(&mut responses).await;
    assert!(
        first.text.contains("seen 1 user msgs"),
        "turn 1 should see exactly one user message, got: {}",
        first.text
    );

    let snapshot = agent.snapshot().await.expect("snapshot should capture");
    agent.shutdown().expect("shutdown original");

    // --- Phase 2: resume against the snapshot, send a follow-up ---
    let config2 = config_no_time(subscriptions);
    let model2 = Arc::new(EchoModel::new());
    let parts2 = parts_with(model2, &config2, HashMap::new());

    let resumed = ContinualAgent::resume(config2, parts2, snapshot)
        .await
        .expect("resume should succeed");
    let mut resumed_responses = resumed.responses();

    resumed.send("second message").expect("send 2");
    let second = next_response(&mut resumed_responses).await;

    assert!(
        second.text.contains("second message"),
        "resumed turn should echo the follow-up, got: {}",
        second.text
    );
    // History intact across resume: phase-1 user msg + phase-1 assistant reply
    // + phase-2 user msg => the request carries TWO user messages.
    assert!(
        second.text.contains("seen 2 user msgs"),
        "resumed agent should see prior history (2 user msgs), got: {}",
        second.text
    );

    resumed.shutdown().expect("shutdown resumed");
}

// ===========================================================================
// 7. Bot back-compat
// ===========================================================================

/// The `Bot` preset (which folds onto `ContinualAgent`) still does a full
/// send -> responses round-trip.
#[tokio::test]
async fn bot_back_compat_send_receive() {
    use blazen_core::Bot;

    let model = Arc::new(EchoModel::new());
    let bot = Bot::builder(model)
        .system_prompt("You are a test bot.")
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
    assert!(
        reply.text.contains("ping"),
        "bot reply should echo the input, got: {}",
        reply.text
    );

    bot.shutdown().expect("shutdown");
}

// ===========================================================================
// 8. Custom reaction override
// ===========================================================================

/// A `Reaction::Custom` handler runs instead of an agentic turn for its event
/// type: the custom flag flips, the model is never called, and no `BotResponse`
/// is produced for that event.
#[tokio::test]
async fn custom_reaction_overrides_agentic_turn() {
    let flag = Arc::new(AtomicBool::new(false));
    let flag_for_step = Arc::clone(&flag);

    // Custom reaction: flip a flag, emit no BotResponse.
    let custom: blazen_core::step::StepFn = Arc::new(move |_event, _ctx| {
        let flag = Arc::clone(&flag_for_step);
        Box::pin(async move {
            flag.store(true, Ordering::SeqCst);
            Ok(StepOutput::None)
        })
    });

    let mut reactions = HashMap::new();
    reactions.insert("CustomThing".to_owned(), Reaction::Custom(custom));

    let config = config_no_time(vec!["CustomThing".to_owned()]);
    // The model would panic the assertion below if called: use a model whose
    // call we can detect. EchoModel increments `calls`; assert it stays 0.
    let model = Arc::new(EchoModel::new());
    let model_probe = Arc::clone(&model);
    let parts = parts_with(model, &config, reactions);

    let agent = ContinualAgent::build(config, parts)
        .await
        .expect("agent should build");
    let mut responses = agent.responses();

    agent
        .emit(DynamicEvent::from_json(
            "CustomThing",
            serde_json::json!({}),
        ))
        .expect("emit");

    // Poll for the flag to flip, bounded. The custom step is the only handler
    // for this event, so it must run.
    let flipped = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if flag.load(Ordering::SeqCst) {
                break true;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("custom reaction should run within timeout");
    assert!(flipped, "custom reaction should have flipped the flag");

    // No agentic turn ran: the model was never invoked, so no BotResponse is
    // produced. A bounded wait on the stream should time out (empty).
    let no_response = tokio::time::timeout(Duration::from_millis(300), responses.next()).await;
    assert!(
        no_response.is_err(),
        "custom reaction must NOT produce a BotResponse, got: {no_response:?}"
    );
    assert_eq!(
        model_probe.calls.load(Ordering::SeqCst),
        0,
        "custom reaction must NOT invoke the LLM"
    );

    agent.shutdown().expect("shutdown");
}
