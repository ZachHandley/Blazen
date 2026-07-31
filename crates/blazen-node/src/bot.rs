//! Always-on conversational [`Bot`](blazen_core::bot::Bot) bindings.
//!
//! A [`JsBot`] is a persistent, event-driven agent: configure it via
//! [`JsBotBuilder`], [`build`](JsBotBuilder::build) it into a running bot,
//! drive it with [`send`](JsBot::send), consume replies via
//! [`responses`](JsBot::responses), and tear it down with
//! [`shutdown`](JsBot::shutdown).
//!
//! ## Shape
//!
//! Construction mirrors the JS [`WorkflowBuilder`](crate::workflow::JsWorkflowBuilder)
//! idiom: [`JsBotBuilder`] exposes chainable interior-mutability setters and a
//! single async [`build`](JsBotBuilder::build) that wires the live workflow and
//! starts its loop, yielding a [`JsBot`]. Tools are registered exactly as the
//! agent loop does — a `Vec<JsToolDef>` of definitions plus a single JS tool
//! handler callback (`(toolName, args) => result`) bridged through the shared
//! [`JsToolWrapper`](crate::agent::JsToolWrapper).
//!
//! ## Streaming replies
//!
//! [`responses`](JsBot::responses) follows the same `ThreadsafeFunction`
//! fire-and-forget pattern as
//! [`WorkflowHandler.streamEvents`](crate::workflow::JsWorkflowHandler): it
//! pumps the core [`Bot::responses`](blazen_core::bot::Bot::responses) stream
//! on the shared runtime and invokes the JS callback with a [`JsBotResponse`]
//! per reply.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use napi::Status;
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use tokio_stream::StreamExt;

use blazen_core::bot::{Bot as CoreBot, BotResponse as CoreBotResponse};
use blazen_core::runtime;

use crate::agent::{JsToolDef, JsToolWrapper, ToolHandlerTsfn};
use crate::error::workflow_error_to_napi;
use crate::providers::JsModel;
use crate::providers::model::arc_from_js_model;

// ---------------------------------------------------------------------------
// JsBotResponse
// ---------------------------------------------------------------------------

/// The bot's reply for one turn, delivered to the `responses()` callback.
///
/// Mirrors [`blazen_core::bot::BotResponse`].
#[napi(object, js_name = "BotResponse")]
pub struct JsBotResponse {
    /// The assistant's reply text for this turn.
    pub text: String,
}

impl From<&CoreBotResponse> for JsBotResponse {
    fn from(r: &CoreBotResponse) -> Self {
        Self {
            text: r.text.clone(),
        }
    }
}

/// Stream callback: receives a typed [`JsBotResponse`], returns nothing
/// meaningful. `CalleeHandled = false` to avoid the error-first convention;
/// `Weak = true` so it does not keep Node.js alive.
type BotResponseCallbackTsfn =
    ThreadsafeFunction<JsBotResponse, Unknown<'static>, JsBotResponse, Status, false, true>;

// ---------------------------------------------------------------------------
// JsBotBuilder
// ---------------------------------------------------------------------------

/// Mutable builder state, kept behind a `Mutex` so the napi builder can
/// expose chainable `&self` setters (matching `JsWorkflowBuilder`).
struct BotBuilderState {
    model: Arc<dyn blazen_llm::Model>,
    system_prompt: Option<String>,
    tools: Vec<JsToolDef>,
    tool_handler: Option<Arc<ToolHandlerTsfn>>,
    max_iterations: Option<u32>,
    history_tokens: Option<u32>,
    idle_timeout_secs: Option<f64>,
    cost_budget_usd: Option<f64>,
    inject_time: Option<bool>,
    summarize: Option<bool>,
}

/// Fluent builder for a [`JsBot`].
///
/// Obtain one with `new BotBuilder(model)` or [`JsBot::builder`]. All
/// configuration methods take `&self` and return `&Self` so they can be
/// chained from JavaScript; the async [`build`](Self::build) consumes the
/// builder.
///
/// ```javascript
/// import { Model, BotBuilder } from "blazen";
///
/// const model = Model.openai({ apiKey: "sk-..." });
/// const bot = await new BotBuilder(model)
///   .systemPrompt("You are concise.")
///   .idleTimeout(300)
///   .costBudgetUsd(1.0)
///   .build();
/// ```
#[napi(js_name = "BotBuilder")]
pub struct JsBotBuilder {
    inner: Mutex<Option<BotBuilderState>>,
}

#[napi]
#[allow(
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_value
)]
impl JsBotBuilder {
    /// Start a builder for the given chat `Model` handle.
    #[napi(constructor)]
    pub fn new(model: &JsModel) -> Result<Self> {
        Ok(Self {
            inner: Mutex::new(Some(BotBuilderState {
                model: arc_from_js_model(model)?,
                system_prompt: None,
                tools: Vec::new(),
                tool_handler: None,
                max_iterations: None,
                history_tokens: None,
                idle_timeout_secs: None,
                cost_budget_usd: None,
                inject_time: None,
                summarize: None,
            })),
        })
    }

    /// Set the system prompt prepended to every agentic turn.
    #[napi(js_name = "systemPrompt")]
    pub fn system_prompt(&self, prompt: String) -> Result<&Self> {
        self.with_state(|s| s.system_prompt = Some(prompt))
    }

    /// Register the tools the bot's agent may call, dispatched through a
    /// single JS handler `(toolName, args) => result`. The names in each
    /// [`JsToolDef`] must match the names the handler dispatches on.
    #[napi(
        js_name = "tools",
        ts_args_type = "tools: Array<ToolDef>, handler: (toolName: string, args: any) => any | Promise<any>"
    )]
    pub fn tools(&self, tools: Vec<JsToolDef>, handler: ToolHandlerTsfn) -> Result<&Self> {
        self.with_state(|s| {
            s.tools = tools;
            s.tool_handler = Some(Arc::new(handler));
        })
    }

    /// Cap the number of agentic tool-call rounds per turn (default 10).
    #[napi(js_name = "maxIterations")]
    pub fn max_iterations(&self, n: u32) -> Result<&Self> {
        self.with_state(|s| s.max_iterations = Some(n))
    }

    /// Cap the conversation-memory window at this many estimated tokens
    /// (default 8192).
    #[napi(js_name = "historyTokens")]
    pub fn history_tokens(&self, n: u32) -> Result<&Self> {
        self.with_state(|s| s.history_tokens = Some(n))
    }

    /// Shut the bot down after this many seconds elapse with no message
    /// processed. Omit to disable the idle timeout.
    #[napi(js_name = "idleTimeout")]
    pub fn idle_timeout(&self, secs: f64) -> Result<&Self> {
        self.with_state(|s| s.idle_timeout_secs = Some(secs))
    }

    /// Abort the bot once accumulated LLM cost exceeds this USD ceiling.
    /// Omit to disable the budget guard.
    #[napi(js_name = "costBudgetUsd")]
    pub fn cost_budget_usd(&self, ceiling: f64) -> Result<&Self> {
        self.with_state(|s| s.cost_budget_usd = Some(ceiling))
    }

    /// When `true` (the default), prepend the current UTC time to the system
    /// prompt each turn and add the current-time tool.
    #[napi(js_name = "injectTime")]
    pub fn inject_time(&self, enabled: bool) -> Result<&Self> {
        self.with_state(|s| s.inject_time = Some(enabled))
    }

    /// When `true`, compact conversation history via LLM summarization before
    /// each turn (default `false`).
    #[napi]
    pub fn summarize(&self, enabled: bool) -> Result<&Self> {
        self.with_state(|s| s.summarize = Some(enabled))
    }

    /// Build the bot: wire the live workflow and start its event loop.
    /// Consumes the builder.
    #[napi]
    pub async fn build(&self) -> Result<JsBot> {
        let state = {
            let mut guard = self.inner.lock().expect("poisoned");
            guard.take().ok_or_else(Self::consumed_error)?
        };

        let mut builder = CoreBot::builder(state.model);
        if let Some(prompt) = state.system_prompt {
            builder = builder.system_prompt(prompt);
        }
        if let (Some(handler), false) = (state.tool_handler, state.tools.is_empty()) {
            for tool in JsToolWrapper::build_tools(state.tools, &handler) {
                builder = builder.tool(tool);
            }
        }
        if let Some(n) = state.max_iterations {
            builder = builder.max_iterations(n);
        }
        if let Some(n) = state.history_tokens {
            builder = builder.history_tokens(n as usize);
        }
        if let Some(secs) = state.idle_timeout_secs {
            builder = builder.idle_timeout(Duration::from_secs_f64(secs));
        }
        if let Some(ceiling) = state.cost_budget_usd {
            builder = builder.cost_budget_usd(ceiling);
        }
        if let Some(enabled) = state.inject_time {
            builder = builder.inject_time(enabled);
        }
        if let Some(enabled) = state.summarize {
            builder = builder.summarize(enabled);
        }

        let core_bot = builder.build().await.map_err(workflow_error_to_napi)?;
        Ok(JsBot {
            inner: Arc::new(core_bot),
        })
    }
}

impl JsBotBuilder {
    /// Apply `f` to the live builder state behind the lock, returning `&self`
    /// for chaining, or the consumed error if `build()` already ran.
    fn with_state(&self, f: impl FnOnce(&mut BotBuilderState)) -> Result<&Self> {
        let mut guard = self.inner.lock().expect("poisoned");
        let state = guard.as_mut().ok_or_else(Self::consumed_error)?;
        f(state);
        Ok(self)
    }

    fn consumed_error() -> napi::Error {
        napi::Error::new(
            Status::GenericFailure,
            "BotBuilder already consumed (build() was called)",
        )
    }
}

// ---------------------------------------------------------------------------
// JsBot
// ---------------------------------------------------------------------------

/// A running, always-on conversational agent.
///
/// Created via [`JsBotBuilder::build`]. Drive it with [`send`](Self::send),
/// consume replies via [`responses`](Self::responses), and tear it down with
/// [`shutdown`](Self::shutdown).
#[napi(js_name = "Bot")]
pub struct JsBot {
    inner: Arc<CoreBot>,
}

#[napi]
#[allow(clippy::must_use_candidate, clippy::missing_errors_doc)]
impl JsBot {
    /// Start a [`JsBotBuilder`] for the given chat `Model` handle.
    #[napi(factory)]
    pub fn builder(model: &JsModel) -> Result<JsBotBuilder> {
        JsBotBuilder::new(model)
    }

    /// Send a message into the bot, driving one agentic turn.
    ///
    /// Non-blocking: the turn runs on the bot's event loop; its reply arrives
    /// on the [`responses`](Self::responses) stream. Throws if the bot's loop
    /// has already exited (after [`shutdown`](Self::shutdown), an idle
    /// timeout, or a cost-budget breach).
    #[napi]
    pub fn send(&self, text: String) -> Result<()> {
        self.inner.send(text).map_err(workflow_error_to_napi)
    }

    /// Stream the bot's replies to `onResponse` until the bot shuts down.
    ///
    /// Returns immediately; the pump runs on the shared runtime, invoking the
    /// callback with a [`JsBotResponse`] per reply. Each call subscribes from
    /// the current point in time (replies emitted before the call are not
    /// replayed), so subscribe before sending the first message to avoid
    /// missing its reply.
    #[napi(
        js_name = "responses",
        ts_args_type = "onResponse: (response: BotResponse) => void"
    )]
    pub fn responses(&self, on_response: BotResponseCallbackTsfn) {
        let inner = Arc::clone(&self.inner);
        let on_response = Arc::new(on_response);
        runtime::spawn(async move {
            let mut stream = inner.responses();
            while let Some(response) = stream.next().await {
                let _ = on_response.call(
                    JsBotResponse::from(&response),
                    ThreadsafeFunctionCallMode::NonBlocking,
                );
            }
        });
    }

    /// Shut the bot down: terminate the live event loop. After this,
    /// [`send`](Self::send) will throw.
    #[napi]
    pub fn shutdown(&self) -> Result<()> {
        self.inner.shutdown().map_err(workflow_error_to_napi)
    }

    /// Capture a serializable snapshot of the bot's current state (including
    /// its persisted conversation memory) as a JSON string, without stopping
    /// the loop.
    #[napi]
    pub async fn snapshot(&self) -> Result<String> {
        let snap = self
            .inner
            .snapshot()
            .await
            .map_err(workflow_error_to_napi)?;
        snap.to_json().map_err(workflow_error_to_napi)
    }
}
