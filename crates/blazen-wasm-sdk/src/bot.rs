//! Always-on conversational [`Bot`] for the WASM SDK.
//!
//! Wraps upstream [`blazen_core::bot::Bot`] so JS/TS callers get the same
//! persistent, event-driven agent the Rust + UniFFI APIs expose
//! (`crates/blazen-uniffi/src/bot.rs`): build it via the async
//! [`Bot.create`](Bot::create) factory, drive it with [`send`](Bot::send),
//! consume replies via [`nextResponse`](Bot::next_response), and tear it down
//! with [`shutdown`](Bot::shutdown).
//!
//! ## Why the Bot runs under WASM
//!
//! [`blazen_core::bot::BotBuilder::build`] internally calls `workflow.run(..)`,
//! which spawns the always-on event loop through `blazen_core::runtime::spawn`.
//! On `wasm32-unknown-unknown` that maps to
//! [`wasm_bindgen_futures::spawn_local`] (see `crates/blazen-core/src/runtime.rs`,
//! the `cfg(all(target_arch = "wasm32", not(target_os = "wasi")))` impl), so no
//! Tokio runtime is required and the loop drives itself off the JS microtask
//! queue. `send` / `shutdown` are non-async control-channel emits and
//! `responses()` is an owned broadcast subscription, so the whole surface is
//! WASM-safe.
//!
//! ## Streaming replies — the pull model
//!
//! wasm-bindgen has no stable `Symbol.asyncIterator` bridge, so — exactly like
//! [`WorkflowHandler.nextEvent`](crate::handler::WasmWorkflowHandler::next_event)
//! — replies are surfaced via a pull method [`nextResponse`](Bot::next_response)
//! returning `Promise<string | undefined>` (`undefined` once the bot shuts
//! down). JS callers wrap it in a two-line async generator to get the
//! consumer-facing `responses()` name:
//!
//! ```js
//! async function* responses(bot) {
//!   for (;;) {
//!     const text = await bot.nextResponse();
//!     if (text === undefined) return;
//!     yield text;
//!   }
//! }
//! ```
//!
//! The published JS wrapper layer attaches that generator as `bot.responses()`
//! so the name matches the other bindings; the Rust export only provides the
//! `nextResponse` primitive it is built on.

use std::cell::RefCell;
use std::pin::Pin;
use std::rc::Rc;

use futures_util::{Stream, StreamExt};
use wasm_bindgen::prelude::*;

use blazen_core::bot::{Bot as CoreBot, BotResponse};

use crate::agent::parse_js_tools;
use crate::handler::yield_to_js;
use crate::model::WasmModel;

/// Owned, type-erased reply stream sourced from
/// [`blazen_core::bot::Bot::responses`]. Boxed + pinned so it can live inside
/// the [`Bot`] across `await` points.
type ResponseStream = Pin<Box<dyn Stream<Item = BotResponse> + 'static>>;

/// A running, always-on conversational agent.
///
/// Created via the async [`Bot.create`](Self::create) factory. Drive it with
/// [`send`](Self::send), consume replies via
/// [`nextResponse`](Self::next_response), and tear it down with
/// [`shutdown`](Self::shutdown).
///
/// `Rc<RefCell<…>>` (not `Arc<Mutex<…>>`) because wasm32 is single-threaded —
/// the core `Bot` isn't `Send` once it crosses the wasm-bindgen boundary.
#[wasm_bindgen(js_name = "Bot")]
pub struct Bot {
    inner: Rc<CoreBot>,
    /// Lazily-built reply subscription. Subscribed on first
    /// [`next_response`](Self::next_response) so the same receiver is reused
    /// across calls (re-subscribing would drop interleaved replies).
    stream: Rc<RefCell<Option<ResponseStream>>>,
}

#[wasm_bindgen(js_class = "Bot")]
impl Bot {
    /// Build and start an always-on bot.
    ///
    /// `model` is any [`Model`](crate::model::WasmModel) (a hosted provider or
    /// a `Model.fromJsHandler` local model). `tools` is an optional array of
    /// tool-definition objects in the same shape
    /// [`runAgent`](crate::agent::run_agent) accepts (`{ name, description,
    /// parameters, handler }`), or `undefined`/`null` for no tools.
    ///
    /// `options` is an optional plain JS object:
    /// - `systemPrompt` (string) — prepended to every agentic turn.
    /// - `maxIterations` (number) — cap on tool-call rounds per turn (default 10).
    /// - `historyTokens` (number) — conversation-memory token budget (default 8192).
    /// - `idleTimeoutMs` (number) — shut down after this many ms idle; omitted disables it.
    /// - `costBudgetUsd` (number) — abort once accumulated LLM cost exceeds this ceiling.
    /// - `injectTime` (boolean) — prepend current UTC time + add the current-time tool (default true).
    /// - `summarize` (boolean) — LLM-summarise history before each turn (default false).
    ///
    /// Resolves with the running [`Bot`]. Subscribe (call
    /// [`nextResponse`](Self::next_response) once or hold its Promise) before
    /// the first [`send`](Self::send) to avoid missing that turn's reply.
    ///
    /// # Errors
    ///
    /// Rejects with a stringified error if a tool definition is malformed or
    /// the underlying workflow fails to build / start.
    #[wasm_bindgen(js_name = "create")]
    pub async fn create(
        model: &WasmModel,
        tools: JsValue,
        options: JsValue,
    ) -> Result<Bot, JsValue> {
        let mut builder = CoreBot::builder(model.inner_arc());

        if !tools.is_undefined() && !tools.is_null() {
            for tool in parse_js_tools(&tools)? {
                builder = builder.tool(tool);
            }
        }

        if options.is_object() {
            if let Some(prompt) = reflect_string(&options, "systemPrompt") {
                builder = builder.system_prompt(prompt);
            }
            if let Some(n) = reflect_f64(&options, "maxIterations") {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    builder = builder.max_iterations(n as u32);
                }
            }
            if let Some(n) = reflect_f64(&options, "historyTokens") {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    builder = builder.history_tokens(n as usize);
                }
            }
            if let Some(ms) = reflect_f64(&options, "idleTimeoutMs") {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    builder = builder.idle_timeout(std::time::Duration::from_millis(ms as u64));
                }
            }
            if let Some(ceiling) = reflect_f64(&options, "costBudgetUsd") {
                builder = builder.cost_budget_usd(ceiling);
            }
            if let Some(enabled) = reflect_bool(&options, "injectTime") {
                builder = builder.inject_time(enabled);
            }
            if let Some(enabled) = reflect_bool(&options, "summarize") {
                builder = builder.summarize(enabled);
            }
        }

        let core_bot = builder
            .build()
            .await
            .map_err(|e| JsValue::from_str(&format!("bot build failed: {e}")))?;

        Ok(Self {
            inner: Rc::new(core_bot),
            stream: Rc::new(RefCell::new(None)),
        })
    }

    /// Send a message into the bot, driving one agentic turn.
    ///
    /// Synchronous and non-blocking (mirrors
    /// [`WorkflowHandler.emit`](crate::handler::WasmWorkflowHandler::emit)): the
    /// turn runs on the bot's event loop and its reply arrives on
    /// [`nextResponse`](Self::next_response).
    ///
    /// # Errors
    ///
    /// Rejects if the bot's event loop has already exited (e.g. after
    /// [`shutdown`](Self::shutdown), an idle timeout, or a cost-budget breach).
    #[wasm_bindgen(js_name = "send")]
    pub fn send(&self, text: String) -> Result<(), JsValue> {
        self.inner
            .send(text)
            .map_err(|e| JsValue::from_str(&format!("send failed: {e}")))
    }

    /// Pull the next reply from the bot, resolving with its text.
    ///
    /// Resolves with `undefined` once the bot shuts down (the reply stream
    /// closes). JS callers wrap repeated calls in an async generator to get an
    /// `AsyncIterable` `responses()` — see the module docs. wasm-bindgen's
    /// `Symbol.asyncIterator` support isn't stable enough to wire a real async
    /// iterable from Rust today, so the JS layer does the two-line wrapping,
    /// matching [`WorkflowHandler.nextEvent`](crate::handler::WasmWorkflowHandler::next_event).
    ///
    /// # Errors
    ///
    /// Currently infallible on the happy path; returns a `Result` for parity
    /// with the other pull-style methods.
    #[wasm_bindgen(js_name = "nextResponse")]
    pub async fn next_response(&self) -> Result<JsValue, JsValue> {
        // Give the spawn_local'd bot event loop a chance to make progress
        // before we park on the broadcast stream (workerd — see `yield_to_js`).
        yield_to_js().await;

        // Subscribe on first use. Each subscription starts "from now", so the
        // first call should happen before the first `send` to catch its reply.
        if self.stream.borrow().is_none() {
            let stream: ResponseStream = Box::pin(self.inner.responses());
            *self.stream.borrow_mut() = Some(stream);
        }

        // Take the stream out of its slot to avoid holding a `RefCell` borrow
        // across `next().await` (clippy `await_holding_refcell_ref`). Single-
        // threaded wasm guarantees no concurrent observer of the empty slot.
        let mut stream = self
            .stream
            .borrow_mut()
            .take()
            .ok_or_else(|| JsValue::from_str("response stream slot was unexpectedly empty"))?;

        let next = stream.next().await;

        *self.stream.borrow_mut() = Some(stream);

        match next {
            Some(response) => Ok(JsValue::from_str(&response.text)),
            None => Ok(JsValue::UNDEFINED),
        }
    }

    /// Shut the bot down: terminate the live event loop.
    ///
    /// After this, [`send`](Self::send) fails and
    /// [`nextResponse`](Self::next_response) resolves with `undefined` once the
    /// stream drains.
    ///
    /// # Errors
    ///
    /// Rejects if the event loop has already exited.
    #[wasm_bindgen(js_name = "shutdown")]
    pub fn shutdown(&self) -> Result<(), JsValue> {
        self.inner
            .shutdown()
            .map_err(|e| JsValue::from_str(&format!("shutdown failed: {e}")))
    }
}

/// Read an optional string field off a JS options object.
fn reflect_string(obj: &JsValue, key: &str) -> Option<String> {
    js_sys::Reflect::get(obj, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_string())
}

/// Read an optional number field off a JS options object.
fn reflect_f64(obj: &JsValue, key: &str) -> Option<f64> {
    js_sys::Reflect::get(obj, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_f64())
}

/// Read an optional boolean field off a JS options object. Returns `None` when
/// the key is absent or `undefined` so the builder default is preserved.
fn reflect_bool(obj: &JsValue, key: &str) -> Option<bool> {
    match js_sys::Reflect::get(obj, &JsValue::from_str(key)) {
        Ok(v) if v.is_undefined() || v.is_null() => None,
        Ok(v) => Some(v.is_truthy()),
        Err(_) => None,
    }
}
