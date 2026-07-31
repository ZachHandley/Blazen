//! Always-on conversational [`Bot`] for the Python binding.
//!
//! Wraps upstream [`blazen_core::bot::Bot`] so Python callers get the same
//! persistent, event-driven agent the Rust API exposes: configure it via
//! [`BotBuilder`](PyBotBuilder), [`build`](PyBotBuilder::build) it into a
//! running [`Bot`](PyBot), drive it with [`send`](PyBot::send), consume replies
//! via [`responses`](PyBot::responses), and tear it down with
//! [`shutdown`](PyBot::shutdown).
//!
//! ## Shape
//!
//! Construction is two-phase, mirroring the UniFFI `BotBuilder` and the
//! [`run_agent`](crate::agent) precedent rather than a fluent
//! interior-mutability chain: `Bot.builder(model, ...)` captures all config up
//! front and the async `build()` wires the live workflow + starts its loop.
//! This avoids needing an async `__new__` (PyO3's `#[new]` is synchronous) and
//! keeps the running [`Bot`](PyBot) handle immutable.
//!
//! ## Streaming replies
//!
//! [`responses`](PyBot::responses) returns a `_BotResponseStream` async
//! iterator modeled on
//! [`PyEventStream`](crate::workflow::handler::PyEventStream): it pins the core
//! [`Bot::responses`](blazen_core::bot::Bot::responses) stream behind a
//! [`Mutex`] and drives it one [`BotResponse`](blazen_core::bot::BotResponse)
//! per `__anext__`, surfacing `StopAsyncIteration` when the bot shuts down.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use tokio::sync::Mutex;
use tokio_stream::{Stream, StreamExt};

use blazen_core::bot::{Bot as CoreBot, BotResponse as CoreBotResponse};
use blazen_llm::Tool;

use crate::agent::PyToolDef;
use crate::core_types::PyWorkflowSnapshot;
use crate::error::BlazenPyError;
use crate::providers::PyModel;
use crate::providers::model::arc_from_bound;

/// Pinned boxed stream over the bot's [`BotResponse`] replies.
type PinnedResponseStream = Pin<Box<dyn Stream<Item = CoreBotResponse> + Send>>;

// ---------------------------------------------------------------------------
// PyBotBuilder
// ---------------------------------------------------------------------------

/// Builder for a [`Bot`](PyBot).
///
/// Obtain one via ``Bot.builder(model, ...)`` with all knobs supplied up
/// front, then ``await builder.build()`` to wire the live workflow and start
/// its event loop.
#[gen_stub_pyclass]
#[pyclass(name = "BotBuilder")]
pub struct PyBotBuilder {
    model: Arc<dyn blazen_llm::Model>,
    system_prompt: Option<String>,
    tools: Vec<Arc<dyn Tool>>,
    max_iterations: u32,
    history_tokens: usize,
    idle_timeout_ms: Option<u64>,
    cost_budget_usd: Option<f64>,
    inject_time: bool,
    summarize: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyBotBuilder {
    /// Build the bot: wire the live workflow and start its event loop.
    ///
    /// Returns a running [`Bot`](PyBot). Raises if the underlying workflow
    /// fails to build or start.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, Bot]", imports = ("typing",)))]
    fn build<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut builder = CoreBot::builder(self.model.clone())
            .max_iterations(self.max_iterations)
            .history_tokens(self.history_tokens)
            .inject_time(self.inject_time)
            .summarize(self.summarize);

        if let Some(prompt) = self.system_prompt.clone() {
            builder = builder.system_prompt(prompt);
        }
        for tool in &self.tools {
            builder = builder.tool(tool.clone());
        }
        if let Some(ms) = self.idle_timeout_ms {
            builder = builder.idle_timeout(Duration::from_millis(ms));
        }
        if let Some(ceiling) = self.cost_budget_usd {
            builder = builder.cost_budget_usd(ceiling);
        }

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let core_bot = builder.build().await.map_err(BlazenPyError::from)?;
            Ok(PyBot {
                inner: Arc::new(core_bot),
            })
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "BotBuilder(model={:?}, tools={}, max_iterations={})",
            self.model.model_id(),
            self.tools.len(),
            self.max_iterations
        )
    }
}

// ---------------------------------------------------------------------------
// PyBot
// ---------------------------------------------------------------------------

/// A running, always-on conversational agent.
///
/// Created via ``await Bot.builder(model, ...).build()``. Drive it with
/// [`send`](Self::send), consume replies via [`responses`](Self::responses),
/// and tear it down with [`shutdown`](Self::shutdown).
///
/// The core [`Bot`](blazen_core::bot::Bot)'s methods take `&self`, so the owned
/// `inner` behind a shared [`Arc`] is all that is required.
#[gen_stub_pyclass]
#[pyclass(name = "Bot")]
pub struct PyBot {
    inner: Arc<CoreBot>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyBot {
    /// Start building a bot for the given completion model.
    ///
    /// All configuration is supplied here up front; ``await`` the returned
    /// builder's ``build()`` to obtain a running [`Bot`](PyBot).
    ///
    /// Args:
    ///     model: The completion model to drive.
    ///     system_prompt: Optional system prompt prepended to every turn.
    ///     tools: ``ToolDef`` objects the bot's agent may invoke.
    ///     max_iterations: Cap on agentic tool-call rounds per turn (default 10).
    ///     history_tokens: Conversation-memory token budget (default 8192).
    ///     idle_timeout_ms: Shut down after this many ms with no message; ``None``
    ///         disables the idle timeout.
    ///     cost_budget_usd: Abort once accumulated LLM cost exceeds this USD
    ///         ceiling; ``None`` disables the budget guard.
    ///     inject_time: When ``True`` (default), prepend the current UTC time to
    ///         the system prompt each turn and add the current-time tool.
    ///     summarize: When ``True``, compact conversation history via LLM
    ///         summarization before each turn (default ``False``).
    ///
    /// Example:
    /// ```text
    ///  >>> bot = await Bot.builder(Model.openai(), system_prompt="be terse").build()
    ///  >>> stream = bot.responses()
    ///  >>> bot.send("hello")
    ///  >>> async for reply in stream:
    ///  ...     print(reply)
    ///  >>> bot.shutdown()
    /// ```
    #[staticmethod]
    #[pyo3(signature = (
        model,
        *,
        system_prompt=None,
        tools=None,
        max_iterations=10,
        history_tokens=8192,
        idle_timeout_ms=None,
        cost_budget_usd=None,
        inject_time=true,
        summarize=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn builder(
        py: Python<'_>,
        model: Bound<'_, PyModel>,
        system_prompt: Option<String>,
        tools: Option<Vec<PyRef<'_, PyToolDef>>>,
        max_iterations: u32,
        history_tokens: usize,
        idle_timeout_ms: Option<u64>,
        cost_budget_usd: Option<f64>,
        inject_time: bool,
        summarize: bool,
    ) -> PyResult<PyBotBuilder> {
        let model = arc_from_bound(&model);
        let rust_tools = match tools {
            Some(defs) => build_core_tools(py, &defs)?,
            None => Vec::new(),
        };
        Ok(PyBotBuilder {
            model,
            system_prompt,
            tools: rust_tools,
            max_iterations,
            history_tokens,
            idle_timeout_ms,
            cost_budget_usd,
            inject_time,
            summarize,
        })
    }

    /// Send a message into the bot, driving one agentic turn.
    ///
    /// Non-blocking: the turn runs on the bot's event loop; its reply arrives
    /// on the [`responses`](Self::responses) stream. The core ``send`` is
    /// synchronous (it just emits an event), so this method is sync too.
    ///
    /// Raises ``RuntimeError`` if the bot's event loop has already exited
    /// (e.g. after [`shutdown`](Self::shutdown), an idle timeout, or a
    /// cost-budget breach).
    fn send(&self, text: String) -> PyResult<()> {
        self.inner.send(text).map_err(BlazenPyError::from)?;
        Ok(())
    }

    /// Subscribe to the bot's replies.
    ///
    /// Returns a ``_BotResponseStream`` async iterator yielding each reply's
    /// text. Each call returns a fresh stream starting from the current point
    /// in time (replies emitted before the call are not replayed), so subscribe
    /// before sending the first message to avoid missing its reply.
    fn responses(&self) -> PyBotResponseStream {
        let stream: PinnedResponseStream = Box::pin(self.inner.responses());
        PyBotResponseStream {
            stream: Arc::new(Mutex::new(stream)),
        }
    }

    /// Shut the bot down: terminate the live event loop.
    ///
    /// After this, [`send`](Self::send) will fail. Synchronous, matching the
    /// core ``shutdown``.
    ///
    /// Raises ``RuntimeError`` if the event loop has already exited.
    fn shutdown(&self) -> PyResult<()> {
        self.inner.shutdown().map_err(BlazenPyError::from)?;
        Ok(())
    }

    /// Capture a [`WorkflowSnapshot`](crate::core_types::PyWorkflowSnapshot) of
    /// the bot's current state (including its persisted conversation memory)
    /// without stopping the loop.
    ///
    /// Raises ``RuntimeError`` if the event loop has already exited.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, WorkflowSnapshot]", imports = ("typing",)))]
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let snapshot = inner.snapshot().await.map_err(BlazenPyError::from)?;
            Ok(PyWorkflowSnapshot { inner: snapshot })
        })
    }

    fn __repr__(&self) -> String {
        "Bot(...)".to_owned()
    }
}

// ---------------------------------------------------------------------------
// PyBotResponseStream -- async iterator over the bot's replies
// ---------------------------------------------------------------------------

/// Async iterator over a [`Bot`](PyBot)'s reply texts.
///
/// Implements the Python `__aiter__` / `__anext__` protocol so it can be used
/// with `async for`. Each `__anext__` yields the next reply's text; when the
/// bot shuts down (its event loop terminates) the underlying stream closes and
/// `StopAsyncIteration` is raised.
#[gen_stub_pyclass]
#[pyclass(name = "_BotResponseStream")]
pub struct PyBotResponseStream {
    stream: Arc<Mutex<PinnedResponseStream>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyBotResponseStream {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    // NOTE: `__anext__` is intentionally a manual `future_into_py` wrapper.
    // PyO3 0.28's async-iterator protocol uses a separate call-convention path
    // for `__anext__` / `__aiter__` and does not yet accept a native
    // `async fn` returning an awaitable (matches PyEventStream / CompletionStream).
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, builtins.str]", imports = ("typing", "builtins")))]
    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let stream = self.stream.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut guard = stream.lock().await;
            match guard.next().await {
                Some(response) => Ok(response.text),
                None => Err(pyo3::exceptions::PyStopAsyncIteration::new_err(
                    "bot has shut down",
                )),
            }
        })
    }

    fn __repr__(&self) -> String {
        "_BotResponseStream(...)".to_owned()
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Turn a list of [`ToolDef`](PyToolDef) into `Arc<dyn Tool>` objects the core
/// [`BotBuilder`](blazen_core::bot::BotBuilder) accepts.
///
/// Reuses the same Python-callable bridge as [`run_agent`](crate::agent),
/// detecting async coroutine handlers via `inspect.iscoroutinefunction` and
/// capturing the active asyncio task locals so async tool handlers run on the
/// correct event loop.
fn build_core_tools(
    py: Python<'_>,
    tools: &[PyRef<'_, PyToolDef>],
) -> PyResult<Vec<Arc<dyn Tool>>> {
    let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
    let inspect = py.import("inspect")?;

    tools
        .iter()
        .map(|t| {
            let is_async: bool = inspect
                .call_method1("iscoroutinefunction", (&t.handler,))
                .and_then(|r| r.extract())
                .unwrap_or(false);
            Ok(crate::agent::tool_def_to_arc(
                py,
                t,
                is_async,
                locals.clone(),
            ))
        })
        .collect()
}
