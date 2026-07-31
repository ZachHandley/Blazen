//! Always-on, event-driven [`ContinualAgent`] for the Python binding.
//!
//! Wraps upstream [`blazen_core::ContinualAgent`] so Python callers get the same
//! persistent agent the Rust API exposes: configure it declaratively via
//! [`BotConfig`](PyBotConfig) / [`TimeConfig`](PyTimeConfig) /
//! [`TickConfig`](PyTickConfig), then [`create`](PyContinualAgent::create) it
//! into a running [`ContinualAgent`](PyContinualAgent). Drive it with
//! [`send`](PyContinualAgent::send) / [`emit_event`](PyContinualAgent::emit_event),
//! consume replies via [`responses`](PyContinualAgent::responses),
//! [`snapshot`](PyContinualAgent::snapshot) it, and tear it down with
//! [`shutdown`](PyContinualAgent::shutdown).
//!
//! ## Shape
//!
//! The split mirrors core: [`BotConfig`](PyBotConfig) and friends are plain,
//! serializable records (the *declarative* shape of an agent), while the live
//! pieces — model, tools, an optional per-turn context provider, and the
//! per-event-type reaction map — are supplied at
//! [`create`](PyContinualAgent::create) time and assembled into the core
//! [`ContinualAgentParts`](blazen_core::ContinualAgentParts).
//!
//! Construction is async (the core `build` wires a live workflow and starts its
//! loop). Because PyO3's `#[new]` is synchronous, [`create`] captures all config
//! up front (under the GIL, so the Python callables can be bridged into Rust
//! traits) and returns a coroutine that performs the async build.
//!
//! ## Python callbacks
//!
//! `context_provider` is a Python callable ``(event_json: str) -> str`` and each
//! entry of `reactions` is a callable ``(event_json: str) -> None`` for a custom
//! (non-agentic) reaction. Both may be sync or async; async callables are
//! detected via `inspect.iscoroutinefunction` and awaited on the captured
//! asyncio event loop, reusing the exact Python-callable bridge that backs the
//! agent's tool handlers (see [`crate::agent`]).

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use tokio::sync::Mutex;
use tokio_stream::{Stream, StreamExt};

use blazen_core::bot::BotResponse as CoreBotResponse;
use blazen_core::continual_agent::clock_from_time_config;
use blazen_core::{
    BotConfig as CoreBotConfig, ContextProvider, ContinualAgent as CoreContinualAgent,
    ContinualAgentParts, Reaction, TickConfig as CoreTickConfig, TimeConfig as CoreTimeConfig,
};
use blazen_core::{Context, StepOutput};
use blazen_events::{AnyEvent, DynamicEvent};
use blazen_llm::{Clock, Model, Tool};

use crate::agent::PyToolDef;
use crate::core_types::PyWorkflowSnapshot;
use crate::error::BlazenPyError;
use crate::providers::PyModel;
use crate::providers::model::arc_from_bound;

/// Pinned boxed stream over the agent's [`BotResponse`] replies.
type PinnedResponseStream = Pin<Box<dyn Stream<Item = CoreBotResponse> + Send>>;

// ===========================================================================
// TimeConfig
// ===========================================================================

/// Time-injection policy for a [`ContinualAgent`](PyContinualAgent).
///
/// When [`enabled`](Self::enabled), the current time (rendered in
/// [`timezone`](Self::timezone)) is prepended to the system prompt each turn and
/// a current-time tool is registered. Set [`fixed_epoch_ms`](Self::fixed_epoch_ms)
/// to freeze the clock at a fixed instant for deterministic tests.
#[gen_stub_pyclass]
#[pyclass(name = "TimeConfig", from_py_object)]
#[derive(Clone)]
pub struct PyTimeConfig {
    pub(crate) enabled: bool,
    pub(crate) timezone: String,
    pub(crate) fixed_epoch_ms: Option<i64>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTimeConfig {
    /// Construct a TimeConfig.
    ///
    /// Args:
    ///     enabled: Prepend the current-time note and register the time tool
    ///         each turn (default ``True``).
    ///     timezone: IANA timezone the time is rendered in (default ``"UTC"``).
    ///     fixed_epoch_ms: When set, freeze the clock at this epoch-ms (for
    ///         tests); ``None`` uses the live system clock.
    #[new]
    #[pyo3(signature = (*, enabled=true, timezone="UTC".to_owned(), fixed_epoch_ms=None))]
    fn new(enabled: bool, timezone: String, fixed_epoch_ms: Option<i64>) -> Self {
        Self {
            enabled,
            timezone,
            fixed_epoch_ms,
        }
    }

    /// Whether the current-time note + tool are injected each turn.
    #[getter]
    fn enabled(&self) -> bool {
        self.enabled
    }

    /// IANA timezone the injected time is rendered in.
    #[getter]
    fn timezone(&self) -> &str {
        &self.timezone
    }

    /// Frozen clock instant (epoch-ms), if any.
    #[getter]
    fn fixed_epoch_ms(&self) -> Option<i64> {
        self.fixed_epoch_ms
    }

    fn __repr__(&self) -> String {
        format!(
            "TimeConfig(enabled={}, timezone={:?}, fixed_epoch_ms={:?})",
            if self.enabled { "True" } else { "False" },
            self.timezone,
            self.fixed_epoch_ms
        )
    }
}

impl Default for PyTimeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            timezone: "UTC".to_owned(),
            fixed_epoch_ms: None,
        }
    }
}

impl PyTimeConfig {
    /// Convert into the core [`TimeConfig`](CoreTimeConfig) record.
    fn to_core(&self) -> CoreTimeConfig {
        CoreTimeConfig {
            enabled: self.enabled,
            timezone: self.timezone.clone(),
            fixed_epoch_ms: self.fixed_epoch_ms,
        }
    }
}

// ===========================================================================
// TickConfig
// ===========================================================================

/// Self-wake tick policy for a [`ContinualAgent`](PyContinualAgent): drive a
/// periodic tick on a fixed interval and/or a cron schedule.
#[gen_stub_pyclass]
#[pyclass(name = "TickConfig", from_py_object)]
#[derive(Clone, Default)]
pub struct PyTickConfig {
    pub(crate) interval_ms: Option<u64>,
    pub(crate) cron: Option<String>,
    pub(crate) use_time_timezone: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTickConfig {
    /// Construct a TickConfig.
    ///
    /// Args:
    ///     interval_ms: Fixed wall-clock interval (ms) between self-wakes;
    ///         ``None`` disables interval ticking.
    ///     cron: Cron expression evaluated in the tick timezone; ``None``
    ///         disables cron ticking.
    ///     use_time_timezone: Evaluate ``cron`` in the
    ///         [`TimeConfig.timezone`](PyTimeConfig) rather than UTC
    ///         (default ``False``).
    #[new]
    #[pyo3(signature = (*, interval_ms=None, cron=None, use_time_timezone=false))]
    fn new(interval_ms: Option<u64>, cron: Option<String>, use_time_timezone: bool) -> Self {
        Self {
            interval_ms,
            cron,
            use_time_timezone,
        }
    }

    /// Fixed interval (ms) between self-wakes, if any.
    #[getter]
    fn interval_ms(&self) -> Option<u64> {
        self.interval_ms
    }

    /// Cron expression driving self-wakes, if any.
    #[getter]
    fn cron(&self) -> Option<&str> {
        self.cron.as_deref()
    }

    /// Whether the cron schedule is evaluated in the time timezone.
    #[getter]
    fn use_time_timezone(&self) -> bool {
        self.use_time_timezone
    }

    fn __repr__(&self) -> String {
        format!(
            "TickConfig(interval_ms={:?}, cron={:?}, use_time_timezone={})",
            self.interval_ms,
            self.cron,
            if self.use_time_timezone {
                "True"
            } else {
                "False"
            }
        )
    }
}

impl PyTickConfig {
    /// Convert into the core [`TickConfig`](CoreTickConfig) record.
    fn to_core(&self) -> CoreTickConfig {
        CoreTickConfig {
            interval_ms: self.interval_ms,
            cron: self.cron.clone(),
            use_time_timezone: self.use_time_timezone,
        }
    }
}

// ===========================================================================
// BotConfig
// ===========================================================================

/// Declarative configuration for a [`ContinualAgent`](PyContinualAgent).
///
/// Plain, serializable data carrying no live handles (those are supplied to
/// [`ContinualAgent.create`](PyContinualAgent::create)), so it round-trips
/// cleanly through a snapshot.
///
/// Example:
/// ```text
///  >>> config = BotConfig(
///  ...     system_prompt="You are a trading assistant.",
///  ...     subscriptions=["chat::InboundMessage", "market::Tick"],
///  ...     tick=TickConfig(interval_ms=60000),
///  ... )
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "BotConfig", from_py_object)]
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct PyBotConfig {
    pub(crate) system_prompt: Option<String>,
    pub(crate) max_iterations: u32,
    pub(crate) history_tokens: u64,
    pub(crate) idle_timeout_ms: Option<u64>,
    pub(crate) cost_budget_usd: Option<f64>,
    pub(crate) summarize: bool,
    pub(crate) time: PyTimeConfig,
    pub(crate) tick: PyTickConfig,
    pub(crate) subscriptions: Vec<String>,
    pub(crate) stream_agent_events: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyBotConfig {
    /// Construct a BotConfig.
    ///
    /// Args:
    ///     system_prompt: Base system prompt prepended to every agentic turn.
    ///     max_iterations: Cap on agentic tool-call rounds per turn (default 10).
    ///     history_tokens: Conversation-memory token budget (default 8192).
    ///     idle_timeout_ms: Shut down after this many ms idle; ``None`` disables.
    ///     cost_budget_usd: Abort once accumulated LLM cost exceeds this USD
    ///         ceiling; ``None`` disables the budget guard.
    ///     summarize: Compact older history before each turn (default ``False``).
    ///     time: Time-injection policy (default ``TimeConfig()``).
    ///     tick: Self-wake tick policy (default ``TickConfig()``).
    ///     subscriptions: Event-type identifiers the agent subscribes to. Each is
    ///         an agentic turn unless a custom reaction is registered for it.
    ///     stream_agent_events: Surface intermediate agent-step events on the
    ///         response stream during each turn (default ``False``).
    #[new]
    #[pyo3(signature = (
        *,
        system_prompt=None,
        max_iterations=10,
        history_tokens=8192,
        idle_timeout_ms=None,
        cost_budget_usd=None,
        summarize=false,
        time=None,
        tick=None,
        subscriptions=None,
        stream_agent_events=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        system_prompt: Option<String>,
        max_iterations: u32,
        history_tokens: u64,
        idle_timeout_ms: Option<u64>,
        cost_budget_usd: Option<f64>,
        summarize: bool,
        time: Option<PyTimeConfig>,
        tick: Option<PyTickConfig>,
        subscriptions: Option<Vec<String>>,
        stream_agent_events: bool,
    ) -> Self {
        Self {
            system_prompt,
            max_iterations,
            history_tokens,
            idle_timeout_ms,
            cost_budget_usd,
            summarize,
            time: time.unwrap_or_default(),
            tick: tick.unwrap_or_default(),
            subscriptions: subscriptions.unwrap_or_default(),
            stream_agent_events,
        }
    }

    /// Base system prompt prepended to every agentic turn.
    #[getter]
    fn system_prompt(&self) -> Option<&str> {
        self.system_prompt.as_deref()
    }

    /// Cap on agentic tool-call rounds per turn.
    #[getter]
    fn max_iterations(&self) -> u32 {
        self.max_iterations
    }

    /// Conversation-memory token budget.
    #[getter]
    fn history_tokens(&self) -> u64 {
        self.history_tokens
    }

    /// Idle-timeout (ms) before the loop shuts down, if any.
    #[getter]
    fn idle_timeout_ms(&self) -> Option<u64> {
        self.idle_timeout_ms
    }

    /// Accumulated-cost USD ceiling, if any.
    #[getter]
    fn cost_budget_usd(&self) -> Option<f64> {
        self.cost_budget_usd
    }

    /// Whether older history is compacted before each turn.
    #[getter]
    fn summarize(&self) -> bool {
        self.summarize
    }

    /// Time-injection policy.
    #[getter]
    fn time(&self) -> PyTimeConfig {
        self.time.clone()
    }

    /// Self-wake tick policy.
    #[getter]
    fn tick(&self) -> PyTickConfig {
        self.tick.clone()
    }

    /// Event-type identifiers the agent subscribes to.
    #[getter]
    fn subscriptions(&self) -> Vec<String> {
        self.subscriptions.clone()
    }

    /// Whether intermediate agent-step events are surfaced on the stream.
    #[getter]
    fn stream_agent_events(&self) -> bool {
        self.stream_agent_events
    }

    fn __repr__(&self) -> String {
        format!(
            "BotConfig(subscriptions={:?}, max_iterations={}, history_tokens={})",
            self.subscriptions, self.max_iterations, self.history_tokens
        )
    }
}

impl PyBotConfig {
    /// Convert into the core [`BotConfig`](CoreBotConfig) record.
    fn to_core(&self) -> CoreBotConfig {
        CoreBotConfig {
            system_prompt: self.system_prompt.clone(),
            max_iterations: self.max_iterations,
            history_tokens: self.history_tokens,
            idle_timeout_ms: self.idle_timeout_ms,
            cost_budget_usd: self.cost_budget_usd,
            summarize: self.summarize,
            time: self.time.to_core(),
            tick: self.tick.to_core(),
            subscriptions: self.subscriptions.clone(),
            stream_agent_events: self.stream_agent_events,
        }
    }
}

// ===========================================================================
// Python-callable bridges (context provider + custom reactions)
// ===========================================================================

/// Invoke a Python callable with a single string argument, awaiting it if it is
/// an async coroutine, and return its result as a Rust string.
///
/// Shares the exact GIL-detach / `into_future_with_locals` / `tokio::scope`
/// bridge that [`crate::agent::PyToolWrapper`] uses for async tool handlers, so
/// the callable runs on the captured asyncio event loop. A `None` / non-string
/// return (or any raised exception) degrades to an empty string rather than
/// aborting the turn — the context string is advisory, not load-bearing.
async fn call_py_with_json(
    callable: &Py<PyAny>,
    is_async: bool,
    locals: &pyo3_async_runtimes::TaskLocals,
    event_json: String,
) -> String {
    if is_async {
        // Call to obtain the coroutine, convert to a Rust future, await it.
        let coroutine: Option<Py<PyAny>> = tokio::task::block_in_place(|| {
            Python::attach(|py| callable.call1(py, (event_json,)).ok())
        });
        let Some(coroutine) = coroutine else {
            return String::new();
        };

        let future = Python::attach(|py| {
            pyo3_async_runtimes::into_future_with_locals(locals, coroutine.into_bound(py)).ok()
        });
        let Some(future) = future else {
            return String::new();
        };

        match pyo3_async_runtimes::tokio::scope(locals.clone(), future).await {
            Ok(result) => {
                Python::attach(|py| result.bind(py).extract::<String>().unwrap_or_default())
            }
            Err(_) => String::new(),
        }
    } else {
        tokio::task::block_in_place(|| {
            Python::attach(|py| {
                callable
                    .call1(py, (event_json,))
                    .and_then(|r| r.extract::<String>(py))
                    .unwrap_or_default()
            })
        })
    }
}

/// A [`ContextProvider`] backed by a Python callable ``(event_json: str) -> str``.
///
/// Each turn, the driving event is serialized to a JSON string via
/// [`AnyEvent::to_json`] and passed to the callable; its returned string is
/// injected into the system prompt for that turn.
struct PyContextProvider {
    callable: Py<PyAny>,
    is_async: bool,
    locals: pyo3_async_runtimes::TaskLocals,
}

impl ContextProvider for PyContextProvider {
    fn provide<'a>(
        &'a self,
        _ctx: &'a Context,
        event: &'a dyn AnyEvent,
    ) -> Pin<Box<dyn std::future::Future<Output = String> + Send + 'a>> {
        let event_json = serde_json::to_string(&event.to_json()).unwrap_or_default();
        Box::pin(async move {
            call_py_with_json(&self.callable, self.is_async, &self.locals, event_json).await
        })
    }
}

/// Build a [`Reaction::Custom`] [`StepFn`](blazen_core::StepFn) that invokes a
/// Python callable ``(event_json: str) -> None`` for each accepted event.
///
/// The event is serialized to a JSON string and passed to the callable; any
/// returned value is ignored (custom reactions are side-effecting). The step
/// re-arms by returning [`StepOutput::None`].
fn custom_reaction_step(
    callable: Py<PyAny>,
    is_async: bool,
    locals: pyo3_async_runtimes::TaskLocals,
) -> blazen_core::StepFn {
    Arc::new(move |event, _ctx| {
        // Clone per-invocation so the returned future is `'static` and the
        // closure stays reusable across concurrent calls.
        let callable = Python::attach(|py| callable.clone_ref(py));
        let locals = locals.clone();
        let event_json = serde_json::to_string(&event.to_json()).unwrap_or_default();
        Box::pin(async move {
            let _ = call_py_with_json(&callable, is_async, &locals, event_json).await;
            Ok(StepOutput::None)
        })
    })
}

/// Detect whether a Python callable is an async coroutine function.
fn is_coroutine_function(py: Python<'_>, callable: &Py<PyAny>) -> bool {
    py.import("inspect")
        .and_then(|inspect| inspect.call_method1("iscoroutinefunction", (callable,)))
        .and_then(|r| r.extract())
        .unwrap_or(false)
}

/// Bridge the optional `context_provider` Python callable into a
/// [`SharedContextProvider`](blazen_core::SharedContextProvider).
fn build_context_provider(
    py: Python<'_>,
    context_provider: Option<Py<PyAny>>,
    locals: &pyo3_async_runtimes::TaskLocals,
) -> Option<blazen_core::SharedContextProvider> {
    context_provider.map(|callable| {
        let is_async = is_coroutine_function(py, &callable);
        Arc::new(PyContextProvider {
            callable,
            is_async,
            locals: locals.clone(),
        }) as blazen_core::SharedContextProvider
    })
}

/// Bridge the optional `reactions` dict ``{event_type: callable}`` into the core
/// per-event-type [`Reaction`] map (each entry a [`Reaction::Custom`]).
fn build_reactions(
    py: Python<'_>,
    reactions: Option<&Bound<'_, PyDict>>,
    locals: &pyo3_async_runtimes::TaskLocals,
) -> PyResult<HashMap<String, Reaction>> {
    let mut map = HashMap::new();
    if let Some(dict) = reactions {
        for (key, value) in dict.iter() {
            let event_type: String = key.extract()?;
            let callable: Py<PyAny> = value.unbind();
            let is_async = is_coroutine_function(py, &callable);
            map.insert(
                event_type,
                Reaction::Custom(custom_reaction_step(callable, is_async, locals.clone())),
            );
        }
    }
    Ok(map)
}

/// Assemble the core [`ContinualAgentParts`] from the resolved model and the
/// bridged tools / context provider / reactions.
fn build_parts(
    model: Arc<dyn Model>,
    clock: Arc<dyn Clock>,
    tools: Vec<Arc<dyn Tool>>,
    context_provider: Option<blazen_core::SharedContextProvider>,
    reactions: HashMap<String, Reaction>,
) -> ContinualAgentParts {
    ContinualAgentParts {
        model,
        clock,
        tools,
        context_provider,
        reactions,
    }
}

// ===========================================================================
// ContinualAgent
// ===========================================================================

/// A running, always-on, event-driven agent.
///
/// Created via ``await ContinualAgent.create(model, config, ...)`` or resumed
/// via ``await ContinualAgent.resume(model, config, snapshot, ...)``. Drive it
/// with [`send`](Self::send) / [`emit_event`](Self::emit_event), consume replies
/// via [`responses`](Self::responses), [`snapshot`](Self::snapshot) it, and tear
/// it down with [`shutdown`](Self::shutdown).
#[gen_stub_pyclass]
#[pyclass(name = "ContinualAgent", subclass)]
pub struct PyContinualAgent {
    inner: Arc<CoreContinualAgent>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyContinualAgent {
    /// Build and start an always-on agent for the given completion model.
    ///
    /// All live pieces are supplied here; ``await`` the returned coroutine to
    /// obtain a running [`ContinualAgent`](PyContinualAgent).
    ///
    /// Args:
    ///     model: The completion model driving each agentic turn.
    ///     config: The declarative [`BotConfig`](PyBotConfig).
    ///     tools: ``ToolDef`` objects available to every agentic turn.
    ///     context_provider: Optional callable ``(event_json: str) -> str``
    ///         (sync or async) whose return is injected into the system prompt
    ///         each turn.
    ///     reactions: Optional dict ``{event_type: callable}`` registering a
    ///         custom (non-agentic) reaction per event type. Each callable takes
    ///         the event JSON string. Any subscription absent here is agentic.
    ///
    /// Example:
    /// ```text
    ///  >>> config = BotConfig(subscriptions=["chat::InboundMessage"])
    ///  >>> agent = await ContinualAgent.create(Model.openai(), config)
    ///  >>> stream = agent.responses()
    ///  >>> agent.send("hello")
    ///  >>> async for reply in stream:
    ///  ...     print(reply)
    ///  >>> agent.shutdown()
    /// ```
    #[staticmethod]
    #[pyo3(signature = (model, config, *, tools=None, context_provider=None, reactions=None))]
    fn create<'py>(
        py: Python<'py>,
        model: Bound<'py, PyModel>,
        config: PyRef<'py, PyBotConfig>,
        tools: Option<Vec<PyRef<'py, PyToolDef>>>,
        context_provider: Option<Py<PyAny>>,
        reactions: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let core_model = arc_from_bound(&model);
        let core_config = config.to_core();
        let clock = clock_from_time_config(&core_config.time);

        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let core_tools = resolve_tools(py, tools.as_deref(), &locals)?;
        let core_context = build_context_provider(py, context_provider, &locals);
        let core_reactions = build_reactions(py, reactions.as_ref(), &locals)?;

        let parts = build_parts(core_model, clock, core_tools, core_context, core_reactions);

        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals.clone(), async move {
            let agent = CoreContinualAgent::build(core_config, parts)
                .await
                .map_err(BlazenPyError::from)?;
            Ok(PyContinualAgent {
                inner: Arc::new(agent),
            })
        })
    }

    /// Build an always-on agent in *stepped* mode (no internal event loop).
    ///
    /// Identical to [`create`](Self::create) except the agent runs no background
    /// event loop: instead of [`send`](Self::send) / [`emit_event`](Self::emit_event)
    /// (which enqueue onto the loop), drive turns explicitly via
    /// [`handle_event`](Self::handle_event), which runs one turn to completion and
    /// returns its replies. The core builds an [`AdvancingClock`] internally from
    /// ``config.time`` (overwriting the clock supplied in parts).
    ///
    /// Args:
    ///     model: The completion model driving each agentic turn.
    ///     config: The declarative [`BotConfig`](PyBotConfig).
    ///     tools: ``ToolDef`` objects available to every agentic turn.
    ///     context_provider: Optional callable ``(event_json: str) -> str``
    ///         (sync or async) whose return is injected into the system prompt
    ///         each turn.
    ///     reactions: Optional dict ``{event_type: callable}`` registering a
    ///         custom (non-agentic) reaction per event type. Each callable takes
    ///         the event JSON string. Any subscription absent here is agentic.
    #[staticmethod]
    #[pyo3(signature = (model, config, *, tools=None, context_provider=None, reactions=None))]
    fn create_stepped<'py>(
        py: Python<'py>,
        model: Bound<'py, PyModel>,
        config: PyRef<'py, PyBotConfig>,
        tools: Option<Vec<PyRef<'py, PyToolDef>>>,
        context_provider: Option<Py<PyAny>>,
        reactions: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let core_model = arc_from_bound(&model);
        let core_config = config.to_core();
        let clock = clock_from_time_config(&core_config.time);

        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let core_tools = resolve_tools(py, tools.as_deref(), &locals)?;
        let core_context = build_context_provider(py, context_provider, &locals);
        let core_reactions = build_reactions(py, reactions.as_ref(), &locals)?;

        let parts = build_parts(core_model, clock, core_tools, core_context, core_reactions);

        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals.clone(), async move {
            let agent = CoreContinualAgent::build_stepped(core_config, parts)
                .await
                .map_err(BlazenPyError::from)?;
            Ok(PyContinualAgent {
                inner: Arc::new(agent),
            })
        })
    }

    /// Resume a previously-snapshotted agent, rebuilding the same live pieces.
    ///
    /// Args:
    ///     model: The completion model driving each agentic turn.
    ///     config: The declarative [`BotConfig`](PyBotConfig) (must match the
    ///         snapshotted agent's shape).
    ///     snapshot: A [`WorkflowSnapshot`](crate::core_types::PyWorkflowSnapshot)
    ///         captured via [`snapshot`](Self::snapshot).
    ///     tools: ``ToolDef`` objects available to every agentic turn.
    ///     context_provider: Optional callable ``(event_json: str) -> str``.
    ///     reactions: Optional dict ``{event_type: callable}`` of custom
    ///         reactions.
    #[staticmethod]
    #[pyo3(signature = (model, config, snapshot, *, tools=None, context_provider=None, reactions=None))]
    fn resume<'py>(
        py: Python<'py>,
        model: Bound<'py, PyModel>,
        config: PyRef<'py, PyBotConfig>,
        snapshot: PyWorkflowSnapshot,
        tools: Option<Vec<PyRef<'py, PyToolDef>>>,
        context_provider: Option<Py<PyAny>>,
        reactions: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let core_model = arc_from_bound(&model);
        let core_config = config.to_core();
        let clock = clock_from_time_config(&core_config.time);
        let core_snapshot = snapshot.inner;

        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let core_tools = resolve_tools(py, tools.as_deref(), &locals)?;
        let core_context = build_context_provider(py, context_provider, &locals);
        let core_reactions = build_reactions(py, reactions.as_ref(), &locals)?;

        let parts = build_parts(core_model, clock, core_tools, core_context, core_reactions);

        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals.clone(), async move {
            let agent = CoreContinualAgent::resume(core_config, parts, core_snapshot)
                .await
                .map_err(BlazenPyError::from)?;
            Ok(PyContinualAgent {
                inner: Arc::new(agent),
            })
        })
    }

    /// Resume a previously-snapshotted agent in *stepped* mode (no event loop).
    ///
    /// Identical to [`resume`](Self::resume) except the resumed agent runs no
    /// background event loop; drive turns explicitly via
    /// [`handle_event`](Self::handle_event). The core builds an [`AdvancingClock`]
    /// internally from ``config.time`` (overwriting the clock supplied in parts).
    ///
    /// Args:
    ///     model: The completion model driving each agentic turn.
    ///     config: The declarative [`BotConfig`](PyBotConfig) (must match the
    ///         snapshotted agent's shape).
    ///     snapshot: A [`WorkflowSnapshot`](crate::core_types::PyWorkflowSnapshot)
    ///         captured via [`snapshot`](Self::snapshot).
    ///     tools: ``ToolDef`` objects available to every agentic turn.
    ///     context_provider: Optional callable ``(event_json: str) -> str``.
    ///     reactions: Optional dict ``{event_type: callable}`` of custom
    ///         reactions.
    #[staticmethod]
    #[pyo3(signature = (model, config, snapshot, *, tools=None, context_provider=None, reactions=None))]
    fn resume_stepped<'py>(
        py: Python<'py>,
        model: Bound<'py, PyModel>,
        config: PyRef<'py, PyBotConfig>,
        snapshot: PyWorkflowSnapshot,
        tools: Option<Vec<PyRef<'py, PyToolDef>>>,
        context_provider: Option<Py<PyAny>>,
        reactions: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let core_model = arc_from_bound(&model);
        let core_config = config.to_core();
        let clock = clock_from_time_config(&core_config.time);
        let core_snapshot = snapshot.inner;

        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let core_tools = resolve_tools(py, tools.as_deref(), &locals)?;
        let core_context = build_context_provider(py, context_provider, &locals);
        let core_reactions = build_reactions(py, reactions.as_ref(), &locals)?;

        let parts = build_parts(core_model, clock, core_tools, core_context, core_reactions);

        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals.clone(), async move {
            let agent = CoreContinualAgent::resume_stepped(core_config, parts, core_snapshot)
                .await
                .map_err(BlazenPyError::from)?;
            Ok(PyContinualAgent {
                inner: Arc::new(agent),
            })
        })
    }

    /// Send a plain text message into the agent (emits an inbound message),
    /// driving one agentic turn.
    ///
    /// Non-blocking: the turn runs on the agent's event loop; its reply arrives
    /// on the [`responses`](Self::responses) stream.
    ///
    /// Raises ``RuntimeError`` if the agent's event loop has already exited.
    fn send(&self, text: String) -> PyResult<()> {
        self.inner.send(text).map_err(BlazenPyError::from)?;
        Ok(())
    }

    /// Emit an arbitrary subscribed event into the agent's loop.
    ///
    /// Builds a dynamic event from ``event_type`` and the JSON-decoded
    /// ``payload_json`` and injects it. This is how Python injects market, news,
    /// wakeup, or any other custom event the agent subscribes to.
    ///
    /// Args:
    ///     event_type: The event-type identifier (must match a subscription).
    ///     payload_json: A JSON string holding the event payload.
    ///
    /// Raises ``ValueError`` if ``payload_json`` is not valid JSON, or
    /// ``RuntimeError`` if the agent's event loop has already exited.
    fn emit_event(&self, event_type: String, payload_json: String) -> PyResult<()> {
        let data: serde_json::Value = serde_json::from_str(&payload_json).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid payload_json: {e}"))
        })?;
        let event = DynamicEvent::from_json(event_type, data);
        self.inner.emit(event).map_err(BlazenPyError::from)?;
        Ok(())
    }

    /// Drive one turn to completion for a stepped agent and return its replies.
    ///
    /// Builds a dynamic event from ``event_type`` and the JSON-decoded
    /// ``payload_json``, runs the resulting turn synchronously on the agent (no
    /// event loop), and resolves to the list of reply texts produced by that turn.
    /// Only meaningful for agents created via
    /// [`create_stepped`](Self::create_stepped) /
    /// [`resume_stepped`](Self::resume_stepped).
    ///
    /// Args:
    ///     event_type: The event-type identifier (must match a subscription).
    ///     payload_json: A JSON string holding the event payload.
    ///     at_epoch_ms: When set, advance the agent's clock to this epoch-ms
    ///         before running the turn; ``None`` leaves the clock unchanged.
    ///
    /// Raises ``ValueError`` if ``payload_json`` is not valid JSON.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, list[builtins.str]]", imports = ("typing", "builtins")))]
    #[pyo3(signature = (event_type, payload_json, *, at_epoch_ms=None))]
    fn handle_event<'py>(
        &self,
        py: Python<'py>,
        event_type: String,
        payload_json: String,
        at_epoch_ms: Option<i64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let data: serde_json::Value = serde_json::from_str(&payload_json).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid payload_json: {e}"))
        })?;
        let event = DynamicEvent::from_json(event_type, data);
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let responses = inner
                .handle_event(Box::new(event), at_epoch_ms)
                .await
                .map_err(BlazenPyError::from)?;
            Ok(responses
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<String>>())
        })
    }

    /// Subscribe to the agent's replies.
    ///
    /// Returns a ``_BotResponseStream`` async iterator yielding each reply's
    /// text. Each call returns a fresh stream starting from the current point in
    /// time (replies emitted before the call are not replayed), so subscribe
    /// before sending the first message to avoid missing its reply.
    fn responses(&self) -> PyContinualAgentResponseStream {
        let stream: PinnedResponseStream = Box::pin(self.inner.responses());
        PyContinualAgentResponseStream {
            stream: Arc::new(Mutex::new(stream)),
        }
    }

    /// Capture a [`WorkflowSnapshot`](crate::core_types::PyWorkflowSnapshot) of
    /// the agent's current state (including its persisted conversation memory)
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

    /// Shut the agent down: terminate the live event loop.
    ///
    /// After this, [`send`](Self::send) / [`emit_event`](Self::emit_event) will
    /// fail. Synchronous, matching the core ``shutdown``.
    ///
    /// Raises ``RuntimeError`` if the event loop has already exited.
    fn shutdown(&self) -> PyResult<()> {
        self.inner.shutdown().map_err(BlazenPyError::from)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        "ContinualAgent(...)".to_owned()
    }
}

// ===========================================================================
// Response stream
// ===========================================================================

/// Async iterator over a [`ContinualAgent`](PyContinualAgent)'s reply texts.
///
/// Implements the Python `__aiter__` / `__anext__` protocol so it can be used
/// with `async for`. Each `__anext__` yields the next reply's text; when the
/// agent shuts down (its event loop terminates) the underlying stream closes and
/// `StopAsyncIteration` is raised.
#[gen_stub_pyclass]
#[pyclass(name = "_ContinualAgentResponseStream")]
pub struct PyContinualAgentResponseStream {
    stream: Arc<Mutex<PinnedResponseStream>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyContinualAgentResponseStream {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    // Manual `future_into_py` wrapper: PyO3 0.28's async-iterator protocol uses
    // a separate call-convention path for `__anext__` / `__aiter__` and does not
    // accept a native `async fn` (matches `PyBotResponseStream`).
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, builtins.str]", imports = ("typing", "builtins")))]
    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let stream = self.stream.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut guard = stream.lock().await;
            match guard.next().await {
                Some(response) => Ok(response.text),
                None => Err(pyo3::exceptions::PyStopAsyncIteration::new_err(
                    "agent has shut down",
                )),
            }
        })
    }

    fn __repr__(&self) -> String {
        "_ContinualAgentResponseStream(...)".to_owned()
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

/// Resolve an optional list of [`ToolDef`](PyToolDef) into `Arc<dyn Tool>`
/// objects, reusing the same Python-callable bridge as the agent / bot.
fn resolve_tools(
    py: Python<'_>,
    tools: Option<&[PyRef<'_, PyToolDef>]>,
    locals: &pyo3_async_runtimes::TaskLocals,
) -> PyResult<Vec<Arc<dyn Tool>>> {
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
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
