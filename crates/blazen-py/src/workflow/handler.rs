//! Python wrapper for [`WorkflowHandler`](blazen_core::WorkflowHandler).
//!
//! Provides two consumption modes plus several control methods:
//!
//! **Consumption (consumes the handler):**
//! 1. `await handler.result()` -- get the final workflow result.
//! 2. `async for event in handler.stream_events()` -- stream intermediate events.
//!
//! **Control (borrow the handler, can be called multiple times):**
//! 3. `await handler.pause()` -- pause the workflow.
//! 4. `await handler.resume_in_place()` -- resume a paused workflow.
//! 5. `await handler.snapshot()` -- capture the current state as a JSON string.
//! 6. `await handler.respond_to_input(request_id, response)` -- respond to an input request.
//! 7. `await handler.abort()` -- abort the workflow.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use tokio::sync::Mutex;
use tokio_stream::StreamExt;

use blazen_core::session_ref::SessionRefRegistry;

use super::event::{PyEvent, PyInputResponseEvent, any_event_to_py_event, py_event_to_any_event};
use super::session_ref::with_session_registry;
use crate::core_types::PyWorkflowResult;
use crate::error::BlazenPyError;
use crate::types::PyTokenUsage;

/// Handle to a running workflow.
///
/// Use `result()` to await the final result, or `stream_events()` to
/// iterate over intermediate events published by steps.
///
/// Example:
/// ```text
///  >>> handler = await wf.run(prompt="Hello")
///  >>> result = await handler.result()
///  >>> print(result.to_dict())
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "WorkflowHandler")]
pub struct PyWorkflowHandler {
    /// The inner handler is wrapped in `Option` because `result()` consumes it.
    inner: Arc<Mutex<Option<blazen_core::WorkflowHandler>>>,
    /// Pre-subscribed stream created at handler construction time so that
    /// events published before `stream_events()` is called are not lost.
    pre_stream: Arc<Mutex<PinnedEventStream>>,
    /// Live session-ref registry for this run, kept alive independently of
    /// the inner handler so streamed events and the final result can both
    /// resolve `__blazen_session_ref__` markers carried in event payloads.
    session_refs: Arc<SessionRefRegistry>,
}

/// Convert a consumed core [`WorkflowHandler`] into a [`PyWorkflowResult`].
///
/// Shared by `PyWorkflowHandler::result()` and the binding-level
/// `Workflow.run()` shorthand so both produce an identical result object.
/// Awaits the handler to completion, then builds the terminal `PyEvent`
/// inside the run's session-ref scope so `__blazen_session_ref__` markers
/// in the event payload keep resolving after the future resolves.
pub(crate) async fn handler_to_py_result(
    handler: blazen_core::WorkflowHandler,
) -> PyResult<PyWorkflowResult> {
    let wf_result = handler.result().await.map_err(BlazenPyError::from)?;
    let session_refs = wf_result.session_refs;
    let event = wf_result.event;
    let usage_total = wf_result.usage_total;
    let cost_total_usd = wf_result.cost_total_usd;

    let registry_for_event = Arc::clone(&session_refs);
    let py_event =
        with_session_registry(
            registry_for_event,
            async move { any_event_to_py_event(&*event) },
        )
        .await;
    Python::attach(|py| {
        let py_event = Py::new(py, py_event)?;
        Ok(PyWorkflowResult::new_with_usage(
            py_event,
            session_refs,
            usage_total,
            cost_total_usd,
        ))
    })
}

impl PyWorkflowHandler {
    /// Create a new handler wrapping a Rust `WorkflowHandler`.
    ///
    /// Immediately subscribes to the broadcast stream so that events
    /// published by steps are captured from the very start.
    /// Wrap a fresh `blazen_core::WorkflowHandler` for Python.
    ///
    /// # Panics
    ///
    /// Panics if `handler.take_initial_stream()` returns `None`. The core
    /// guarantees the initial stream is `Some` on a handler returned from
    /// `Workflow::run`, so this only fires if the caller already consumed
    /// it — a bug.
    pub fn new(mut handler: blazen_core::WorkflowHandler) -> Self {
        // Consume the pre-subscribed initial stream rather than calling
        // `handler.stream_events()` here. The initial stream was subscribed
        // in `Workflow::run_with_event_and_session_refs` BEFORE the event
        // loop was spawned, so it catches events emitted by the very first
        // step — a fresh `stream_events()` subscription at this point would
        // race against the event loop and miss them.
        let stream = handler
            .take_initial_stream()
            .expect("WorkflowHandler must expose a pre-subscribed initial stream");
        let session_refs = handler.session_refs();
        Self {
            inner: Arc::new(Mutex::new(Some(handler))),
            pre_stream: Arc::new(Mutex::new(Box::pin(stream))),
            session_refs,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyWorkflowHandler {
    /// Await the final workflow result.
    ///
    /// Consumes the handler. Returns a :class:`WorkflowResult` bundling
    /// the terminal event (typically a ``StopEvent``), the session-ref
    /// registry, and aggregated ``usage_total`` / ``cost_total_usd``.
    /// Raises ``RuntimeError`` if the handler was already consumed.
    ///
    /// Returns:
    ///     The :class:`WorkflowResult` produced by the workflow.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, WorkflowResult]", imports = ("typing",)))]
    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let handler = {
                let mut guard = inner.lock().await;
                guard
                    .take()
                    .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?
            };
            handler_to_py_result(handler).await
        })
    }

    /// Create an async iterator over intermediate events.
    ///
    /// Steps publish events to the stream via `ctx.write_event_to_stream()`.
    /// The stream is pre-subscribed at handler construction time so no events
    /// are lost between `wf.run()` and this call.
    ///
    /// The stream terminates when the workflow completes (a `blazen::StreamEnd`
    /// sentinel is sent by the event loop).
    ///
    /// Returns:
    ///     An async iterator of Events.
    ///
    /// Example:
    /// ```text
    ///  >>> async for event in handler.stream_events():
    ///  ...     print(event.event_type, event.to_dict())
    /// ```
    fn stream_events(&self) -> PyEventStream {
        PyEventStream {
            stream: self.pre_stream.clone(),
            session_refs: Arc::clone(&self.session_refs),
        }
    }

    /// Pause the running workflow.
    ///
    /// Sends a pause signal to the workflow event loop. The workflow will
    /// park after the current step completes. Does **not** consume the
    /// handler -- you can later call `resume_in_place()`, `snapshot()`,
    /// or `abort()`.
    ///
    /// Raises `RuntimeError` if the handler was already consumed.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, None]", imports = ("typing",)))]
    fn pause<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            handler.pause().map_err(BlazenPyError::from)?;
            Ok(())
        })
    }

    /// Resume a paused workflow in place.
    ///
    /// Sends a resume signal so the workflow continues from where it was
    /// paused.
    ///
    /// Raises `RuntimeError` if the handler was already consumed.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, None]", imports = ("typing",)))]
    fn resume_in_place<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            handler.resume_in_place().map_err(BlazenPyError::from)?;
            Ok(())
        })
    }

    /// Capture a snapshot of the current workflow state.
    ///
    /// Returns a JSON string that can be passed to `Workflow.resume()` to
    /// continue execution later.
    ///
    /// Raises `RuntimeError` if the handler was already consumed.
    ///
    /// Returns:
    ///     A JSON string representing the workflow snapshot.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, builtins.str]", imports = ("typing", "builtins")))]
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            let snap = handler.snapshot().await.map_err(BlazenPyError::from)?;
            let json = snap.to_json().map_err(BlazenPyError::from)?;
            Ok(json)
        })
    }

    /// Respond to an input request from a workflow step.
    ///
    /// Args:
    ///     request_id: The ID from the `InputRequestEvent`, or an
    ///         `InputResponseEvent` carrying both id and response.
    ///     response: A Python dict/value that will be converted to JSON and
    ///         delivered to the waiting step. Required when `request_id`
    ///         is a string; ignored when an `InputResponseEvent` is passed.
    ///
    /// Raises `RuntimeError` if the handler was already consumed.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, None]", imports = ("typing",)))]
    #[pyo3(signature = (request_id, response=None))]
    fn respond_to_input<'py>(
        &self,
        py: Python<'py>,
        request_id: &Bound<'py, PyAny>,
        response: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let input_response =
            if let Ok(event) = request_id.extract::<PyRef<'_, PyInputResponseEvent>>() {
                event.to_rust()
            } else {
                let id: String = request_id.extract()?;
                let resp_obj = response.ok_or_else(|| {
                    pyo3::exceptions::PyTypeError::new_err(
                        "respond_to_input: 'response' is required when 'request_id' is a string",
                    )
                })?;
                blazen_events::InputResponseEvent {
                    request_id: id,
                    response: crate::convert::py_to_json(py, resp_obj)?,
                }
            };
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            handler
                .respond_to_input(input_response)
                .map_err(BlazenPyError::from)?;
            Ok(())
        })
    }

    /// Inject an external event into the running workflow (Temporal-signal
    /// style).
    ///
    /// The event is routed through the step registry exactly like a step
    /// output. It does **not** unpark a paused loop -- an explicit
    /// :meth:`pause` is respected. Does **not** consume the handler.
    ///
    /// Args:
    ///     event_type: Either an :class:`Event` (or subclass) instance, or a
    ///         string naming the event type. When a string is given, an
    ///         opaque dynamic event is built from `event_type` + `payload`.
    ///     payload: A Python dict/value converted to JSON and used as the
    ///         event data. Only consulted when `event_type` is a string;
    ///         ignored (and may be omitted) when an `Event` instance is
    ///         passed. Defaults to an empty object when omitted.
    ///
    /// Raises `RuntimeError` if the handler was already consumed.
    ///
    /// Example:
    /// ```text
    ///  >>> await handler.emit(MyEvent(foo="bar"))
    ///  >>> await handler.emit("MyEvent", {"foo": "bar"})
    /// ```
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, None]", imports = ("typing",)))]
    #[pyo3(signature = (event_type, payload=None))]
    fn emit<'py>(
        &self,
        py: Python<'py>,
        event_type: &Bound<'py, PyAny>,
        payload: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Overload handling mirrors `respond_to_input`: accept either an
        // `Event`-like object (any `PyEvent` or subclass) or a string
        // event-type + optional JSON payload.
        let boxed: Box<dyn blazen_events::AnyEvent> =
            if let Ok(event) = event_type.extract::<PyRef<'_, PyEvent>>() {
                // Stash the live Python object as a native handle so it
                // survives intact to the receiving step, matching the path
                // a step takes when it returns an event.
                let native: Py<PyAny> = event_type.clone().unbind();
                py_event_to_any_event(&event, Some(native))
            } else {
                let ty: String = event_type.extract()?;
                let data = match payload {
                    Some(obj) => crate::convert::py_to_json(py, obj)?,
                    None => serde_json::Value::Object(serde_json::Map::new()),
                };
                Box::new(blazen_events::DynamicEvent::from_json(ty, data))
            };
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            handler.emit_boxed(boxed).map_err(BlazenPyError::from)?;
            Ok(())
        })
    }

    /// Abort the running workflow.
    ///
    /// Sends an abort signal. The workflow will terminate as soon as
    /// possible. Does **not** consume the handler.
    ///
    /// Raises `RuntimeError` if the handler was already consumed.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, None]", imports = ("typing",)))]
    fn abort<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            handler.abort().map_err(BlazenPyError::from)?;
            Ok(())
        })
    }

    /// Snapshot the running aggregate `TokenUsage` for this workflow run.
    ///
    /// Safe to call at any point during or after the run; the value matches
    /// `WorkflowResult.usage_total` once `result()` has been awaited.
    /// Raises `RuntimeError` if the handler was already consumed.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, TokenUsage]", imports = ("typing",)))]
    fn usage_total<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            let usage = handler.usage_total().await;
            Ok(PyTokenUsage::from(usage))
        })
    }

    /// Snapshot the running aggregate cost in USD for this workflow run.
    ///
    /// Sums `UsageEvent::cost_usd` across every emitted usage event. Events
    /// with `cost_usd == None` contribute zero. Raises `RuntimeError` if the
    /// handler was already consumed.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, builtins.float]", imports = ("typing", "builtins")))]
    fn cost_total_usd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let guard = inner.lock().await;
            let handler = guard
                .as_ref()
                .ok_or_else(|| BlazenPyError::Workflow("Handler already consumed".to_owned()))?;
            Ok(handler.cost_total_usd().await)
        })
    }

    fn __repr__(&self) -> String {
        "WorkflowHandler(...)".to_owned()
    }
}

// ---------------------------------------------------------------------------
// Async iterator for streaming events
// ---------------------------------------------------------------------------

type PinnedEventStream = std::pin::Pin<
    Box<dyn tokio_stream::Stream<Item = Box<dyn blazen_events::AnyEvent>> + Send + Unpin>,
>;

/// Async iterator over streamed workflow events.
///
/// Implements the Python `__aiter__` / `__anext__` protocol so it can be
/// used with `async for`.
///
/// The stream terminates when it receives a `"blazen::StreamEnd"` sentinel
/// event from the event loop, or when the underlying broadcast channel closes.
#[gen_stub_pyclass]
#[pyclass(name = "_EventStream")]
pub struct PyEventStream {
    stream: Arc<Mutex<PinnedEventStream>>,
    /// Session-ref registry kept alive across iterations so each yielded
    /// `PyEvent` can resolve `__blazen_session_ref__` markers carried in
    /// its payload.
    session_refs: Arc<SessionRefRegistry>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyEventStream {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    // NOTE: `__anext__` is intentionally left as a manual
    // `future_into_py` wrapper. PyO3 0.28's async-iterator protocol
    // (`AsyncIterBaseTag`) uses a separate call-convention path for
    // `__anext__` / `__aiter__` and does not yet accept a native
    // `async fn` returning an awaitable. Converting this method fails
    // with `IntoPyCallbackOutput` not implemented for the returned
    // future. Keep the explicit bridge here.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, Event]", imports = ("typing",)))]
    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let stream = self.stream.clone();
        let session_refs = Arc::clone(&self.session_refs);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut guard = stream.lock().await;
            match guard.next().await {
                Some(event) => {
                    // Check for the stream-end sentinel sent by the event loop.
                    if event.event_type_id() == "blazen::StreamEnd" {
                        return Err(pyo3::exceptions::PyStopAsyncIteration::new_err(
                            "stream exhausted",
                        ));
                    }
                    let py_event = with_session_registry(session_refs, async move {
                        any_event_to_py_event(&*event)
                    })
                    .await;
                    Ok(Some(py_event))
                }
                None => {
                    // Broadcast channel closed -- no more events.
                    Err(pyo3::exceptions::PyStopAsyncIteration::new_err(
                        "stream exhausted",
                    ))
                }
            }
        })
    }
}
