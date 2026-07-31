//! Python wrapper for [`blazen_core::WorkflowBuilder`].
//!
//! Mirrors the Node.js / wasm-sdk surface: a fluent builder that registers
//! steps, configures timeouts and policies, and produces a [`Workflow`].
//! Python users can already build a `Workflow` directly via
//! `Workflow(name, steps, timeout=..., session_pause_policy=...)`; the
//! builder is the typed alternative that exposes every knob (auto-publish,
//! history collection, checkpointing).

use std::sync::Arc;
use std::time::Duration;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use blazen_llm::retry::RetryConfig;

use super::subworkflow::{PyParallelSubWorkflowsStep, PySubWorkflowStep};
use super::workflow::{PySessionPausePolicy, PyWorkflow};
use crate::pipeline::subpipeline::PySubPipelineStep;
use crate::providers::config::PyRetryConfig;

/// Fluent builder for a [`Workflow`].
///
/// Each configuration method returns ``self`` so calls can be chained.
/// Call ``build()`` to produce a ready-to-run [`Workflow`].
///
/// Example:
/// ```text
///  >>> wf = (Workflow.builder("my-wf")
///  ...      .step(my_step)
///  ...      .timeout(60.0)
///  ...      .auto_publish_events(True)
///  ...      .build())
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "WorkflowBuilder")]
#[allow(dead_code)]
#[allow(clippy::struct_excessive_bools)]
pub struct PyWorkflowBuilder {
    pub(crate) name: String,
    pub(crate) steps: Vec<Py<super::step::PyStepWrapper>>,
    pub(crate) subworkflow_steps: Vec<Py<PySubWorkflowStep>>,
    pub(crate) parallel_subworkflow_steps: Vec<Py<PyParallelSubWorkflowsStep>>,
    pub(crate) subpipeline_steps: Vec<Py<PySubPipelineStep>>,
    pub(crate) timeout: Option<f64>,
    pub(crate) timeout_set: bool,
    pub(crate) session_pause_policy: PySessionPausePolicy,
    pub(crate) auto_publish_events: bool,
    pub(crate) checkpoint_after_step: bool,
    pub(crate) collect_history: bool,
    pub(crate) checkpoint_store: Option<Py<PyAny>>,
    /// Workflow-level retry-config default. `None` after `clear_retry_config`.
    pub(crate) retry_config: Option<Arc<RetryConfig>>,
    /// Whether `retry_config` was explicitly set (so `None` means "clear",
    /// not "inherit").
    pub(crate) retry_config_set: bool,
    /// Per-step default timeout (applies only to subsequent `.step(...)`s
    /// that don't override their own timeout).
    pub(crate) step_timeout_default: Option<Duration>,
    pub(crate) step_timeout_default_set: bool,
    /// Whether `.live()` was called — configures a persistent, always-on
    /// run (no timeout, lenient routing, bounded history).
    pub(crate) live: bool,
    /// Explicit lenient-routing override. `None` means "inherit" (off
    /// unless `live` turned it on).
    pub(crate) lenient_routing: Option<bool>,
    /// Idle-timeout: shut down after this much wall-time with no event.
    pub(crate) idle_timeout: Option<Duration>,
    /// Soft LLM-cost ceiling in USD for a live run.
    pub(crate) cost_budget_usd: Option<f64>,
    /// Cap on the retained in-memory history buffer.
    pub(crate) max_history: Option<usize>,
}

impl PyWorkflowBuilder {
    /// Construct a fresh builder for the given workflow name. Used by
    /// the Rust-side `Workflow.builder(name)` static method, which
    /// cannot call the `#[new]` PyO3 constructor as a regular Rust fn.
    pub(crate) fn with_name(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            steps: Vec::new(),
            subworkflow_steps: Vec::new(),
            parallel_subworkflow_steps: Vec::new(),
            subpipeline_steps: Vec::new(),
            timeout: Some(300.0),
            timeout_set: false,
            session_pause_policy: PySessionPausePolicy::PickleOrError,
            auto_publish_events: true,
            checkpoint_after_step: false,
            collect_history: false,
            checkpoint_store: None,
            retry_config: None,
            retry_config_set: false,
            step_timeout_default: None,
            step_timeout_default_set: false,
            live: false,
            lenient_routing: None,
            idle_timeout: None,
            cost_budget_usd: None,
            max_history: None,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyWorkflowBuilder {
    /// Create a new builder with the given workflow name.
    #[new]
    fn new(name: &str) -> Self {
        Self::with_name(name)
    }

    /// Register a step (an `@step`-decorated function).
    fn step(mut slf: PyRefMut<'_, Self>, registration: Py<super::step::PyStepWrapper>) -> Py<Self> {
        slf.steps.push(registration);
        slf.into()
    }

    /// Register a `SubWorkflowStep` that delegates to a child workflow.
    ///
    /// Mirrors `blazen_core::WorkflowBuilder::add_subworkflow_step`.
    fn add_subworkflow_step(mut slf: PyRefMut<'_, Self>, step: Py<PySubWorkflowStep>) -> Py<Self> {
        slf.subworkflow_steps.push(step);
        slf.into()
    }

    /// Register a `ParallelSubWorkflowsStep` that fans out into
    /// multiple concurrent child workflows.
    ///
    /// Mirrors `blazen_core::WorkflowBuilder::add_parallel_subworkflows`.
    fn add_parallel_subworkflows(
        mut slf: PyRefMut<'_, Self>,
        step: Py<PyParallelSubWorkflowsStep>,
    ) -> Py<Self> {
        slf.parallel_subworkflow_steps.push(step);
        slf.into()
    }

    /// Register a `SubPipelineStep` that delegates to a child pipeline.
    ///
    /// Mirrors `blazen_core::WorkflowBuilder::add_subpipeline_step`. The
    /// embedded pipeline runs to completion as a single step and its
    /// `final_output` is surfaced to the parent workflow.
    fn add_subpipeline_step(mut slf: PyRefMut<'_, Self>, step: Py<PySubPipelineStep>) -> Py<Self> {
        slf.subpipeline_steps.push(step);
        slf.into()
    }

    /// Set the maximum execution time for the workflow in seconds.
    fn timeout(mut slf: PyRefMut<'_, Self>, seconds: f64) -> Py<Self> {
        slf.timeout = Some(seconds);
        slf.timeout_set = true;
        slf.into()
    }

    /// Disable the execution timeout (workflow runs until `StopEvent`).
    fn no_timeout(mut slf: PyRefMut<'_, Self>) -> Py<Self> {
        slf.timeout = None;
        slf.timeout_set = true;
        slf.into()
    }

    /// Enable automatic publishing of lifecycle events to the broadcast
    /// stream. Defaults to ``False``.
    fn auto_publish_events(mut slf: PyRefMut<'_, Self>, enabled: bool) -> Py<Self> {
        slf.auto_publish_events = enabled;
        slf.into()
    }

    /// Set the session-pause policy for live session references.
    fn session_pause_policy(mut slf: PyRefMut<'_, Self>, policy: PySessionPausePolicy) -> Py<Self> {
        slf.session_pause_policy = policy;
        slf.into()
    }

    /// Enable collection of an append-only history of workflow events.
    fn with_history(mut slf: PyRefMut<'_, Self>) -> Py<Self> {
        slf.collect_history = true;
        slf.into()
    }

    /// Configure the checkpoint store backing durable persistence.
    fn checkpoint_store(mut slf: PyRefMut<'_, Self>, store: Py<PyAny>) -> Py<Self> {
        slf.checkpoint_store = Some(store);
        slf.into()
    }

    /// Enable or disable automatic checkpointing after each step.
    fn checkpoint_after_step(mut slf: PyRefMut<'_, Self>, enabled: bool) -> Py<Self> {
        slf.checkpoint_after_step = enabled;
        slf.into()
    }

    /// Set the workflow-level default `RetryConfig`. Pipeline / step / per-call
    /// overrides take precedence at the LLM call site.
    fn retry_config(mut slf: PyRefMut<'_, Self>, config: PyRef<'_, PyRetryConfig>) -> Py<Self> {
        slf.retry_config = Some(Arc::new(config.inner.clone()));
        slf.retry_config_set = true;
        slf.into()
    }

    /// Disable retries at the workflow level (`max_retries = 0`).
    fn no_retry(mut slf: PyRefMut<'_, Self>) -> Py<Self> {
        slf.retry_config = Some(Arc::new(RetryConfig {
            max_retries: 0,
            ..RetryConfig::default()
        }));
        slf.retry_config_set = true;
        slf.into()
    }

    /// Clear any workflow-level retry config (defer to next-outer scope).
    fn clear_retry_config(mut slf: PyRefMut<'_, Self>) -> Py<Self> {
        slf.retry_config = None;
        slf.retry_config_set = true;
        slf.into()
    }

    /// Apply a default per-step wall-clock timeout (in seconds) to every
    /// step appended after this call.
    fn step_timeout(mut slf: PyRefMut<'_, Self>, seconds: f64) -> Py<Self> {
        slf.step_timeout_default = Some(Duration::from_secs_f64(seconds));
        slf.step_timeout_default_set = true;
        slf.into()
    }

    /// Clear any default per-step timeout (subsequent steps run without one).
    fn no_step_timeout(mut slf: PyRefMut<'_, Self>) -> Py<Self> {
        slf.step_timeout_default = None;
        slf.step_timeout_default_set = true;
        slf.into()
    }

    /// Configure this workflow as a persistent, always-on ("live") run:
    /// disables the execution timeout, enables lenient routing, and bounds
    /// the in-memory history buffer unless an explicit ``max_history`` was
    /// already set.
    fn live(mut slf: PyRefMut<'_, Self>) -> Py<Self> {
        slf.live = true;
        slf.into()
    }

    /// Enable or disable lenient routing: when enabled, events with no
    /// registered handler are dropped with a warning instead of
    /// terminating the workflow.
    fn lenient_routing(mut slf: PyRefMut<'_, Self>, enabled: bool) -> Py<Self> {
        slf.lenient_routing = Some(enabled);
        slf.into()
    }

    /// Shut the workflow down after ``seconds`` of wall-time elapses with no
    /// event processed.
    fn idle_timeout(mut slf: PyRefMut<'_, Self>, seconds: f64) -> Py<Self> {
        slf.idle_timeout = Some(Duration::from_secs_f64(seconds));
        slf.into()
    }

    /// Abort a (live) workflow once accumulated LLM cost exceeds this USD
    /// ceiling (soft cap checked between processed events).
    fn cost_budget_usd(mut slf: PyRefMut<'_, Self>, usd: f64) -> Py<Self> {
        slf.cost_budget_usd = Some(usd);
        slf.into()
    }

    /// Cap the retained in-memory history buffer at ``n`` events (ring-trim
    /// of the oldest entries on overflow).
    fn max_history(mut slf: PyRefMut<'_, Self>, n: usize) -> Py<Self> {
        slf.max_history = Some(n);
        slf.into()
    }

    /// Build the [`Workflow`].
    ///
    /// Validation: the workflow must have at least one registered step
    /// (regular, sub-workflow, or parallel-sub-workflow).
    fn build(&self, py: Python<'_>) -> PyResult<PyWorkflow> {
        if self.steps.is_empty()
            && self.subworkflow_steps.is_empty()
            && self.parallel_subworkflow_steps.is_empty()
            && self.subpipeline_steps.is_empty()
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "workflow must have at least one step",
            ));
        }

        // Clone the per-step `Py` handles so the builder can be reused
        // and the resulting workflow owns its own references.
        let steps: Vec<Py<super::step::PyStepWrapper>> =
            self.steps.iter().map(|s| s.clone_ref(py)).collect();
        let subworkflow_steps: Vec<Py<PySubWorkflowStep>> = self
            .subworkflow_steps
            .iter()
            .map(|s| s.clone_ref(py))
            .collect();
        let parallel_subworkflow_steps: Vec<Py<PyParallelSubWorkflowsStep>> = self
            .parallel_subworkflow_steps
            .iter()
            .map(|s| s.clone_ref(py))
            .collect();
        let subpipeline_steps: Vec<Py<PySubPipelineStep>> = self
            .subpipeline_steps
            .iter()
            .map(|s| s.clone_ref(py))
            .collect();

        let mut wf = PyWorkflow::from_parts(
            self.name.clone(),
            steps,
            self.timeout,
            self.timeout_set,
            self.session_pause_policy,
        );
        wf.set_subworkflow_steps(subworkflow_steps);
        wf.set_parallel_subworkflow_steps(parallel_subworkflow_steps);
        wf.set_subpipeline_steps(subpipeline_steps);
        wf.set_auto_publish_events(self.auto_publish_events);
        if self.retry_config_set {
            wf.set_retry_config(self.retry_config.clone());
        }
        if self.step_timeout_default_set {
            wf.set_step_timeout_default(self.step_timeout_default);
        }
        wf.set_live_config(
            self.live,
            self.lenient_routing,
            self.idle_timeout,
            self.cost_budget_usd,
            self.max_history,
        );
        Ok(wf)
    }

    /// The workflow name.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!(
            "WorkflowBuilder(name={:?}, steps={}, timeout={:?})",
            self.name,
            self.steps.len(),
            self.timeout
        )
    }
}
