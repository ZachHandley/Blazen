//! Python wrapper for [`blazen_llm::ModelRequest`].

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};

use blazen_llm::ModelRequest;
use blazen_llm::types::{
    ChatMessage, Dialects, MessageDialect, ReasoningConfig, ReasoningEffort, StreamDialect,
    ToolDefinition, ToolDialect,
};

use super::{PyCachePolicy, PyChatMessage, PyToolDefinition};

/// Provider-agnostic reasoning effort level.
///
/// Mirrors [`blazen_llm::types::ReasoningEffort`]. Maps to OpenAI o-series
/// ``reasoning_effort`` (``"minimal"`` / ``"low"`` / ``"medium"`` / ``"high"``);
/// providers without a discrete effort knob may translate it to an approximate
/// ``budget_tokens`` instead.
#[gen_stub_pyclass_enum]
#[pyclass(name = "ReasoningEffort", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyReasoningEffort {
    Minimal,
    Low,
    Medium,
    High,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyReasoningEffort {
    /// The canonical wire name (lowercase snake_case).
    #[getter]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn name_str(&self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Parse a reasoning-effort level from its canonical wire name.
    #[staticmethod]
    fn from_str(value: &str) -> PyResult<Self> {
        match value {
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => Err(crate::error::BlazenPyError::InvalidArgument(format!(
                "unknown reasoning effort: '{other}'"
            ))
            .into()),
        }
    }

    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn __repr__(&self) -> String {
        format!("ReasoningEffort.{}", self.name_str())
    }
}

impl From<PyReasoningEffort> for ReasoningEffort {
    fn from(e: PyReasoningEffort) -> Self {
        match e {
            PyReasoningEffort::Minimal => Self::Minimal,
            PyReasoningEffort::Low => Self::Low,
            PyReasoningEffort::Medium => Self::Medium,
            PyReasoningEffort::High => Self::High,
        }
    }
}

impl From<ReasoningEffort> for PyReasoningEffort {
    fn from(e: ReasoningEffort) -> Self {
        match e {
            ReasoningEffort::Minimal => Self::Minimal,
            ReasoningEffort::Low => Self::Low,
            ReasoningEffort::Medium => Self::Medium,
            ReasoningEffort::High => Self::High,
        }
    }
}

/// Provider-agnostic knobs to enable model reasoning / extended thinking.
///
/// Mirrors [`blazen_llm::types::ReasoningConfig`]. Each populated field is
/// translated into the target provider's wire form:
///
/// - ``effort`` maps to OpenAI o-series ``reasoning_effort``.
/// - ``budget_tokens`` maps to Anthropic ``thinking.budget_tokens`` and
///   Gemini ``thinkingConfig.thinkingBudget``.
/// - ``enabled`` is an explicit on/off switch; ``None`` means "use the
///   provider default".
///
/// ``effort`` accepts either a [`ReasoningEffort`] member or its lowercase
/// string name (``"minimal"`` / ``"low"`` / ``"medium"`` / ``"high"``).
///
/// Example:
/// ```text
///  >>> cfg = ReasoningConfig(effort="high", budget_tokens=2048, enabled=True)
///  >>> cfg = ReasoningConfig(effort=ReasoningEffort.Medium)
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "ReasoningConfig", from_py_object)]
#[derive(Clone)]
pub struct PyReasoningConfig {
    pub(crate) inner: ReasoningConfig,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyReasoningConfig {
    /// Construct a reasoning configuration.
    #[new]
    #[pyo3(signature = (*, effort=None, budget_tokens=None, enabled=None))]
    fn new(
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Union[ReasoningEffort, str]]",
            imports = ("typing",)
        ))]
        effort: Option<&Bound<'_, PyAny>>,
        budget_tokens: Option<u32>,
        enabled: Option<bool>,
    ) -> PyResult<Self> {
        let effort = effort.map(parse_effort).transpose()?;
        Ok(Self {
            inner: ReasoningConfig {
                effort,
                budget_tokens,
                enabled,
            },
        })
    }

    /// Reasoning effort level, if set.
    #[getter]
    fn effort(&self) -> Option<PyReasoningEffort> {
        self.inner.effort.map(Into::into)
    }

    /// Thinking-token budget, if set.
    #[getter]
    fn budget_tokens(&self) -> Option<u32> {
        self.inner.budget_tokens
    }

    /// Explicit on/off switch for reasoning, if set.
    #[getter]
    fn enabled(&self) -> Option<bool> {
        self.inner.enabled
    }

    fn __repr__(&self) -> String {
        format!(
            "ReasoningConfig(effort={:?}, budget_tokens={:?}, enabled={:?})",
            self.inner
                .effort
                .map(|e| PyReasoningEffort::from(e).name_str()),
            self.inner.budget_tokens,
            self.inner.enabled,
        )
    }
}

impl From<ReasoningConfig> for PyReasoningConfig {
    fn from(inner: ReasoningConfig) -> Self {
        Self { inner }
    }
}

/// Accept either a [`PyReasoningEffort`] member or a lowercase string name.
fn parse_effort(value: &Bound<'_, PyAny>) -> PyResult<ReasoningEffort> {
    if let Ok(e) = value.extract::<PyReasoningEffort>() {
        return Ok(e.into());
    }
    if let Ok(s) = value.extract::<String>() {
        return Ok(PyReasoningEffort::from_str(&s)?.into());
    }
    Err(crate::error::BlazenPyError::InvalidArgument(
        "reasoning effort must be a ReasoningEffort or a string".to_owned(),
    )
    .into())
}

/// How a model encodes **tool calls** in its output when a gateway leaks the
/// model's native control tokens as plain text instead of the structured
/// OpenAI ``tool_calls`` array.
///
/// Mirrors [`blazen_llm::types::ToolDialect`]. Only consulted when the
/// structured OpenAI ``tool_calls`` array comes back empty; a turn that already
/// returns structured tool calls is never touched.
#[gen_stub_pyclass_enum]
#[pyclass(name = "ToolDialect", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyToolDialect {
    /// Detect the dialect from the content's marker tokens and recover tool
    /// calls if any are found.
    Auto,
    /// Disable native tool-call recovery entirely (trust the structured field).
    NONE,
    /// The provider correctly returns structured OpenAI ``tool_calls``.
    OpenAiStructured,
    /// Hermes / Qwen2.5 / Qwen3 style.
    Hermes,
    /// Moonshot / Kimi K2 style.
    Moonshot,
    /// DeepSeek V3 / R1 style.
    DeepSeek,
    /// Mistral style.
    Mistral,
    /// Llama 3.1 style.
    Llama,
    /// GPT-OSS / OpenAI Harmony style.
    Harmony,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyToolDialect {
    /// The canonical wire name (lowercase snake_case).
    #[getter]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn name_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NONE => "none",
            Self::OpenAiStructured => "open_ai_structured",
            Self::Hermes => "hermes",
            Self::Moonshot => "moonshot",
            Self::DeepSeek => "deep_seek",
            Self::Mistral => "mistral",
            Self::Llama => "llama",
            Self::Harmony => "harmony",
        }
    }

    /// Parse a tool dialect from its canonical wire name.
    #[staticmethod]
    fn from_str(value: &str) -> PyResult<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "none" => Ok(Self::NONE),
            "open_ai_structured" => Ok(Self::OpenAiStructured),
            "hermes" => Ok(Self::Hermes),
            "moonshot" => Ok(Self::Moonshot),
            "deep_seek" => Ok(Self::DeepSeek),
            "mistral" => Ok(Self::Mistral),
            "llama" => Ok(Self::Llama),
            "harmony" => Ok(Self::Harmony),
            other => Err(crate::error::BlazenPyError::InvalidArgument(format!(
                "unknown tool dialect: '{other}'"
            ))
            .into()),
        }
    }

    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn __repr__(&self) -> String {
        format!("ToolDialect.{}", self.name_str())
    }
}

impl From<PyToolDialect> for ToolDialect {
    fn from(d: PyToolDialect) -> Self {
        match d {
            PyToolDialect::Auto => Self::Auto,
            PyToolDialect::NONE => Self::None,
            PyToolDialect::OpenAiStructured => Self::OpenAiStructured,
            PyToolDialect::Hermes => Self::Hermes,
            PyToolDialect::Moonshot => Self::Moonshot,
            PyToolDialect::DeepSeek => Self::DeepSeek,
            PyToolDialect::Mistral => Self::Mistral,
            PyToolDialect::Llama => Self::Llama,
            PyToolDialect::Harmony => Self::Harmony,
        }
    }
}

impl From<ToolDialect> for PyToolDialect {
    fn from(d: ToolDialect) -> Self {
        match d {
            ToolDialect::Auto => Self::Auto,
            ToolDialect::None => Self::NONE,
            ToolDialect::OpenAiStructured => Self::OpenAiStructured,
            ToolDialect::Hermes => Self::Hermes,
            ToolDialect::Moonshot => Self::Moonshot,
            ToolDialect::DeepSeek => Self::DeepSeek,
            ToolDialect::Mistral => Self::Mistral,
            ToolDialect::Llama => Self::Llama,
            ToolDialect::Harmony => Self::Harmony,
        }
    }
}

/// How a model encodes **reasoning / message channels** in its output.
///
/// Mirrors [`blazen_llm::types::MessageDialect`]. Only consulted when the
/// structured ``reasoning`` trace is absent; a response that already carries
/// structured reasoning is never touched.
#[gen_stub_pyclass_enum]
#[pyclass(name = "MessageDialect", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyMessageDialect {
    /// Detect and recover reasoning/channels from marker tokens if present.
    Auto,
    /// Disable native message recovery entirely.
    NONE,
    /// DeepSeek-R1 / QwQ / Qwen3 style ``<think>…</think>`` reasoning tags.
    ThinkTags,
    /// GPT-OSS / OpenAI Harmony channels.
    Harmony,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyMessageDialect {
    /// The canonical wire name (lowercase snake_case).
    #[getter]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn name_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NONE => "none",
            Self::ThinkTags => "think_tags",
            Self::Harmony => "harmony",
        }
    }

    /// Parse a message dialect from its canonical wire name.
    #[staticmethod]
    fn from_str(value: &str) -> PyResult<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "none" => Ok(Self::NONE),
            "think_tags" => Ok(Self::ThinkTags),
            "harmony" => Ok(Self::Harmony),
            other => Err(crate::error::BlazenPyError::InvalidArgument(format!(
                "unknown message dialect: '{other}'"
            ))
            .into()),
        }
    }

    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn __repr__(&self) -> String {
        format!("MessageDialect.{}", self.name_str())
    }
}

impl From<PyMessageDialect> for MessageDialect {
    fn from(d: PyMessageDialect) -> Self {
        match d {
            PyMessageDialect::Auto => Self::Auto,
            PyMessageDialect::NONE => Self::None,
            PyMessageDialect::ThinkTags => Self::ThinkTags,
            PyMessageDialect::Harmony => Self::Harmony,
        }
    }
}

impl From<MessageDialect> for PyMessageDialect {
    fn from(d: MessageDialect) -> Self {
        match d {
            MessageDialect::Auto => Self::Auto,
            MessageDialect::None => Self::NONE,
            MessageDialect::ThinkTags => Self::ThinkTags,
            MessageDialect::Harmony => Self::Harmony,
        }
    }
}

/// A bundle of per-kind wire-dialect selectors.
///
/// Mirrors [`blazen_llm::types::Dialects`]. Each field is unset = "inherit"
/// (fall back to the provider default, then to ``auto``). On a
/// [`ModelRequest`] this is the per-call override; on a [`ModelResponse`] it
/// reports the dialect that was actually applied/detected.
///
/// ``tool`` accepts either a [`ToolDialect`] member or its lowercase string
/// name; ``message`` accepts either a [`MessageDialect`] member or its
/// lowercase string name.
///
/// Example:
/// ```text
///  >>> d = Dialects(tool="moonshot", message="think_tags")
///  >>> d = Dialects(tool=ToolDialect.Hermes)
/// ```
/// Streaming turn-framing tokens (stream start / stop).
///
/// Mirrors [`blazen_llm::types::StreamDialect`]. ``stop_token`` (the model's
/// in-band turn terminator, e.g. Moonshot ``<|tool_calls_section_end|>``) ends
/// streamed accumulation and is sent to the model as a ``stop`` sequence.
#[gen_stub_pyclass]
#[pyclass(name = "StreamDialect", from_py_object)]
#[derive(Clone)]
pub struct PyStreamDialect {
    pub(crate) inner: StreamDialect,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyStreamDialect {
    /// Construct streaming turn-framing tokens.
    #[new]
    #[pyo3(signature = (*, start_token=None, stop_token=None))]
    fn new(start_token: Option<String>, stop_token: Option<String>) -> Self {
        Self {
            inner: StreamDialect {
                start_token,
                stop_token,
            },
        }
    }

    /// Token that opens the model's turn / tool section in streamed content.
    #[getter]
    fn start_token(&self) -> Option<String> {
        self.inner.start_token.clone()
    }

    /// Token that ends the model's turn in streamed content.
    #[getter]
    fn stop_token(&self) -> Option<String> {
        self.inner.stop_token.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "StreamDialect(start_token={:?}, stop_token={:?})",
            self.inner.start_token, self.inner.stop_token,
        )
    }
}

impl From<StreamDialect> for PyStreamDialect {
    fn from(inner: StreamDialect) -> Self {
        Self { inner }
    }
}

#[gen_stub_pyclass]
#[pyclass(name = "Dialects", from_py_object)]
#[derive(Clone)]
pub struct PyDialects {
    pub(crate) inner: Dialects,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyDialects {
    /// Construct a dialect bundle.
    #[new]
    #[pyo3(signature = (*, tool=None, message=None, stream=None))]
    fn new(
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Union[ToolDialect, str]]",
            imports = ("typing",)
        ))]
        tool: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Union[MessageDialect, str]]",
            imports = ("typing",)
        ))]
        message: Option<&Bound<'_, PyAny>>,
        stream: Option<PyStreamDialect>,
    ) -> PyResult<Self> {
        let tool = tool.map(parse_tool_dialect).transpose()?;
        let message = message.map(parse_message_dialect).transpose()?;
        Ok(Self {
            inner: Dialects {
                tool,
                message,
                stream: stream.map(|s| s.inner),
            },
        })
    }

    /// Tool-call dialect, if set.
    #[getter]
    fn tool(&self) -> Option<PyToolDialect> {
        self.inner.tool.map(Into::into)
    }

    /// Reasoning / message-channel dialect, if set.
    #[getter]
    fn message(&self) -> Option<PyMessageDialect> {
        self.inner.message.map(Into::into)
    }

    /// Streaming turn-framing tokens, if set.
    #[getter]
    fn stream(&self) -> Option<PyStreamDialect> {
        self.inner.stream.clone().map(Into::into)
    }

    fn __repr__(&self) -> String {
        format!(
            "Dialects(tool={:?}, message={:?}, stream={:?})",
            self.inner.tool.map(|d| PyToolDialect::from(d).name_str()),
            self.inner
                .message
                .map(|d| PyMessageDialect::from(d).name_str()),
            self.inner
                .stream
                .as_ref()
                .map(|s| (s.start_token.clone(), s.stop_token.clone())),
        )
    }
}

impl From<Dialects> for PyDialects {
    fn from(inner: Dialects) -> Self {
        Self { inner }
    }
}

/// Accept either a [`PyToolDialect`] member or a lowercase string name.
fn parse_tool_dialect(value: &Bound<'_, PyAny>) -> PyResult<ToolDialect> {
    if let Ok(d) = value.extract::<PyToolDialect>() {
        return Ok(d.into());
    }
    if let Ok(s) = value.extract::<String>() {
        return Ok(PyToolDialect::from_str(&s)?.into());
    }
    Err(crate::error::BlazenPyError::InvalidArgument(
        "tool dialect must be a ToolDialect or a string".to_owned(),
    )
    .into())
}

/// Accept either a [`PyMessageDialect`] member or a lowercase string name.
fn parse_message_dialect(value: &Bound<'_, PyAny>) -> PyResult<MessageDialect> {
    if let Ok(d) = value.extract::<PyMessageDialect>() {
        return Ok(d.into());
    }
    if let Ok(s) = value.extract::<String>() {
        return Ok(PyMessageDialect::from_str(&s)?.into());
    }
    Err(crate::error::BlazenPyError::InvalidArgument(
        "message dialect must be a MessageDialect or a string".to_owned(),
    )
    .into())
}

/// A provider-agnostic chat-completion request.
///
/// Mirrors [`blazen_llm::ModelRequest`]. Most code paths build the
/// request inline inside ``Model.complete(messages, options)``;
/// `ModelRequest` is the typed alternative for callers that want to
/// inspect, serialize, or hand off the full request body explicitly.
///
/// Example:
/// ```text
///  >>> req = ModelRequest(
///  ...     messages=[ChatMessage.user("hi")],
///  ...     temperature=0.0,
///  ...     max_tokens=100,
///  ... )
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "ModelRequest", from_py_object)]
#[derive(Clone)]
pub struct PyModelRequest {
    pub(crate) inner: ModelRequest,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyModelRequest {
    /// Construct a completion request.
    #[new]
    #[pyo3(signature = (
        *,
        messages,
        tools=None,
        temperature=None,
        max_tokens=None,
        top_p=None,
        response_format=None,
        model=None,
        modalities=None,
        cache=None,
        reasoning=None,
        dialects=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        messages: Vec<PyRef<'_, PyChatMessage>>,
        tools: Option<Vec<PyRef<'_, PyToolDefinition>>>,
        temperature: Option<f32>,
        max_tokens: Option<u32>,
        top_p: Option<f32>,
        response_format: Option<&Bound<'_, PyAny>>,
        model: Option<String>,
        modalities: Option<Vec<String>>,
        cache: Option<PyCachePolicy>,
        reasoning: Option<PyReasoningConfig>,
        dialects: Option<PyDialects>,
    ) -> PyResult<Self> {
        let rust_messages: Vec<ChatMessage> = messages.iter().map(|m| m.inner.clone()).collect();
        let rust_tools: Vec<ToolDefinition> = tools
            .map(|v| v.iter().map(|t| t.inner.clone()).collect())
            .unwrap_or_default();
        let rf_value = response_format
            .map(|rf| crate::convert::py_to_json(py, rf))
            .transpose()?;
        Ok(Self {
            inner: ModelRequest {
                messages: rust_messages,
                tools: rust_tools,
                temperature,
                max_tokens,
                top_p,
                response_format: rf_value,
                model,
                modalities,
                image_config: None,
                audio_config: None,
                tool_choice: None,
                cache: cache.map(Into::into).unwrap_or_default(),
                reasoning: reasoning.map(|r| r.inner),
                dialects: dialects.map(|d| d.inner).unwrap_or_default(),
            },
        })
    }

    /// The conversation messages.
    #[getter]
    fn messages(&self) -> Vec<PyChatMessage> {
        self.inner
            .messages
            .iter()
            .map(|m| PyChatMessage { inner: m.clone() })
            .collect()
    }

    /// Tool definitions available to the model.
    #[getter]
    fn tools(&self) -> Vec<PyToolDefinition> {
        self.inner
            .tools
            .iter()
            .map(|t| PyToolDefinition { inner: t.clone() })
            .collect()
    }

    /// Sampling temperature, if set.
    #[getter]
    fn temperature(&self) -> Option<f32> {
        self.inner.temperature
    }

    /// Maximum output tokens, if set.
    #[getter]
    fn max_tokens(&self) -> Option<u32> {
        self.inner.max_tokens
    }

    /// Nucleus sampling parameter, if set.
    #[getter]
    fn top_p(&self) -> Option<f32> {
        self.inner.top_p
    }

    /// Model override for this request, if set.
    #[getter]
    fn model(&self) -> Option<&str> {
        self.inner.model.as_deref()
    }

    /// Output modalities (`["text"]`, `["image", "text"]`, ...), if set.
    #[getter]
    fn modalities(&self) -> Option<Vec<String>> {
        self.inner.modalities.clone()
    }

    /// The prompt-caching policy for this request (defaults to
    /// ``CachePolicy.auto()``).
    #[getter]
    fn cache(&self) -> PyCachePolicy {
        PyCachePolicy::from(self.inner.cache.clone())
    }

    /// The reasoning / extended-thinking configuration for this request, if set.
    #[getter]
    fn reasoning(&self) -> Option<PyReasoningConfig> {
        self.inner.reasoning.clone().map(Into::into)
    }

    /// The per-call wire-dialect overrides for this request (defaults to an
    /// empty/all-inherit bundle).
    #[getter]
    fn dialects(&self) -> PyDialects {
        self.inner.dialects.clone().into()
    }

    /// JSON schema / response-format hint, returned as a Python dict.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "typing.Optional[typing.Any]", imports = ("typing",)))]
    fn response_format(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.inner.response_format {
            Some(v) => Ok(Some(crate::convert::json_to_py(py, v)?)),
            None => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelRequest(messages={}, tools={}, temperature={:?}, max_tokens={:?})",
            self.inner.messages.len(),
            self.inner.tools.len(),
            self.inner.temperature,
            self.inner.max_tokens,
        )
    }
}

impl From<ModelRequest> for PyModelRequest {
    fn from(inner: ModelRequest) -> Self {
        Self { inner }
    }
}
