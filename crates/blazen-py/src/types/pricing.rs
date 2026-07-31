//! Python bindings for model pricing and the pricing registry.

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use blazen_llm::traits::ModelPricing;

/// Pricing information for a model.
///
/// Example:
/// ```text
///  >>> pricing = ModelPricing(input_per_million=1.0, output_per_million=2.0)
///  >>> pricing.input_per_million
///  1.0
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "ModelPricing", from_py_object)]
#[derive(Clone)]
pub struct PyModelPricing {
    pub(crate) inner: ModelPricing,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyModelPricing {
    #[new]
    #[pyo3(signature = (*, input_per_million=None, output_per_million=None, per_image=None, per_second=None))]
    fn new(
        input_per_million: Option<f64>,
        output_per_million: Option<f64>,
        per_image: Option<f64>,
        per_second: Option<f64>,
    ) -> Self {
        Self {
            inner: ModelPricing {
                input_per_million,
                output_per_million,
                per_image,
                per_second,
            },
        }
    }

    /// Cost per million input tokens in USD.
    #[getter]
    fn input_per_million(&self) -> Option<f64> {
        self.inner.input_per_million
    }

    /// Cost per million output tokens in USD.
    #[getter]
    fn output_per_million(&self) -> Option<f64> {
        self.inner.output_per_million
    }

    /// Cost per image in USD.
    #[getter]
    fn per_image(&self) -> Option<f64> {
        self.inner.per_image
    }

    /// Cost per second of compute in USD.
    #[getter]
    fn per_second(&self) -> Option<f64> {
        self.inner.per_second
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelPricing(input_per_million={:?}, output_per_million={:?}, per_image={:?}, per_second={:?})",
            self.inner.input_per_million,
            self.inner.output_per_million,
            self.inner.per_image,
            self.inner.per_second,
        )
    }
}

/// Register pricing for a model ID.
///
/// Args:
///     model_id: The model identifier (e.g. "my-custom-model").
///     pricing: A ``ModelPricing`` object with at least ``input_per_million``
///         and ``output_per_million`` set.
///
/// Example:
/// ```text
///  >>> register_pricing("my-model", ModelPricing(input_per_million=1.0, output_per_million=2.0))
/// ```
#[gen_stub_pyfunction]
#[pyfunction]
pub fn register_pricing(model_id: &str, pricing: &PyModelPricing) {
    if let (Some(input), Some(output)) = (
        pricing.inner.input_per_million,
        pricing.inner.output_per_million,
    ) {
        blazen_llm::register_pricing(
            model_id,
            blazen_llm::PricingEntry {
                input_per_million: input,
                output_per_million: output,
                per_image: pricing.inner.per_image,
                per_second: pricing.inner.per_second,
                cache_read_per_million: None,
                cache_write_per_million: None,
            },
        );
    }
}

/// Look up pricing for a model ID.
///
/// Returns ``None`` if the model is unknown.
///
/// Args:
///     model_id: The model identifier.
///
/// Returns:
///     Optional ``ModelPricing`` with input and output costs.
///
/// Example:
/// ```text
///  >>> pricing = lookup_pricing("gpt-4o")
///  >>> if pricing:
///  ...     print(pricing.input_per_million)
/// ```
#[gen_stub_pyfunction]
#[pyfunction]
#[must_use]
pub fn lookup_pricing(model_id: &str) -> Option<PyModelPricing> {
    blazen_llm::lookup_pricing(model_id).map(|e| PyModelPricing {
        inner: ModelPricing {
            input_per_million: Some(e.input_per_million),
            output_per_million: Some(e.output_per_million),
            per_image: e.per_image,
            per_second: e.per_second,
        },
    })
}

/// Compute USD cost of an image-generation request.
///
/// Looks up the registered ``per_image`` price for ``model_id`` and returns
/// ``per_image * image_count``. Returns ``None`` if the model is unknown or
/// has no per-image price.
#[gen_stub_pyfunction]
#[pyfunction]
#[must_use]
pub fn compute_image_cost(model_id: &str, image_count: u32) -> Option<f64> {
    blazen_llm::pricing::compute_image_cost(model_id, image_count)
}

/// Compute USD cost of an audio request (TTS or STT).
///
/// Looks up the registered ``per_second`` price for ``model_id`` and returns
/// ``per_second * seconds``. Returns ``None`` if the model is unknown or has
/// no per-second price.
#[gen_stub_pyfunction]
#[pyfunction]
#[must_use]
pub fn compute_audio_cost(model_id: &str, seconds: f64) -> Option<f64> {
    blazen_llm::pricing::compute_audio_cost(model_id, seconds)
}

/// Compute USD cost of a video-generation request.
///
/// Looks up the registered ``per_second`` price for ``model_id`` and returns
/// ``per_second * seconds``. Returns ``None`` if the model is unknown or has
/// no per-second price.
#[gen_stub_pyfunction]
#[pyfunction]
#[must_use]
pub fn compute_video_cost(model_id: &str, seconds: f64) -> Option<f64> {
    blazen_llm::pricing::compute_video_cost(model_id, seconds)
}

/// Refresh the pricing registry from a remote catalog (defaults to the
/// blazen.dev Cloudflare Worker, which serves a daily-updated mirror of
/// models.dev and live OpenRouter / Together pricing).
///
/// Call once at app startup to populate pricing for the ~1600+ models the
/// build-time baked baseline doesn't carry. Returns the number of entries
/// registered. Misses still return ``None`` from ``compute_cost``; this
/// function does not retry or cache beyond the global registry.
///
/// Args:
///     url: Optional override for the bulk endpoint. Defaults to
///         ``https://blazen.dev/api/pricing.json``.
///
/// Example:
/// ```text
///  >>> count = await refresh_pricing()
///  >>> print(f"loaded {count} pricing entries")
/// ```
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (url=None))]
pub fn refresh_pricing(py: Python<'_>, url: Option<String>) -> PyResult<Bound<'_, PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        let target = url.unwrap_or_else(|| blazen_llm::DEFAULT_PRICING_URL.to_owned());
        blazen_llm::refresh_default_with_url(&target)
            .await
            .map(|n| n as u64)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

/// Bulk refresh the pricing registry from ``DEFAULT_PRICING_URL`` using the
/// platform-default HTTP client. Direct parity with
/// :func:`blazen_llm::refresh_default`.
///
/// Returns the number of pricing entries registered.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn refresh_default(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        blazen_llm::refresh_default()
            .await
            .map(|n| n as u64)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

/// Bulk refresh the pricing registry from ``url`` using the platform-default
/// HTTP client. Direct parity with :func:`blazen_llm::refresh_default_with_url`.
///
/// Returns the number of pricing entries registered.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn refresh_default_with_url(py: Python<'_>, url: String) -> PyResult<Bound<'_, PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        blazen_llm::refresh_default_with_url(&url)
            .await
            .map(|n| n as u64)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

/// Fetch a single model's pricing from ``DEFAULT_MODEL_PRICING_URL_BASE``
/// using the platform-default HTTP client and register it. Returns the
/// registered :class:`ModelPricing` or ``None`` on a 404 (so callers can
/// distinguish "no such model" from a transport failure). Direct parity with
/// :func:`blazen_llm::fetch_one_default`.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn fetch_one_default(py: Python<'_>, model_id: String) -> PyResult<Bound<'_, PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        blazen_llm::fetch_one_default(&model_id)
            .await
            .map(|opt| {
                opt.map(|e| PyModelPricing {
                    inner: ModelPricing {
                        input_per_million: Some(e.input_per_million),
                        output_per_million: Some(e.output_per_million),
                        per_image: e.per_image,
                        per_second: e.per_second,
                    },
                })
            })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

/// Fetch a single model's pricing from ``{url_base}{model_id}`` using the
/// platform-default HTTP client and register it. Returns ``None`` on a 404.
/// Direct parity with :func:`blazen_llm::fetch_one_default_with_url_base`.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn fetch_one_default_with_url_base(
    py: Python<'_>,
    url_base: String,
    model_id: String,
) -> PyResult<Bound<'_, PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        blazen_llm::fetch_one_default_with_url_base(&url_base, &model_id)
            .await
            .map(|opt| {
                opt.map(|e| PyModelPricing {
                    inner: ModelPricing {
                        input_per_million: Some(e.input_per_million),
                        output_per_million: Some(e.output_per_million),
                        per_image: e.per_image,
                        per_second: e.per_second,
                    },
                })
            })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}
