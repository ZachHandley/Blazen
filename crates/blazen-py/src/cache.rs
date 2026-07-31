//! Provider-managed cache-handle lifecycle for the Python binding.
//!
//! Some providers (Gemini `cachedContents/{id}`, Moonshot legacy) expose
//! *explicit* managed prompt caches: you create a named cache from a large
//! context, receive a handle/id with a TTL, and reference it on later requests
//! via [`CachePolicy.handle(id)`](crate::types::cache_policy::PyCachePolicy).
//! The core surface for this lives on [`blazen_llm::traits::Model`]
//! (`supports_cache_handles`, `create_cache`, `get_cache`, `delete_cache`,
//! `list_caches`).
//!
//! Rather than bolt four lifecycle methods onto every provider, this module
//! exposes a single [`CacheManager`](PyCacheManager) constructed from any
//! [`Model`](crate::providers::PyModel) (built-in provider or Python subclass,
//! resolved via [`arc_from_bound`](crate::providers::model::arc_from_bound)).
//! Providers without explicit-cache support surface the core "unsupported"
//! error (or an empty list, for [`list`](PyCacheManager::list)) unchanged.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use blazen_llm::Model;
use blazen_llm::types::cache_handle::{
    CacheCreateRequest as CoreCacheCreateRequest, CacheHandle as CoreCacheHandle,
};

use crate::providers::PyModel;
use crate::providers::model::arc_from_bound;
use crate::types::PyChatMessage;

// ---------------------------------------------------------------------------
// PyCacheHandle
// ---------------------------------------------------------------------------

/// A handle to a provider-managed cached context (e.g. Gemini
/// `cachedContents/{id}`).
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheHandle`]. Reference the
/// `id` on later completion requests via
/// [`CachePolicy.handle(id)`](crate::types::cache_policy::PyCachePolicy).
#[gen_stub_pyclass]
#[pyclass(name = "CacheHandle", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyCacheHandle {
    pub(crate) inner: CoreCacheHandle,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCacheHandle {
    /// Provider resource id/name (e.g. ``"cachedContents/abc123"``).
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    /// Model the cache is bound to.
    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    /// Tokens stored in the cache, if reported by the provider.
    #[getter]
    fn token_count(&self) -> Option<u32> {
        self.inner.token_count
    }

    /// RFC3339 expiry timestamp, if reported by the provider.
    #[getter]
    fn expire_time(&self) -> Option<&str> {
        self.inner.expire_time.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "CacheHandle(id={:?}, model={:?}, token_count={:?})",
            self.inner.id, self.inner.model, self.inner.token_count
        )
    }
}

impl From<CoreCacheHandle> for PyCacheHandle {
    fn from(inner: CoreCacheHandle) -> Self {
        Self { inner }
    }
}

// ---------------------------------------------------------------------------
// PyCacheCreateRequest
// ---------------------------------------------------------------------------

/// Request to create a provider-managed cache.
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheCreateRequest`]. `messages`
/// reuse the [`ChatMessage`](crate::types::PyChatMessage) wrapper.
///
/// Example:
/// ```text
///  >>> req = CacheCreateRequest(
///  ...     model="gemini-2.5-flash",
///  ...     messages=[ChatMessage.user(long_context)],
///  ...     ttl_seconds=3600,
///  ... )
///  >>> handle = await CacheManager(model).create(req)
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "CacheCreateRequest", from_py_object)]
#[derive(Clone)]
pub struct PyCacheCreateRequest {
    pub(crate) inner: CoreCacheCreateRequest,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCacheCreateRequest {
    /// Construct a cache-creation request.
    #[new]
    #[pyo3(signature = (
        *,
        model,
        messages,
        system=None,
        ttl_seconds=None,
        display_name=None,
    ))]
    fn new(
        model: String,
        messages: Vec<PyRef<'_, PyChatMessage>>,
        system: Option<String>,
        ttl_seconds: Option<u64>,
        display_name: Option<String>,
    ) -> Self {
        let rust_messages = messages.iter().map(|m| m.inner.clone()).collect();
        Self {
            inner: CoreCacheCreateRequest {
                model,
                messages: rust_messages,
                system,
                ttl_seconds,
                display_name,
            },
        }
    }

    /// Model the cache is bound to.
    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    /// The messages/content to cache.
    #[getter]
    fn messages(&self) -> Vec<PyChatMessage> {
        self.inner
            .messages
            .iter()
            .map(|m| PyChatMessage { inner: m.clone() })
            .collect()
    }

    /// Optional system instruction to cache.
    #[getter]
    fn system(&self) -> Option<&str> {
        self.inner.system.as_deref()
    }

    /// TTL in seconds (provider default when ``None``).
    #[getter]
    fn ttl_seconds(&self) -> Option<u64> {
        self.inner.ttl_seconds
    }

    /// Optional human-friendly display name.
    #[getter]
    fn display_name(&self) -> Option<&str> {
        self.inner.display_name.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "CacheCreateRequest(model={:?}, messages={}, ttl_seconds={:?})",
            self.inner.model,
            self.inner.messages.len(),
            self.inner.ttl_seconds
        )
    }
}

// ---------------------------------------------------------------------------
// PyCacheManager
// ---------------------------------------------------------------------------

/// Lifecycle manager for provider-managed (explicit) prompt caches.
///
/// Construct via ``CacheManager(model)`` with any
/// [`Model`](crate::providers::PyModel) (built-in provider, decorated model,
/// or a Python subclass). Call [`supports`](Self::supports) first to check
/// whether the wrapped provider exposes explicit caches; providers that don't
/// will surface an "unsupported" error from [`create`](Self::create) /
/// [`get`](Self::get) / [`delete`](Self::delete) and an empty list from
/// [`list`](Self::list).
///
/// Example:
/// ```text
///  >>> mgr = CacheManager(Model.gemini())
///  >>> if mgr.supports():
///  ...     handle = await mgr.create(CacheCreateRequest(model="gemini-2.5-flash",
///  ...                                                  messages=[...]))
///  ...     resp = await model.complete([...], ModelOptions())  # cache=handle.id
///  ...     await mgr.delete(handle.id)
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "CacheManager")]
pub struct PyCacheManager {
    model: Arc<dyn Model>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCacheManager {
    /// Build a cache manager over the given completion model.
    #[new]
    fn new(model: Bound<'_, PyModel>) -> Self {
        Self {
            model: arc_from_bound(&model),
        }
    }

    /// Whether the wrapped provider supports explicit managed caches
    /// (create/get/delete handles). Returns ``False`` for providers that cache
    /// only automatically or not at all.
    fn supports(&self) -> bool {
        self.model.supports_cache_handles()
    }

    /// Create a provider-managed cache from the given context.
    ///
    /// Returns the [`CacheHandle`](PyCacheHandle) whose ``id`` can be referenced
    /// on later completion requests. Raises if the provider does not support
    /// explicit caches.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, CacheHandle]", imports = ("typing",)))]
    fn create<'py>(
        &self,
        py: Python<'py>,
        request: PyRef<'py, PyCacheCreateRequest>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let model = self.model.clone();
        let core_request = request.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let handle = model
                .create_cache(core_request)
                .await
                .map_err(crate::error::blazen_error_to_pyerr)?;
            Ok(PyCacheHandle::from(handle))
        })
    }

    /// Fetch a managed cache by id. Resolves to ``None`` when no cache with
    /// that id exists; raises if the provider does not support explicit caches.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, typing.Optional[CacheHandle]]", imports = ("typing",)))]
    fn get<'py>(&self, py: Python<'py>, id: String) -> PyResult<Bound<'py, PyAny>> {
        let model = self.model.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let handle = model
                .get_cache(&id)
                .await
                .map_err(crate::error::blazen_error_to_pyerr)?;
            Ok(handle.map(PyCacheHandle::from))
        })
    }

    /// Delete a managed cache by id. Raises if the provider does not support
    /// explicit caches.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, None]", imports = ("typing",)))]
    fn delete<'py>(&self, py: Python<'py>, id: String) -> PyResult<Bound<'py, PyAny>> {
        let model = self.model.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            model
                .delete_cache(&id)
                .await
                .map_err(crate::error::blazen_error_to_pyerr)?;
            Ok(())
        })
    }

    /// List the managed caches the provider currently holds. Resolves to an
    /// empty list (not an error) for providers without explicit-cache support.
    #[gen_stub(override_return_type(type_repr = "typing.Coroutine[typing.Any, typing.Any, typing.List[CacheHandle]]", imports = ("typing",)))]
    fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let model = self.model.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let handles = model
                .list_caches()
                .await
                .map_err(crate::error::blazen_error_to_pyerr)?;
            Ok(handles
                .into_iter()
                .map(PyCacheHandle::from)
                .collect::<Vec<_>>())
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "CacheManager(model={:?}, supports={})",
            self.model.model_id(),
            self.model.supports_cache_handles()
        )
    }
}
