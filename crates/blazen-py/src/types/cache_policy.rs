//! Python wrapper for [`blazen_llm::types::CachePolicy`].
//!
//! `CachePolicy` is a sum type with data-carrying variants (`Explicit {
//! breakpoints }`, `Handle { id }`), so it cannot be expressed as a plain
//! `#[pyclass] enum` (PyO3 unit enums carry no payload). Instead this mirrors
//! the [`PyFinishReason`](super::finish_reason::PyFinishReason) idiom: a
//! `#[pyclass]` struct wrapping the core enum, constructed via four
//! `staticmethod` constructors — `CachePolicy.auto()`, `.off()`,
//! `.explicit(breakpoints)`, and `.handle(id)`.
//!
//! Wire it onto a request via the `cache=` kwarg on `ModelRequest`; `None`
//! maps to [`CachePolicy::Auto`] (the core default).

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use blazen_llm::types::CachePolicy;

/// Prompt/context-caching policy for a completion request.
///
/// `Auto` (the default) lets each provider cache its stable prefix using its
/// native mechanism. `Off` disables caching where the provider allows.
/// `Explicit` pins exact cache breakpoints (providers that don't support it
/// treat it as `Auto`). `Handle` references a provider-managed cache created
/// via [`CacheManager`](crate::cache.CacheManager) (e.g. a Gemini
/// `cachedContents/{id}` resource).
///
/// Example:
/// ```text
///  >>> req = ModelRequest(messages=[ChatMessage.user("hi")],
///  ...                    cache=CachePolicy.explicit(2))
///  >>> # reference a managed cache previously created via CacheManager:
///  >>> req = ModelRequest(messages=[...], cache=CachePolicy.handle(handle.id))
/// ```
#[gen_stub_pyclass]
#[pyclass(name = "CachePolicy", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyCachePolicy {
    pub(crate) inner: CachePolicy,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCachePolicy {
    /// Provider chooses the best breakpoints automatically (the default).
    #[staticmethod]
    fn auto() -> Self {
        Self {
            inner: CachePolicy::Auto,
        }
    }

    /// Disable prompt caching for this request.
    #[staticmethod]
    fn off() -> Self {
        Self {
            inner: CachePolicy::Off,
        }
    }

    /// Place `breakpoints` explicit cache breakpoints at the end of the stable
    /// prefix. Providers cap this (e.g. Anthropic allows 4); providers without
    /// explicit-breakpoint support treat this as ``auto()``.
    #[staticmethod]
    fn explicit(breakpoints: u8) -> Self {
        Self {
            inner: CachePolicy::Explicit { breakpoints },
        }
    }

    /// Reference a provider-managed cache by id (e.g. a Gemini
    /// ``cachedContents/{id}`` resource created via ``CacheManager.create``).
    /// Providers without managed caches treat this as ``auto()``.
    #[staticmethod]
    fn handle(id: String) -> Self {
        Self {
            inner: CachePolicy::Handle { id },
        }
    }

    /// Variant tag: ``"auto"``, ``"off"``, ``"explicit"``, or ``"handle"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            CachePolicy::Auto => "auto",
            CachePolicy::Off => "off",
            CachePolicy::Explicit { .. } => "explicit",
            CachePolicy::Handle { .. } => "handle",
        }
    }

    /// The breakpoint count for ``explicit`` policies; ``None`` otherwise.
    #[getter]
    fn breakpoints(&self) -> Option<u8> {
        if let CachePolicy::Explicit { breakpoints } = &self.inner {
            Some(*breakpoints)
        } else {
            None
        }
    }

    /// The managed-cache id for ``handle`` policies; ``None`` otherwise.
    #[getter]
    fn id(&self) -> Option<String> {
        if let CachePolicy::Handle { id } = &self.inner {
            Some(id.clone())
        } else {
            None
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            CachePolicy::Auto => "CachePolicy.auto()".to_owned(),
            CachePolicy::Off => "CachePolicy.off()".to_owned(),
            CachePolicy::Explicit { breakpoints } => {
                format!("CachePolicy.explicit({breakpoints})")
            }
            CachePolicy::Handle { id } => format!("CachePolicy.handle({id:?})"),
        }
    }
}

impl From<PyCachePolicy> for CachePolicy {
    fn from(p: PyCachePolicy) -> Self {
        p.inner
    }
}

impl From<CachePolicy> for PyCachePolicy {
    fn from(inner: CachePolicy) -> Self {
        Self { inner }
    }
}
