//! Local newtype wrapper for the target-selected embedding backend.
//!
//! `EmbedModel` is a newtype around the concrete backend model
//! (`FastEmbedModel` or `TractEmbedModel`, picked by feature / target-cfg —
//! see [`crate`] docs). It exists so that this crate owns a *local* type for
//! the [`blazen_llm_core::traits::EmbeddingModel`] impl in
//! [`crate::model_impl`]: implementing a foreign trait for a bare re-export
//! alias of a foreign struct violates the orphan rule (E0117).
//!
//! Mirrors the `DynCodecProvider` newtype pattern in `blazen-audio-codec`:
//! a private inner field, `new`, an accessor, and a [`std::ops::Deref`] to the
//! inner so callers keep bare access to the backend's inherent methods
//! (`model_id`, `dimensions`, `embed`).

/// The concrete backend model type selected for the current build.
///
/// Resolved by the same feature / target-cfg priority documented on
/// [`crate`]. Kept private; downstream code uses [`EmbedModel`].
// --- Forced fastembed (feature wins over target-cfg default) ---
#[cfg(feature = "embed-fastembed")]
type InnerModel = blazen_embed_fastembed::FastEmbedModel;

// --- Forced tract (only when fastembed is NOT also forced) ---
#[cfg(all(feature = "embed-tract", not(feature = "embed-fastembed")))]
type InnerModel = blazen_embed_tract::TractEmbedModel;

// --- Default fastembed on ORT-supported triples (no override feature set) ---
#[cfg(all(
    not(feature = "embed-fastembed"),
    not(feature = "embed-tract"),
    not(target_family = "wasm"),
    not(target_env = "musl"),
    any(
        all(target_arch = "x86_64", target_os = "linux"),
        all(target_arch = "x86_64", target_os = "windows"),
        all(target_arch = "aarch64", target_os = "macos"),
    )
))]
type InnerModel = blazen_embed_fastembed::FastEmbedModel;

// --- Default tract on every other target (no override feature set) ---
#[cfg(all(
    not(feature = "embed-fastembed"),
    not(feature = "embed-tract"),
    any(
        target_family = "wasm",
        target_env = "musl",
        all(target_arch = "aarch64", target_os = "linux"),
        all(target_arch = "aarch64", target_os = "windows"),
        all(target_arch = "x86_64", target_os = "macos"),
    )
))]
type InnerModel = blazen_embed_tract::TractEmbedModel;

/// Local newtype over the target-selected embedding backend model.
///
/// Construct from an already-loaded backend model with [`EmbedModel::new`],
/// borrow the inner backend with [`EmbedModel::inner`], or call the backend's
/// inherent methods directly through the [`std::ops::Deref`] impl.
pub struct EmbedModel(InnerModel);

// Manual `Debug` rather than `#[derive]`: the fastembed backend
// (`FastEmbedModel`) does not implement `Debug`, so a derive would not compile
// on the fastembed target. We surface the backend identity via its inherent
// `model_id` / `dimensions` accessors (reached through `Deref`), mirroring the
// custom `Debug` on `blazen-audio-codec`'s `DynCodecProvider`.
impl std::fmt::Debug for EmbedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedModel")
            .field("model_id", &self.0.model_id())
            .field("dimensions", &self.0.dimensions())
            .finish_non_exhaustive()
    }
}

impl EmbedModel {
    /// Construct the target-selected backend model from options.
    ///
    /// Delegates to the inner backend's `from_options` (either
    /// `FastEmbedModel::from_options` or `TractEmbedModel::from_options`,
    /// per the same feature / target-cfg priority that selects [`InnerModel`])
    /// and wraps the result in the newtype.
    ///
    /// `EmbedOptions` and `EmbedError` are the crate-level cfg-aliases that
    /// resolve to the matching backend's option / error types, so a single
    /// delegating fn covers every target: both backends share the
    /// `from_options(Options) -> Result<Self, Error>` shape.
    ///
    /// # Errors
    ///
    /// Returns the backend's `EmbedError` if the inner `from_options` fails
    /// (e.g. unknown model name, download failure, or an unsupported target).
    pub fn from_options(opts: crate::EmbedOptions) -> Result<Self, crate::EmbedError> {
        Ok(Self(InnerModel::from_options(opts)?))
    }

    /// Wrap an already-loaded backend model.
    #[must_use]
    pub fn new(inner: InnerModel) -> Self {
        Self(inner)
    }

    /// Borrow the underlying backend model.
    #[must_use]
    pub fn inner(&self) -> &InnerModel {
        &self.0
    }

    /// Consume the wrapper and return the underlying backend model.
    #[must_use]
    pub fn into_inner(self) -> InnerModel {
        self.0
    }
}

impl From<InnerModel> for EmbedModel {
    fn from(inner: InnerModel) -> Self {
        Self(inner)
    }
}

impl std::ops::Deref for EmbedModel {
    type Target = InnerModel;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
