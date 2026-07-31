//! Generic and type-erased music-provider wrappers.
//!
//! [`MusicBackendHandle`] is a thin generic newtype around a concrete
//! [`MusicBackend`] implementation. It exists so callers can keep static
//! dispatch when they know the engine type at compile time.
//!
//! [`DynMusicProvider`] is the type-erased newtype around
//! `Arc<dyn MusicBackend>` used by the manager / pipeline layer where
//! engines are chosen at runtime. It is a concrete local struct (rather
//! than a bare `Arc<dyn ...>` alias) so the foreign compute-trait bridge
//! impls in [`crate::model_impl`] satisfy Rust's orphan rule.

use std::ops::Deref;
use std::sync::Arc;

use async_trait::async_trait;
use blazen_audio::{AudioBackend, AudioError, GeneratedAudio};

use crate::error::MusicError;
use crate::traits::MusicBackend;

/// Statically-dispatched wrapper around a concrete [`MusicBackend`].
///
/// Cheap to clone — the inner backend is held by value, so call sites that
/// need shared ownership should construct a [`DynMusicProvider`] (which
/// wraps the backend in an `Arc`) instead.
#[derive(Debug, Clone)]
pub struct MusicBackendHandle<B: MusicBackend> {
    inner: B,
}

impl<B: MusicBackend> MusicBackendHandle<B> {
    /// Wrap an existing backend.
    pub const fn new(backend: B) -> Self {
        Self { inner: backend }
    }

    /// Borrow the wrapped backend.
    pub const fn backend(&self) -> &B {
        &self.inner
    }

    /// Unwrap to the wrapped backend.
    pub fn into_inner(self) -> B {
        self.inner
    }

    /// Generate music. See [`MusicBackend::generate_music`].
    ///
    /// # Errors
    ///
    /// Forwards any [`MusicError`] returned by the wrapped backend.
    pub async fn generate_music(
        &self,
        prompt: &str,
        duration_seconds: f32,
    ) -> Result<GeneratedAudio, MusicError> {
        self.inner.generate_music(prompt, duration_seconds).await
    }

    /// Generate a sound effect. See [`MusicBackend::generate_sfx`].
    ///
    /// # Errors
    ///
    /// Forwards any [`MusicError`] returned by the wrapped backend.
    pub async fn generate_sfx(
        &self,
        prompt: &str,
        duration_seconds: f32,
    ) -> Result<GeneratedAudio, MusicError> {
        self.inner.generate_sfx(prompt, duration_seconds).await
    }
}

#[async_trait]
impl<B: MusicBackend> AudioBackend for MusicBackendHandle<B> {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn provider_kind(&self) -> &str {
        self.inner.provider_kind()
    }

    async fn load(&self) -> Result<(), AudioError> {
        self.inner.load().await
    }

    async fn unload(&self) -> Result<(), AudioError> {
        self.inner.unload().await
    }

    async fn is_loaded(&self) -> bool {
        self.inner.is_loaded().await
    }
}

#[async_trait]
impl<B: MusicBackend> MusicBackend for MusicBackendHandle<B> {
    async fn generate_music(
        &self,
        prompt: &str,
        duration_seconds: f32,
    ) -> Result<GeneratedAudio, MusicError> {
        self.inner.generate_music(prompt, duration_seconds).await
    }

    async fn generate_sfx(
        &self,
        prompt: &str,
        duration_seconds: f32,
    ) -> Result<GeneratedAudio, MusicError> {
        self.inner.generate_sfx(prompt, duration_seconds).await
    }
}

/// Type-erased music provider handle used by the manager / pipeline layer
/// when the concrete engine is selected at runtime.
///
/// Wraps `Arc<dyn MusicBackend>` in a concrete local newtype so the
/// foreign compute-trait bridge impls (`ComputeProvider`,
/// `AudioGeneration`, `LocalModel`) in [`crate::model_impl`] are legal
/// under Rust's orphan rule. Implements [`Deref`] to `dyn MusicBackend`
/// so the full [`MusicBackend`] surface (including the streaming methods)
/// remains callable directly on the wrapper.
#[derive(Clone)]
pub struct DynMusicProvider(pub Arc<dyn MusicBackend>);

impl DynMusicProvider {
    /// Wrap a pre-erased backend.
    #[must_use]
    pub fn new(backend: Arc<dyn MusicBackend>) -> Self {
        Self(backend)
    }

    /// Build an erased provider from any concrete [`MusicBackend`].
    #[must_use]
    pub fn erase<B: MusicBackend + 'static>(backend: B) -> Self {
        Self(Arc::new(backend))
    }

    /// Borrow the underlying erased backend.
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn MusicBackend> {
        &self.0
    }
}

impl Deref for DynMusicProvider {
    type Target = dyn MusicBackend;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl std::fmt::Debug for DynMusicProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynMusicProvider")
            .field("id", &self.0.id())
            .field("provider_kind", &self.0.provider_kind())
            .finish()
    }
}
