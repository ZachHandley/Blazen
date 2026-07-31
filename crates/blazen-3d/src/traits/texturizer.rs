//! The [`Texturizer3dBackend`] trait — capability for applying or
//! generating a texture/material on an existing 3D mesh.

use async_trait::async_trait;

use crate::errors::Texturizer3dError;

// Request/result DTOs now live in the `blazen-media-types` leaf crate
// (re-exported here so `crate::traits::texturizer::{…}` paths and the
// crate-root re-exports in `lib.rs` are unchanged).
pub use blazen_media_types::{PbrMaps, TexturizeRequest, TexturizeResult};

/// Capability trait for engines that apply or generate a texture /
/// material on an existing 3D mesh.
///
/// Implementors take a GLB (or OBJ) mesh plus a [`TexturizeRequest`]
/// describing the desired texture (text prompt, optional reference
/// image, optional style preset, target resolution, whether to emit
/// PBR maps) and return a GLB with the new texture embedded.
///
/// Implementors should be cheap to clone (typically wrap any expensive
/// state in `Arc` internally) and safe to share across tokio tasks.
#[async_trait]
pub trait Texturizer3dBackend: Send + Sync {
    /// Apply or generate a texture/material for an existing 3D mesh.
    ///
    /// # Input format
    ///
    /// `mesh_glb` is either GLB (`model/gltf-binary`) bytes or OBJ
    /// (`model/obj`) bytes. Backends that only accept one format
    /// should return [`Texturizer3dError::InvalidInput`] for the
    /// other.
    ///
    /// # Output format
    ///
    /// The returned [`TexturizeResult::textured_glb`] is GLB bytes
    /// with the new texture (and PBR material maps if the backend
    /// produces them) embedded. PBR maps that are also returned
    /// out-of-band via [`TexturizeResult::pbr_maps`] are duplicates of
    /// the maps embedded in the GLB — callers may use whichever form
    /// is convenient.
    ///
    /// # Errors
    ///
    /// Returns [`Texturizer3dError::EngineNotAvailable`] when the
    /// backend was built without the required engine feature;
    /// [`Texturizer3dError::InvalidInput`] when `mesh_glb` is not a
    /// supported format or `request` is malformed;
    /// [`Texturizer3dError::Backend`] on inference-time failures; and
    /// [`Texturizer3dError::Unsupported`] when the request asks for a
    /// capability the active backend cannot provide (e.g. PBR maps
    /// from a backend that only emits a flat albedo).
    async fn texturize(
        &self,
        mesh_glb: &[u8],
        request: TexturizeRequest,
    ) -> Result<TexturizeResult, Texturizer3dError>;
}
