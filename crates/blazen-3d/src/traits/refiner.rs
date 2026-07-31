//! The [`Refiner3dBackend`] trait — capability for mesh-cleanup
//! passes (decimation, hole-filling, UV unwrapping, retopology,
//! smoothing).

use async_trait::async_trait;

use crate::errors::Refiner3dError;

// Request/result DTOs now live in the `blazen-media-types` leaf crate
// (re-exported here so existing paths are unchanged).
pub use blazen_media_types::{RefineRequest, RefineResult, RefineStats};

/// Capability trait for engines that refine a 3D mesh: decimate, fill
/// holes (poisson reconstruction), unwrap UVs, retopologize, smooth.
///
/// The exact passes applied to a single call depend on the request
/// flags — a refiner is not required to perform every operation, and
/// backends may short-circuit no-op passes.
///
/// Implementors should be cheap to clone (typically wrap any expensive
/// state in `Arc` internally) and safe to share across tokio tasks.
#[async_trait]
pub trait Refiner3dBackend: Send + Sync {
    /// Refine a 3D mesh: decimate, fill holes (poisson
    /// reconstruction), unwrap UVs, retopologize, smooth. The exact
    /// passes applied depend on the request flags.
    ///
    /// # Input format
    ///
    /// `mesh_glb` is GLB (`model/gltf-binary`) bytes.
    ///
    /// # Output format
    ///
    /// The returned [`RefineResult::refined_glb`] is GLB bytes with
    /// the requested passes applied.
    /// [`RefineResult::stats`] reports the before/after triangle
    /// counts and (when UV unwrapping ran) the produced chart count.
    ///
    /// # Errors
    ///
    /// Returns [`Refiner3dError::EngineNotAvailable`] when the backend
    /// was built without the required engine feature;
    /// [`Refiner3dError::InvalidInput`] when `mesh_glb` is malformed;
    /// [`Refiner3dError::Backend`] on processing-time failures; and
    /// [`Refiner3dError::Unsupported`] when the active backend cannot
    /// perform one of the requested passes (e.g. retopology on a
    /// decimation-only refiner).
    async fn refine(
        &self,
        mesh_glb: &[u8],
        request: RefineRequest,
    ) -> Result<RefineResult, Refiner3dError>;
}
