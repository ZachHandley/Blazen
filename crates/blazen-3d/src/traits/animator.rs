//! The [`Animator3dBackend`] trait — capability for animating a
//! rigged 3D mesh from a text prompt, motion-capture clip, or driving
//! video.

use async_trait::async_trait;

use crate::errors::Animator3dError;

// Request/result DTOs now live in the `blazen-media-types` leaf crate
// (re-exported here so existing paths are unchanged).
pub use blazen_media_types::{AnimateRequest, AnimateResult};

/// Capability trait for engines that animate a rigged 3D mesh.
///
/// Implementors take a rigged GLB plus an [`AnimateRequest`]
/// describing the desired motion (text prompt, driving video, or BVH
/// motion-capture clip) and return a GLB containing one or more
/// animation tracks.
///
/// Implementors should be cheap to clone (typically wrap any expensive
/// state in `Arc` internally) and safe to share across tokio tasks.
#[async_trait]
pub trait Animator3dBackend: Send + Sync {
    /// Animate a rigged 3D mesh according to a text prompt, motion-
    /// capture data, or driving video.
    ///
    /// # Input format
    ///
    /// `rigged_glb` is GLB (`model/gltf-binary`) bytes containing a
    /// rigged mesh — i.e. the output of a [`crate::Rigger3dBackend`]
    /// run, or an equivalently-prepared asset.
    ///
    /// # Motion source priority
    ///
    /// When multiple inputs are supplied in a single request, the
    /// backend chooses one source — typically in the priority order
    /// `bvh_motion > driving_video > prompt`. Backends document
    /// their own resolution policy.
    ///
    /// # Output format
    ///
    /// The returned [`AnimateResult::animated_glb`] is GLB bytes with
    /// the animation track(s) embedded.
    /// [`AnimateResult::duration_seconds`] and [`AnimateResult::fps`]
    /// report the actual produced timing — backends may clamp the
    /// requested duration / framerate to their supported range.
    ///
    /// # Errors
    ///
    /// Returns [`Animator3dError::EngineNotAvailable`] when the
    /// backend was built without the required engine feature;
    /// [`Animator3dError::InvalidInput`] when `rigged_glb` lacks an
    /// armature or `request` is malformed;
    /// [`Animator3dError::Backend`] on inference-time failures; and
    /// [`Animator3dError::Unsupported`] when the active backend
    /// cannot consume the supplied motion source (e.g. video-driven
    /// motion on a text-only animator).
    async fn animate(
        &self,
        rigged_glb: &[u8],
        request: AnimateRequest,
    ) -> Result<AnimateResult, Animator3dError>;
}
