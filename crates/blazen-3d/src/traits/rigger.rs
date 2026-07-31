//! The [`Rigger3dBackend`] trait — capability for auto-rigging a 3D
//! mesh (skeletal armature + skin weights).

use async_trait::async_trait;

use crate::errors::Rigger3dError;

// Request/result DTOs now live in the `blazen-media-types` leaf crate
// (re-exported here so existing paths are unchanged).
pub use blazen_media_types::{RigRequest, RigResult};

/// Capability trait for engines that auto-rig a 3D mesh by placing a
/// skeletal armature and optionally painting skin weights.
///
/// Implementors should be cheap to clone (typically wrap any expensive
/// state in `Arc` internally) and safe to share across tokio tasks.
#[async_trait]
pub trait Rigger3dBackend: Send + Sync {
    /// Auto-rig a 3D mesh, producing a GLB with skeletal armature and
    /// skin weights embedded.
    ///
    /// # Input format
    ///
    /// `mesh_glb` is GLB (`model/gltf-binary`) bytes containing a
    /// single mesh. The mesh should be roughly in its rest pose; some
    /// backends accept a [`RigRequest::pose_hint`] to indicate
    /// whether the mesh is in T-pose, A-pose, or a backend-specific
    /// custom pose.
    ///
    /// # Output format
    ///
    /// The returned [`RigResult::rigged_glb`] is GLB bytes with the
    /// armature attached and (when [`RigRequest::skin`] is `true`)
    /// vertex skin weights embedded.
    ///
    /// # Errors
    ///
    /// Returns [`Rigger3dError::EngineNotAvailable`] when the backend
    /// was built without the required engine feature;
    /// [`Rigger3dError::InvalidInput`] when `mesh_glb` is malformed or
    /// `request.template` is not recognised;
    /// [`Rigger3dError::Backend`] on inference-time failures; and
    /// [`Rigger3dError::Unsupported`] when the active backend cannot
    /// satisfy the requested template (e.g. a humanoid-only rigger
    /// asked to produce a quadruped armature).
    async fn rig(&self, mesh_glb: &[u8], request: RigRequest) -> Result<RigResult, Rigger3dError>;
}
