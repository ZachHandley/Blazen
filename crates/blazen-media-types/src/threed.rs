//! 3D-pipeline DTOs: texturize / rig / refine / animate request + result
//! types, plus the four parallel stage error enums.
//!
//! These are the canonical definitions; `blazen-3d` re-exports them
//! (`pub use blazen_media_types::…`) alongside the capability traits that
//! consume them (`Texturizer3dBackend`, `Rigger3dBackend`,
//! `Refiner3dBackend`, `Animator3dBackend`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Texturizer
// ---------------------------------------------------------------------------

/// Request parameters for a texturize call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexturizeRequest {
    /// Text-guided texture prompt (e.g. "weathered bronze, dark
    /// patina"). Backends that only support image-guided texturing
    /// should return `Texturizer3dError::Unsupported` when this is
    /// set without a reference image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Image-guided reference (PNG or JPEG bytes). Backends use this
    /// as a style/appearance anchor for the produced texture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_image: Option<Vec<u8>>,
    /// Backend-specific style preset (e.g. "stylized", "realistic",
    /// "anime"). Free-form string — backends document their own
    /// vocabulary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    /// Target texture resolution in pixels (square; e.g. `1024`,
    /// `2048`). Backends may clamp or quantize to the nearest
    /// supported size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
    /// `true` to request a full PBR material bundle (albedo, normal,
    /// roughness, metallic). When `false`, the backend may emit only
    /// an albedo / diffuse texture.
    pub pbr: bool,
}

/// Result of a successful texturize call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexturizeResult {
    /// GLB bytes with the new texture (and PBR material maps if any)
    /// embedded.
    pub textured_glb: Vec<u8>,
    /// MIME type of [`Self::textured_glb`]; always
    /// `"model/gltf-binary"` for GLB output.
    pub mime_type: String,
    /// Optional out-of-band PBR map bundle. When present, these maps
    /// are duplicates of the maps embedded in [`Self::textured_glb`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbr_maps: Option<PbrMaps>,
}

/// Bundle of PBR (physically-based rendering) material maps that
/// accompany a textured mesh.
///
/// `albedo_png` is always populated; the other channels are
/// optional and depend on what the backend produces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbrMaps {
    /// Base-color / diffuse texture as PNG bytes. Always present.
    pub albedo_png: Vec<u8>,
    /// Tangent-space normal map as PNG bytes, if produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_png: Option<Vec<u8>>,
    /// Linear roughness map as PNG bytes (`0` = smooth, `255` =
    /// rough), if produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_png: Option<Vec<u8>>,
    /// Linear metallic map as PNG bytes (`0` = dielectric, `255` =
    /// metallic), if produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_png: Option<Vec<u8>>,
}

// ---------------------------------------------------------------------------
// Rigger
// ---------------------------------------------------------------------------

/// Request parameters for a rig call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigRequest {
    /// Target rig template (e.g. `"humanoid"`, `"quadruped"`,
    /// `"auto"`). Free-form string — backends document their own
    /// vocabulary; `"auto"` typically lets the backend infer the
    /// topology from the mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    /// `true` to apply skin-weight painting after armature placement.
    /// When `false`, the returned GLB carries the armature only and
    /// callers are expected to paint weights themselves (or with a
    /// separate tool).
    pub skin: bool,
    /// Optional pose hint. Either a well-known string (`"t-pose"`,
    /// `"a-pose"`) or a JSON-encoded blob of custom keypoints — the
    /// exact schema is backend-specific.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_hint: Option<String>,
}

/// Result of a successful rig call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigResult {
    /// GLB bytes with the new armature (and skin weights, if
    /// requested) embedded.
    pub rigged_glb: Vec<u8>,
    /// MIME type of [`Self::rigged_glb`]; always
    /// `"model/gltf-binary"` for GLB output.
    pub mime_type: String,
    /// Names of bones in the produced armature, in depth-first
    /// traversal order from the root bone.
    pub bone_names: Vec<String>,
}

// ---------------------------------------------------------------------------
// Refiner
// ---------------------------------------------------------------------------

/// Request parameters for a refine call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineRequest {
    /// If `Some`, decimate the mesh towards this target triangle
    /// count. Backends may interpret the target as a soft hint rather
    /// than a hard limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decimate_target_tris: Option<u32>,
    /// `true` to fill holes in the mesh (typically via screened
    /// poisson reconstruction).
    pub fill_holes: bool,
    /// `true` to compute a new UV unwrap for the mesh, replacing any
    /// existing UV channel.
    pub unwrap_uvs: bool,
    /// `true` to retopologize the mesh (rebuild the polygon layout
    /// for animation-friendly edge flow). Typically slower than the
    /// other passes.
    pub retopologize: bool,
    /// Optional Laplacian / Taubin smoothing iteration count. `None`
    /// or `Some(0)` skips smoothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth_iterations: Option<u32>,
}

/// Result of a successful refine call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineResult {
    /// GLB bytes with the requested refinement passes applied.
    pub refined_glb: Vec<u8>,
    /// MIME type of [`Self::refined_glb`]; always
    /// `"model/gltf-binary"` for GLB output.
    pub mime_type: String,
    /// Before/after statistics for the refinement run.
    pub stats: RefineStats,
}

/// Summary statistics emitted by a refine call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineStats {
    /// Triangle count of the input mesh.
    pub input_tri_count: u32,
    /// Triangle count of the output (refined) mesh.
    pub output_tri_count: u32,
    /// When [`RefineRequest::unwrap_uvs`] was set, the number of UV
    /// charts the unwrap produced. `None` when UV unwrapping did not
    /// run for this call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv_chart_count: Option<u32>,
}

// ---------------------------------------------------------------------------
// Animator
// ---------------------------------------------------------------------------

/// Request parameters for an animate call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimateRequest {
    /// Text-guided motion prompt (e.g. "walks forward and waves").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Driving video as MP4 bytes. Backends use this for video-driven
    /// motion transfer (the produced animation mirrors the motion of
    /// the subject in the video).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driving_video: Option<Vec<u8>>,
    /// BVH motion-capture clip as raw bytes. When present, the
    /// backend retargets the BVH skeleton onto the rigged mesh's
    /// armature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bvh_motion: Option<Vec<u8>>,
    /// Requested animation duration in seconds. Backends may clamp to
    /// their supported range; the actually-produced duration is
    /// reported in [`AnimateResult::duration_seconds`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f32>,
    /// Requested animation framerate in frames per second. Backends
    /// may clamp or round; the actually-produced framerate is
    /// reported in [`AnimateResult::fps`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<u32>,
    /// `true` to mark the produced animation as a seamless loop.
    /// Backends that cannot guarantee a seamless loop should still
    /// honour the flag at the GLB metadata level.
    pub loop_animation: bool,
}

/// Result of a successful animate call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimateResult {
    /// GLB bytes with the animation track(s) embedded.
    pub animated_glb: Vec<u8>,
    /// MIME type of [`Self::animated_glb`]; always
    /// `"model/gltf-binary"` for GLB output.
    pub mime_type: String,
    /// Actual produced duration in seconds (may differ from the
    /// requested duration if the backend clamped).
    pub duration_seconds: f32,
    /// Actual produced framerate in frames per second (may differ
    /// from the requested framerate if the backend clamped).
    pub fps: u32,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------
//
// Each capability trait gets its own parallel error enum with the same
// variant set, so a backend that implements multiple stages can map
// engine-specific failures into the stage's error type consistently.

/// Errors returned by texturizer backend implementations.
#[derive(Debug, Error)]
pub enum Texturizer3dError {
    /// An I/O failure while reading a mesh file, reference image, or
    /// model file.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// The selected backend is not available in this build (e.g. the
    /// `compat-proxy` feature is disabled but the caller requested
    /// the HTTP-proxy backend).
    #[error("texturizer engine not available: {0}")]
    EngineNotAvailable(String),

    /// The caller-supplied input was malformed — invalid mesh bytes,
    /// unsupported container format, malformed request fields, etc.
    #[error("invalid texturize input: {0}")]
    InvalidInput(String),

    /// The backend reported a runtime failure (HTTP error, inference
    /// error, etc.).
    #[error("texturize backend error: {0}")]
    Backend(String),

    /// The capability requested is not supported by the active
    /// backend (e.g. PBR maps from an albedo-only texturizer).
    #[error("texturize capability not supported: {0}")]
    Unsupported(String),
}

/// Errors returned by rigger backend implementations.
#[derive(Debug, Error)]
pub enum Rigger3dError {
    /// An I/O failure while reading a mesh file or model file.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// The selected backend is not available in this build.
    #[error("rigger engine not available: {0}")]
    EngineNotAvailable(String),

    /// The caller-supplied input was malformed — invalid mesh bytes,
    /// unrecognised rig template, etc.
    #[error("invalid rig input: {0}")]
    InvalidInput(String),

    /// The backend reported a runtime failure.
    #[error("rig backend error: {0}")]
    Backend(String),

    /// The capability requested is not supported by the active
    /// backend (e.g. quadruped template on a humanoid-only rigger).
    #[error("rig capability not supported: {0}")]
    Unsupported(String),
}

/// Errors returned by refiner backend implementations.
#[derive(Debug, Error)]
pub enum Refiner3dError {
    /// An I/O failure while reading a mesh file or model file.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// The selected backend is not available in this build.
    #[error("refiner engine not available: {0}")]
    EngineNotAvailable(String),

    /// The caller-supplied input was malformed — invalid mesh bytes,
    /// malformed request fields, etc.
    #[error("invalid refine input: {0}")]
    InvalidInput(String),

    /// The backend reported a runtime failure.
    #[error("refine backend error: {0}")]
    Backend(String),

    /// The capability requested is not supported by the active
    /// backend (e.g. retopology on a decimation-only refiner).
    #[error("refine capability not supported: {0}")]
    Unsupported(String),
}

/// Errors returned by animator backend implementations.
#[derive(Debug, Error)]
pub enum Animator3dError {
    /// An I/O failure while reading a rigged mesh, driving video,
    /// BVH clip, or model file.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// The selected backend is not available in this build.
    #[error("animator engine not available: {0}")]
    EngineNotAvailable(String),

    /// The caller-supplied input was malformed — unrigged mesh,
    /// invalid video/BVH bytes, conflicting request fields, etc.
    #[error("invalid animate input: {0}")]
    InvalidInput(String),

    /// The backend reported a runtime failure.
    #[error("animate backend error: {0}")]
    Backend(String),

    /// The capability requested is not supported by the active
    /// backend (e.g. video-driven motion on a text-only animator).
    #[error("animate capability not supported: {0}")]
    Unsupported(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texturize_request_omits_empty_optionals() {
        let req = TexturizeRequest {
            prompt: None,
            reference_image: None,
            style: None,
            resolution: None,
            pbr: true,
        };
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(!json.contains("prompt"));
        assert!(!json.contains("reference_image"));
        assert!(!json.contains("style"));
        assert!(!json.contains("resolution"));
        assert!(json.contains("\"pbr\":true"));
    }

    #[test]
    fn pbr_maps_roundtrip() {
        let maps = PbrMaps {
            albedo_png: vec![1, 2, 3],
            normal_png: Some(vec![4, 5]),
            roughness_png: None,
            metallic_png: None,
        };
        let json = serde_json::to_string(&maps).expect("serialize");
        let back: PbrMaps = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.albedo_png, vec![1, 2, 3]);
        assert_eq!(back.normal_png, Some(vec![4, 5]));
        assert!(back.roughness_png.is_none());
        assert!(back.metallic_png.is_none());
    }

    #[test]
    fn rig_request_omits_empty_optionals() {
        let req = RigRequest {
            template: None,
            skin: true,
            pose_hint: None,
        };
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(!json.contains("template"));
        assert!(!json.contains("pose_hint"));
        assert!(json.contains("\"skin\":true"));
    }

    #[test]
    fn rig_result_roundtrip() {
        let result = RigResult {
            rigged_glb: vec![1, 2, 3],
            mime_type: "model/gltf-binary".into(),
            bone_names: vec!["root".into(), "spine".into(), "head".into()],
        };
        let json = serde_json::to_string(&result).expect("serialize");
        let back: RigResult = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.bone_names.len(), 3);
        assert_eq!(back.bone_names[0], "root");
    }

    #[test]
    fn refine_request_omits_empty_optionals() {
        let req = RefineRequest {
            decimate_target_tris: None,
            fill_holes: true,
            unwrap_uvs: false,
            retopologize: false,
            smooth_iterations: None,
        };
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(!json.contains("decimate_target_tris"));
        assert!(!json.contains("smooth_iterations"));
        assert!(json.contains("\"fill_holes\":true"));
    }

    #[test]
    fn refine_stats_roundtrip() {
        let stats = RefineStats {
            input_tri_count: 100_000,
            output_tri_count: 10_000,
            uv_chart_count: Some(8),
        };
        let json = serde_json::to_string(&stats).expect("serialize");
        let back: RefineStats = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.input_tri_count, 100_000);
        assert_eq!(back.output_tri_count, 10_000);
        assert_eq!(back.uv_chart_count, Some(8));
    }

    #[test]
    fn animate_request_omits_empty_optionals() {
        let req = AnimateRequest {
            prompt: Some("walks".into()),
            driving_video: None,
            bvh_motion: None,
            duration_seconds: None,
            fps: None,
            loop_animation: false,
        };
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(json.contains("prompt"));
        assert!(!json.contains("driving_video"));
        assert!(!json.contains("bvh_motion"));
        assert!(!json.contains("duration_seconds"));
        assert!(!json.contains("fps"));
        assert!(json.contains("\"loop_animation\":false"));
    }

    #[test]
    fn animate_result_roundtrip() {
        let result = AnimateResult {
            animated_glb: vec![9, 9, 9],
            mime_type: "model/gltf-binary".into(),
            duration_seconds: 3.5,
            fps: 30,
        };
        let json = serde_json::to_string(&result).expect("serialize");
        let back: AnimateResult = serde_json::from_str(&json).expect("deserialize");
        assert!((back.duration_seconds - 3.5).abs() < f32::EPSILON);
        assert_eq!(back.fps, 30);
    }
}
