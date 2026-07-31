//! Typed result types for media generation operations.

use serde::{Deserialize, Serialize};

use crate::media::{Generated3DModel, GeneratedAudio, GeneratedImage, GeneratedVideo, MediaOutput};
use crate::types::{RequestTiming, TokenUsage};

// ---------------------------------------------------------------------------
// Image result
// ---------------------------------------------------------------------------

/// Result of an image generation or upscale operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ImageResult {
    /// The generated or upscaled images.
    pub images: Vec<GeneratedImage>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Number of images returned by this call.
    #[serde(default)]
    pub image_count: u32,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Video result
// ---------------------------------------------------------------------------

/// Result of a video generation operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct VideoResult {
    /// The generated videos.
    pub videos: Vec<GeneratedVideo>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Total duration in seconds across all returned videos.
    #[serde(default)]
    pub video_seconds: f64,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Audio result
// ---------------------------------------------------------------------------

/// Result of an audio generation or TTS operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct AudioResult {
    /// The generated audio clips.
    pub audio: Vec<GeneratedAudio>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Total duration in seconds across all returned audio clips.
    #[serde(default)]
    pub audio_seconds: f64,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// 3D result
// ---------------------------------------------------------------------------

/// Result of a 3D model generation operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ThreeDResult {
    /// The generated 3D models.
    pub models: Vec<Generated3DModel>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// 3D post-processing — texturize / rig / refine / animate result types
// ---------------------------------------------------------------------------

#[cfg(feature = "threed")]
pub use blazen_media_types::{
    AnimateResult, PbrMaps, RefineResult, RefineStats, RigResult, TexturizeResult,
};

// ---------------------------------------------------------------------------
// Transcription result
// ---------------------------------------------------------------------------

/// A single segment within a transcription.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct TranscriptionSegment {
    /// The transcribed text for this segment.
    pub text: String,
    /// Start time in seconds.
    pub start: f64,
    /// End time in seconds.
    pub end: f64,
    /// Speaker label, if diarization was enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Result of a transcription operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct TranscriptionResult {
    /// The full transcribed text.
    pub text: String,
    /// Time-aligned segments, if available.
    pub segments: Vec<TranscriptionSegment>,
    /// Detected or specified language code (e.g. "en", "fr").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Duration in seconds of the input audio that was transcribed.
    #[serde(default)]
    pub audio_seconds: f64,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Voice handle (voice cloning result)
// ---------------------------------------------------------------------------

/// A persisted voice identifier returned by a `VoiceCloning` provider.
///
/// Can be passed as `SpeechRequest.voice` on subsequent TTS calls to use
/// the cloned voice for synthesis.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct VoiceHandle {
    /// Provider-specific voice identifier (e.g. `ElevenLabs` `voice_id`).
    pub id: String,
    /// Human-readable name for the voice.
    pub name: String,
    /// Which provider owns this voice (`"elevenlabs"`, `"zvoice"`, ...).
    pub provider: String,
    /// Optional language code if the voice is language-specific.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Image analysis — segmentation result
// ---------------------------------------------------------------------------

/// A single segmentation mask produced by an [`crate::compute::ImageAnalysis`]
/// provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct SegmentationMask {
    /// The mask media output (typically a single-channel PNG).
    pub media: MediaOutput,
    /// Optional class / object label for this mask (open-vocabulary models).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional confidence score in `[0.0, 1.0]`, if reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

/// Result of an image segmentation operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct SegmentationResult {
    /// The segmentation masks. May be a single combined mask or one mask
    /// per detected object, depending on the provider / request.
    pub masks: Vec<SegmentationMask>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Image analysis — depth result
// ---------------------------------------------------------------------------

/// Result of a depth-estimation operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct DepthResult {
    /// The depth map (typically a grayscale image where intensity encodes
    /// relative depth).
    pub depth_map: MediaOutput,
    /// Minimum depth value in the map's native units, if reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_depth: Option<f32>,
    /// Maximum depth value in the map's native units, if reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<f32>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Image analysis — caption / VQA result
// ---------------------------------------------------------------------------

/// Result of an image captioning or visual-question-answering operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CaptionResult {
    /// The generated caption or answer text.
    pub text: String,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Image analysis — object detection result
// ---------------------------------------------------------------------------

/// An axis-aligned bounding box in absolute pixel coordinates of the source
/// image, in `xyxy` order (top-left `(x1, y1)`, bottom-right `(x2, y2)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct BoundingBox {
    /// Left edge (pixels).
    pub x1: f32,
    /// Top edge (pixels).
    pub y1: f32,
    /// Right edge (pixels).
    pub x2: f32,
    /// Bottom edge (pixels).
    pub y2: f32,
}

impl BoundingBox {
    /// Construct a box from its `xyxy` corners.
    #[must_use]
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Box width in pixels (`x2 - x1`), clamped to be non-negative.
    #[must_use]
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    /// Box height in pixels (`y2 - y1`), clamped to be non-negative.
    #[must_use]
    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }
}

/// A single detected object: a class label, a confidence score, and a box.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct DetectedObject {
    /// The class label this detection was matched against (open-vocabulary
    /// models echo back the query string).
    pub label: String,
    /// Confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// The detected bounding box in absolute pixel `xyxy` coordinates.
    pub bbox: BoundingBox,
}

/// Result of an object-detection operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct DetectionResult {
    /// The detected objects, conventionally highest-scoring first.
    pub objects: Vec<DetectedObject>,
    /// Request timing breakdown.
    pub timing: RequestTiming,
    /// Cost in USD, if reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Token usage statistics, if reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// Arbitrary provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Multi-view 3D reconstruction result
// ---------------------------------------------------------------------------

/// Result of a multi-view 3D reconstruction operation (MASt3R-class).
///
/// Always carries a `mesh`; the dense `point_cloud` and per-view `cameras`
/// are provider-dependent. `cameras`, when present, is a structured JSON
/// array of per-view poses (intrinsics + extrinsics) — kept as JSON so the
/// public abstraction doesn't pin a specific camera-model representation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ReconstructionResult {
    /// The reconstructed mesh (e.g. a GLB/OBJ/PLY output).
    pub mesh: MediaOutput,
    /// Optional dense point cloud (e.g. a PLY output), if the provider
    /// produces one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_cloud: Option<MediaOutput>,
    /// Optional per-view camera poses as structured JSON (intrinsics +
    /// extrinsics), if the provider recovers them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cameras: Option<serde_json::Value>,
    /// MIME type of the primary `mesh` output (e.g. `"model/gltf-binary"`).
    pub mime_type: String,
}

// ---------------------------------------------------------------------------
// Texture generation result (mesh → PBR texture set)
// ---------------------------------------------------------------------------

/// Result of a mesh-texturing operation: a physically-based material set.
///
/// Always carries an `albedo` (base-color) map; the `normal`, `roughness`, and
/// `metallic` maps plus the re-exported `textured_glb` are provider-dependent.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct TextureResult {
    /// The base-color (albedo) map.
    pub albedo: MediaOutput,
    /// Optional tangent-space normal map, if the provider produces one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normal: Option<MediaOutput>,
    /// Optional roughness map, if the provider produces one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<MediaOutput>,
    /// Optional metallic map, if the provider produces one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metallic: Option<MediaOutput>,
    /// Optional re-exported mesh with the texture set applied (e.g. a GLB).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub textured_glb: Option<MediaOutput>,
    /// MIME type of the `albedo` map (e.g. `"image/png"`).
    pub mime_type: String,
}

// ---------------------------------------------------------------------------
// Embedding result (image / text / audio → vector)
// ---------------------------------------------------------------------------

/// Result of an embedding operation: a single dense vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct EmbeddingResult {
    /// The embedding vector.
    pub embedding: Vec<f32>,
    /// Dimensionality of the embedding (`embedding.len()`).
    pub dims: usize,
    /// The model that produced the embedding.
    pub model: String,
}

// ---------------------------------------------------------------------------
// Text-to-CAD result
// ---------------------------------------------------------------------------

/// Result of a text-to-CAD operation (BlenderLLM-class).
///
/// Carries both the generated `model` mesh (typically a GLB) **and** the
/// `script` source the backend produced and executed to create it (e.g. the
/// Blender `bpy` program). Surfacing the script keeps the generation auditable
/// and lets callers re-run / tweak it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CadResult {
    /// The generated 3D model (e.g. a GLB mesh output).
    pub model: MediaOutput,
    /// The CAD script the backend generated and executed (e.g. the Blender
    /// `bpy` source).
    pub script: String,
    /// MIME type of the primary `model` output (e.g. `"model/gltf-binary"`).
    pub mime_type: String,
}

// ---------------------------------------------------------------------------
// Retopology result
// ---------------------------------------------------------------------------

/// Result of a retopology operation (`QuadriFlow` / `QuadGPT` / Quad-Remesher-class).
///
/// Carries the rebuilt quad-dominant `mesh`; `quad_count` and `tri_count`
/// summarise the output topology when the backend reports them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct RetopologyResult {
    /// The retopologized, quad-dominant mesh (e.g. a GLB/OBJ output).
    pub mesh: MediaOutput,
    /// Number of quad faces in the output mesh, if reported by the backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quad_count: Option<u32>,
    /// Number of triangle faces in the output mesh, if reported by the backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tri_count: Option<u32>,
    /// MIME type of the primary `mesh` output (e.g. `"model/gltf-binary"`).
    pub mime_type: String,
}

// ---------------------------------------------------------------------------
// CAD reconstruction result
// ---------------------------------------------------------------------------

/// Result of a CAD-reconstruction operation (`CAD-Recode`-class).
///
/// Carries both the reconstructed parametric `model` (e.g. a GLB or STEP
/// output) **and** the `script` source the backend produced to construct it
/// (e.g. a `CadQuery` Python program). Surfacing the script keeps the
/// reconstruction editable/auditable, mirroring [`CadResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CadReconstructionResult {
    /// The reconstructed parametric model (e.g. a GLB or STEP output).
    pub model: MediaOutput,
    /// The CAD program the backend generated to construct the model (e.g. a
    /// `CadQuery` Python script).
    pub script: String,
    /// MIME type of the primary `model` output (e.g. `"model/gltf-binary"` or
    /// `"model/step"`).
    pub mime_type: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_timing() -> RequestTiming {
        RequestTiming {
            queue_ms: None,
            execution_ms: None,
            total_ms: None,
        }
    }

    #[test]
    fn image_result_usage_roundtrip() {
        let result = ImageResult {
            images: Vec::new(),
            timing: empty_timing(),
            cost: None,
            usage: Some(TokenUsage {
                prompt_tokens: 10,
                ..Default::default()
            }),
            image_count: 3,
            metadata: serde_json::Value::Null,
        };
        let json = serde_json::to_string(&result).expect("serialize ImageResult");
        let decoded: ImageResult = serde_json::from_str(&json).expect("deserialize ImageResult");
        assert_eq!(decoded.image_count, 3);
        let usage = decoded.usage.expect("usage preserved");
        assert_eq!(usage.prompt_tokens, 10);
    }

    #[test]
    fn audio_result_audio_seconds_roundtrip() {
        let result = AudioResult {
            audio: Vec::new(),
            timing: empty_timing(),
            cost: None,
            usage: Some(TokenUsage {
                prompt_tokens: 5,
                ..Default::default()
            }),
            audio_seconds: 12.5,
            metadata: serde_json::Value::Null,
        };
        let json = serde_json::to_string(&result).expect("serialize AudioResult");
        let decoded: AudioResult = serde_json::from_str(&json).expect("deserialize AudioResult");
        assert!((decoded.audio_seconds - 12.5).abs() < f64::EPSILON);
        let usage = decoded.usage.expect("usage preserved");
        assert_eq!(usage.prompt_tokens, 5);
    }

    #[test]
    fn video_result_video_seconds_roundtrip() {
        let result = VideoResult {
            videos: Vec::new(),
            timing: empty_timing(),
            cost: None,
            usage: Some(TokenUsage {
                prompt_tokens: 7,
                ..Default::default()
            }),
            video_seconds: 30.0,
            metadata: serde_json::Value::Null,
        };
        let json = serde_json::to_string(&result).expect("serialize VideoResult");
        let decoded: VideoResult = serde_json::from_str(&json).expect("deserialize VideoResult");
        assert!((decoded.video_seconds - 30.0).abs() < f64::EPSILON);
        let usage = decoded.usage.expect("usage preserved");
        assert_eq!(usage.prompt_tokens, 7);
    }

    #[test]
    fn threed_result_usage_roundtrip() {
        let result = ThreeDResult {
            models: Vec::new(),
            timing: empty_timing(),
            cost: None,
            usage: Some(TokenUsage {
                prompt_tokens: 42,
                ..Default::default()
            }),
            metadata: serde_json::Value::Null,
        };
        let json = serde_json::to_string(&result).expect("serialize ThreeDResult");
        let decoded: ThreeDResult = serde_json::from_str(&json).expect("deserialize ThreeDResult");
        let usage = decoded.usage.expect("usage preserved");
        assert_eq!(usage.prompt_tokens, 42);
    }

    #[test]
    fn transcription_result_audio_seconds_roundtrip() {
        let result = TranscriptionResult {
            text: String::new(),
            segments: Vec::new(),
            language: None,
            timing: empty_timing(),
            cost: None,
            usage: Some(TokenUsage {
                prompt_tokens: 99,
                ..Default::default()
            }),
            audio_seconds: 8.25,
            metadata: serde_json::Value::Null,
        };
        let json = serde_json::to_string(&result).expect("serialize TranscriptionResult");
        let decoded: TranscriptionResult =
            serde_json::from_str(&json).expect("deserialize TranscriptionResult");
        assert!((decoded.audio_seconds - 8.25).abs() < f64::EPSILON);
        let usage = decoded.usage.expect("usage preserved");
        assert_eq!(usage.prompt_tokens, 99);
    }

    #[test]
    fn usage_omitted_when_none() {
        let result = ImageResult {
            images: Vec::new(),
            timing: empty_timing(),
            cost: None,
            usage: None,
            image_count: 0,
            metadata: serde_json::Value::Null,
        };
        let value: serde_json::Value =
            serde_json::to_value(&result).expect("serialize ImageResult");
        let object = value.as_object().expect("object");
        assert!(
            !object.contains_key("usage"),
            "usage key should be omitted when None"
        );
    }
}
