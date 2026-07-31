//! Typed request types for media generation operations.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::types::MediaSource;

// ---------------------------------------------------------------------------
// Image
// ---------------------------------------------------------------------------

/// Request to generate images from a text prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ImageRequest {
    /// The text prompt describing the desired image.
    pub prompt: String,
    /// Negative prompt (things to avoid in the image).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Desired image width in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Desired image height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Number of images to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_images: Option<u32>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl ImageRequest {
    /// Create a new image request with the given prompt.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            width: None,
            height: None,
            num_images: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the image dimensions.
    #[must_use]
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Set the number of images to generate.
    #[must_use]
    pub fn with_count(mut self, count: u32) -> Self {
        self.num_images = Some(count);
        self
    }

    /// Set a negative prompt.
    #[must_use]
    pub fn with_negative_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.negative_prompt = Some(prompt.into());
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Upscale
// ---------------------------------------------------------------------------

/// Request to upscale an image.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct UpscaleRequest {
    /// URL of the image to upscale.
    pub image_url: String,
    /// Scale factor (e.g., 2.0 for 2x, 4.0 for 4x).
    pub scale: f32,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl UpscaleRequest {
    /// Create a new upscale request.
    #[must_use]
    pub fn new(image_url: impl Into<String>, scale: f32) -> Self {
        Self {
            image_url: image_url.into(),
            scale,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Image editing (img2img / inpaint / outpaint / instruct / controlnet / variations)
// ---------------------------------------------------------------------------

/// The kind of image-edit operation to perform on a source image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[serde(rename_all = "snake_case")]
pub enum ImageEditType {
    /// Image-to-image: re-render the source image guided by the prompt and
    /// a `strength` denoising factor.
    Img2Img,
    /// Inpaint the masked region of the source image with new content.
    Inpaint,
    /// Outpaint (extend) the source image beyond its current bounds.
    Outpaint,
    /// Instruction-driven edit (e.g. "make the sky purple").
    InstructEdit,
    /// `ControlNet`-guided edit (pose / depth / edge conditioning).
    ControlNet,
    /// Generate variations of the source image.
    Variations,
}

/// Request to edit an existing image (img2img, inpaint, outpaint, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ImageEditRequest {
    /// URL of the source image to edit.
    pub source_image_url: String,
    /// Text prompt describing the desired edit.
    pub prompt: String,
    /// Negative prompt (things to avoid in the edit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// The kind of edit operation to perform.
    pub operation_type: ImageEditType,
    /// URL of the mask image (white = edit, black = keep) for
    /// inpaint/outpaint operations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_url: Option<String>,
    /// Denoising strength for img2img (0.0 = keep source, 1.0 = ignore source).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength: Option<f32>,
    /// Desired output width in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Desired output height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Number of images to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_images: Option<u32>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl ImageEditRequest {
    /// Create a new image-edit request for the given source image, prompt,
    /// and operation type.
    #[must_use]
    pub fn new(
        source_image_url: impl Into<String>,
        prompt: impl Into<String>,
        operation_type: ImageEditType,
    ) -> Self {
        Self {
            source_image_url: source_image_url.into(),
            prompt: prompt.into(),
            negative_prompt: None,
            operation_type,
            mask_url: None,
            strength: None,
            width: None,
            height: None,
            num_images: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the mask URL (for inpaint/outpaint).
    #[must_use]
    pub fn with_mask(mut self, mask_url: impl Into<String>) -> Self {
        self.mask_url = Some(mask_url.into());
        self
    }

    /// Set the denoising strength (for img2img).
    #[must_use]
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = Some(strength);
        self
    }

    /// Set the output dimensions.
    #[must_use]
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Set the number of images to generate.
    #[must_use]
    pub fn with_count(mut self, count: u32) -> Self {
        self.num_images = Some(count);
        self
    }

    /// Set a negative prompt.
    #[must_use]
    pub fn with_negative_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.negative_prompt = Some(prompt.into());
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Video
// ---------------------------------------------------------------------------

/// Request to generate a video.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct VideoRequest {
    /// Text prompt describing the desired video.
    pub prompt: String,
    /// Source image URL for image-to-video generation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_url: Option<String>,
    /// Desired duration in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f32>,
    /// Negative prompt (things to avoid).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Desired video width in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Desired video height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Playback frames-per-second for the generated clip. When unset the provider
    /// uses the model's default fps; when set it is clamped to a sane range
    /// (`[1, 240]`) and drives the encoded frame delay + the reported duration.
    /// A provider that ignores fps simply doesn't read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<f32>,
    /// Optional camera-control trajectory for camera-controllable video models
    /// (e.g. a sequence of per-frame Plücker poses or a named camera path).
    ///
    /// Kept as free-form JSON so the public abstraction doesn't pin a specific
    /// camera-model representation; a provider that doesn't support camera
    /// control simply ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<serde_json::Value>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl VideoRequest {
    /// Create a new text-to-video request.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            image_url: None,
            duration_seconds: None,
            negative_prompt: None,
            width: None,
            height: None,
            model: None,
            fps: None,
            camera: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Create an image-to-video request.
    #[must_use]
    pub fn for_image(image_url: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            image_url: Some(image_url.into()),
            duration_seconds: None,
            negative_prompt: None,
            width: None,
            height: None,
            model: None,
            fps: None,
            camera: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the desired duration.
    #[must_use]
    pub fn with_duration(mut self, seconds: f32) -> Self {
        self.duration_seconds = Some(seconds);
        self
    }

    /// Set the playback frames-per-second for the generated clip.
    #[must_use]
    pub fn with_fps(mut self, fps: f32) -> Self {
        self.fps = Some(fps);
        self
    }

    /// Set the video dimensions.
    #[must_use]
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set the camera-control trajectory (camera-controllable video models).
    #[must_use]
    pub fn with_camera(mut self, camera: serde_json::Value) -> Self {
        self.camera = Some(camera);
        self
    }
}

// ---------------------------------------------------------------------------
// Video editing (VACE-style: reference / control / inpaint / outpaint / extend)
// ---------------------------------------------------------------------------

/// The kind of video-edit task VACE-style models perform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[serde(rename_all = "snake_case")]
pub enum VideoEditType {
    /// Reference-image(s) → video (R2V).
    Reference,
    /// Control video (depth/pose/scribble/flow) → video (V2V).
    Control,
    /// Masked inpaint.
    Inpaint,
    /// Masked outpaint / canvas expand.
    Outpaint,
    /// Temporal extension.
    Extend,
}

/// Request to edit/condition a video (VACE-style: reference / control / inpaint /
/// outpaint / extend). Returns a [`crate::compute::results::VideoResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct VideoEditRequest {
    /// Task discriminator: "reference" | "control" | "inpaint" | "outpaint" | "extend".
    pub task: String,
    /// Text prompt guiding the generation.
    pub prompt: String,
    /// Negative prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Reference image URLs (R2V conditioning; may be empty).
    #[serde(default)]
    pub reference_image_urls: Vec<String>,
    /// Control/source video URL (V2V conditioning: depth/pose/scribble/flow/source frames).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_video_url: Option<String>,
    /// Mask video/image URL (white = generate, black = preserve) for inpaint/outpaint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_url: Option<String>,
    /// Output width in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Output height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Number of frames.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
    /// Denoising steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Classifier-free-guidance scale.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f32>,
    /// RNG seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Extra provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl VideoEditRequest {
    /// Create a new video-edit request for the given task and prompt.
    ///
    /// `task` is the string discriminator (`"reference"` | `"control"` |
    /// `"inpaint"` | `"outpaint"` | `"extend"`); the remaining fields default.
    #[must_use]
    pub fn new(task: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            task: task.into(),
            prompt: prompt.into(),
            negative_prompt: None,
            reference_image_urls: Vec::new(),
            control_video_url: None,
            mask_url: None,
            width: None,
            height: None,
            frames: None,
            steps: None,
            guidance: None,
            seed: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

// ---------------------------------------------------------------------------
// Speech (TTS)
// ---------------------------------------------------------------------------

/// Request to generate speech from text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct SpeechRequest {
    /// The text to synthesize into speech.
    pub text: String,
    /// Voice identifier (provider-specific).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// URL to a reference voice sample for voice cloning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice_url: Option<String>,
    /// Language code (e.g. "en", "fr", "ja").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Speech speed multiplier (1.0 = normal).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl SpeechRequest {
    /// Create a new TTS request.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            voice_url: None,
            language: None,
            speed: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the voice identifier.
    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    /// Set a reference voice URL for voice cloning.
    #[must_use]
    pub fn with_voice_url(mut self, url: impl Into<String>) -> Self {
        self.voice_url = Some(url.into());
        self
    }

    /// Set the language code.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Set the speech speed multiplier.
    #[must_use]
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Voice cloning
// ---------------------------------------------------------------------------

/// Request to clone a voice from one or more reference audio clips.
///
/// Not implemented by any Blazen-shipped provider. Intended to be used
/// by user-defined providers (via `CustomProvider`) that wrap services
/// like `ElevenLabs` or `zvoice`'s voice-clone endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct VoiceCloneRequest {
    /// Human-readable name for the new voice.
    pub name: String,
    /// URLs of reference audio clips. At least one required. Data URIs
    /// (`data:audio/wav;base64,...`) are acceptable if the target provider
    /// supports them; otherwise use the freeform `parameters` field to
    /// pass base64 blobs.
    pub reference_urls: Vec<String>,
    /// Optional language hint for the cloned voice.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional description of the voice being cloned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Provider-specific knobs (e.g. `ElevenLabs` stability/similarity).
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl VoiceCloneRequest {
    /// Create a new voice clone request with at least one reference URL.
    #[must_use]
    pub fn new(name: impl Into<String>, reference_urls: Vec<String>) -> Self {
        Self {
            name: name.into(),
            reference_urls,
            language: None,
            description: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the language hint.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Set the description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Music / SFX
// ---------------------------------------------------------------------------

/// Request to generate music or sound effects.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct MusicRequest {
    /// Text prompt describing the desired audio.
    pub prompt: String,
    /// Desired duration in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f32>,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl MusicRequest {
    /// Create a new music/SFX generation request.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            duration_seconds: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the desired duration.
    #[must_use]
    pub fn with_duration(mut self, seconds: f32) -> Self {
        self.duration_seconds = Some(seconds);
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Transcription
// ---------------------------------------------------------------------------

/// Request to transcribe audio to text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct TranscriptionRequest {
    /// URL of the audio file to transcribe.
    pub audio_url: String,
    /// Alternative to `audio_url` for local file sources. When set,
    /// this takes precedence over `audio_url`. Used by local backends
    /// (whisper.cpp, etc.) that read audio directly from disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_source: Option<MediaSource>,
    /// Language hint (e.g. "en", "fr").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Whether to perform speaker diarization.
    #[serde(default)]
    pub diarize: bool,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl Default for TranscriptionRequest {
    fn default() -> Self {
        Self {
            audio_url: String::new(),
            audio_source: None,
            language: None,
            diarize: false,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

impl TranscriptionRequest {
    /// Create a new transcription request.
    #[must_use]
    pub fn new(audio_url: impl Into<String>) -> Self {
        Self {
            audio_url: audio_url.into(),
            ..Self::default()
        }
    }

    /// Create a transcription request from a local file path.
    ///
    /// Sets `audio_source` to [`MediaSource::File`] and leaves `audio_url`
    /// empty. Local backends (whisper.cpp, etc.) will read the file directly
    /// from disk.
    #[must_use]
    pub fn from_file(path: impl Into<PathBuf>) -> Self {
        Self {
            audio_source: Some(MediaSource::file(path)),
            ..Self::default()
        }
    }

    /// Set the language hint.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Enable or disable speaker diarization.
    #[must_use]
    pub fn with_diarize(mut self, diarize: bool) -> Self {
        self.diarize = diarize;
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------

/// Request to generate a 3D model.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ThreeDRequest {
    /// Text prompt describing the desired 3D model.
    #[serde(default)]
    pub prompt: String,
    /// Source image URL for image-to-3D generation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_url: Option<String>,
    /// Desired output format (e.g. "glb", "obj", "usdz").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl ThreeDRequest {
    /// Create a new text-to-3D request.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            image_url: None,
            format: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Create an image-to-3D request.
    #[must_use]
    pub fn from_image(url: impl Into<String>) -> Self {
        Self {
            prompt: String::new(),
            image_url: Some(url.into()),
            format: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the desired output format.
    #[must_use]
    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// 3D post-processing — texturize / rig / refine / animate
// ---------------------------------------------------------------------------
//
// Re-exports of the canonical post-processing request DTOs so the
// `ThreeDProvider` capability trait can declare the four post-proc methods
// (texturize/rig/refine/animate) without duplicating the type definitions.
// Single source of truth lives in the `blazen-media-types` leaf crate (also
// re-exported by `blazen-3d`); this module just re-projects them under the
// blazen-llm public path so downstream consumers don't have to add a media
// crate as a direct dep.

#[cfg(feature = "threed")]
pub use blazen_media_types::{AnimateRequest, RefineRequest, RigRequest, TexturizeRequest};

// ---------------------------------------------------------------------------
// Background removal
// ---------------------------------------------------------------------------

/// Request for background removal on an existing image.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct BackgroundRemovalRequest {
    /// URL of the source image.
    pub image_url: String,
    /// Optional model id override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Provider-specific parameters merged into the request body.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Image analysis — segmentation
// ---------------------------------------------------------------------------

/// A 2D point prompt for promptable (SAM-style) segmentation.
///
/// Coordinates are in source-image pixel space (origin top-left).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
pub struct SegmentationPoint {
    /// X coordinate in pixels.
    pub x: f32,
    /// Y coordinate in pixels.
    pub y: f32,
    /// Whether this is a positive (include) prompt. `false` marks a
    /// negative (exclude) point. Defaults to `true` on deserialize.
    #[serde(default = "default_true")]
    pub positive: bool,
}

const fn default_true() -> bool {
    true
}

/// Request to segment an image into one or more masks.
///
/// Supports automatic segmentation (no prompt) and promptable, SAM-style
/// segmentation via a text `prompt` and/or point prompts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct SegmentationRequest {
    /// URL of the source image to segment.
    pub image_url: String,
    /// Optional text prompt for promptable / open-vocabulary segmentation
    /// (e.g. "the dog"). Omitted for automatic segmentation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Optional point prompts for SAM-style click-to-segment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<SegmentationPoint>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl SegmentationRequest {
    /// Create a new automatic-segmentation request for the given image.
    #[must_use]
    pub fn new(image_url: impl Into<String>) -> Self {
        Self {
            image_url: image_url.into(),
            prompt: None,
            points: Vec::new(),
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set a text prompt for promptable / open-vocabulary segmentation.
    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    /// Add a point prompt (SAM-style click).
    #[must_use]
    pub fn with_point(mut self, x: f32, y: f32, positive: bool) -> Self {
        self.points.push(SegmentationPoint { x, y, positive });
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Image analysis — depth estimation
// ---------------------------------------------------------------------------

/// Request to estimate a depth map from a single image.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct DepthRequest {
    /// URL of the source image.
    pub image_url: String,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl DepthRequest {
    /// Create a new depth-estimation request for the given image.
    #[must_use]
    pub fn new(image_url: impl Into<String>) -> Self {
        Self {
            image_url: image_url.into(),
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Image analysis — captioning / VQA
// ---------------------------------------------------------------------------

/// Request to caption an image, or answer a question about it (VQA).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CaptionRequest {
    /// URL of the source image.
    pub image_url: String,
    /// Optional question for visual question answering. When omitted, the
    /// provider produces a free-form caption of the image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Maximum number of tokens to generate in the caption / answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl CaptionRequest {
    /// Create a new captioning request for the given image.
    #[must_use]
    pub fn new(image_url: impl Into<String>) -> Self {
        Self {
            image_url: image_url.into(),
            prompt: None,
            max_tokens: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set a VQA question (turns this into a visual-question-answering call).
    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    /// Cap the number of generated tokens.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Image analysis — open-vocabulary object detection
// ---------------------------------------------------------------------------

/// Request to detect objects in an image, optionally constrained to a set of
/// open-vocabulary class prompts.
///
/// Detection is open-vocabulary: instead of a fixed label set the caller
/// supplies the classes to look for, either as a free-form `text_prompt`
/// (Grounding-DINO style, e.g. `"a dragon. a tree."`) **or** as an explicit
/// `classes` list (e.g. `["dragon", "tree"]`). A provider that receives both
/// should prefer `classes` and fall back to splitting `text_prompt`. When
/// neither is set the provider may run with its default vocabulary (or return
/// [`crate::error::BlazenError::Unsupported`] if it has none).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct DetectionRequest {
    /// URL of the source image (`http(s)://`, `file://`, or a `data:` URI).
    pub image_url: String,
    /// Free-form text describing the classes to detect. Open-vocabulary models
    /// split this into individual queries (commonly on `.`), e.g.
    /// `"a dragon. a tree."`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_prompt: Option<String>,
    /// Explicit class prompts to detect. Takes precedence over `text_prompt`
    /// when both are supplied.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<String>,
    /// Minimum confidence score in `[0.0, 1.0]` a detection must reach to be
    /// returned. Omitted = provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f32>,
    /// Maximum number of detections to return (highest-scoring first).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_results: Option<u32>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl DetectionRequest {
    /// Create a new detection request for the given image with no class
    /// constraints (provider default vocabulary).
    #[must_use]
    pub fn new(image_url: impl Into<String>) -> Self {
        Self {
            image_url: image_url.into(),
            text_prompt: None,
            classes: Vec::new(),
            threshold: None,
            max_results: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Set the free-form class prompt (e.g. `"a dragon. a tree."`).
    #[must_use]
    pub fn with_prompt(mut self, text_prompt: impl Into<String>) -> Self {
        self.text_prompt = Some(text_prompt.into());
        self
    }

    /// Set the explicit class prompts to detect.
    #[must_use]
    pub fn with_classes<I, S>(mut self, classes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.classes = classes.into_iter().map(Into::into).collect();
        self
    }

    /// Set the minimum confidence threshold.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Cap the number of returned detections.
    #[must_use]
    pub fn with_max_results(mut self, max_results: u32) -> Self {
        self.max_results = Some(max_results);
        self
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Resolve the effective class queries: `classes` if non-empty, otherwise
    /// `text_prompt` split on `.` / `,` / `;` with surrounding whitespace and
    /// articles left intact. Returns an empty vec when neither is set.
    #[must_use]
    pub fn resolved_classes(&self) -> Vec<String> {
        if !self.classes.is_empty() {
            return self.classes.clone();
        }
        match &self.text_prompt {
            Some(prompt) => prompt
                .split(['.', ',', ';'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect(),
            None => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-view 3D reconstruction
// ---------------------------------------------------------------------------

/// Request to reconstruct 3D geometry from multiple views of a scene.
///
/// This is the public seam for MASt3R-class multi-view reconstruction: given
/// either a set of overlapping images (`image_urls`) or a single video
/// (`video_url`) sweeping the subject, a provider recovers a mesh, an optional
/// dense point cloud, and the per-view camera poses. Callers supply at least
/// one of `image_urls` / `video_url`; a provider that receives neither may
/// return [`crate::error::BlazenError::Unsupported`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ReconstructionRequest {
    /// URLs of the source images (`http(s)://`, `file://`, or `data:` URIs).
    /// Each should view the subject from a different angle with overlap.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_urls: Vec<String>,
    /// URL of a source video to sample views from, as an alternative to
    /// supplying discrete `image_urls`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video_url: Option<String>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl ReconstructionRequest {
    /// Create a reconstruction request from a set of view images.
    #[must_use]
    pub fn from_images<I, S>(image_urls: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            image_urls: image_urls.into_iter().map(Into::into).collect(),
            video_url: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Create a reconstruction request from a single sweeping video.
    #[must_use]
    pub fn from_video(url: impl Into<String>) -> Self {
        Self {
            image_urls: Vec::new(),
            video_url: Some(url.into()),
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Texture generation (mesh → PBR texture set)
// ---------------------------------------------------------------------------

/// Request to generate a PBR texture set for an existing 3D mesh.
///
/// This is the public seam for text-conditioned mesh texturing (`Paint3D` /
/// `TEXTure` / `MVDream`-class): given an untextured (or to-be-retextured) `mesh`
/// and a `prompt`, a provider paints a physically-based material set (albedo +
/// optional normal/roughness/metallic) and, optionally, a re-exported textured
/// GLB. Blazen ships no texturing backend today; private native texturers (in
/// the zreg-only tier) implement the matching trait so they can be injected
/// behind the public interface.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct TextureRequest {
    /// URL of the source mesh (`http(s)://`, `file://`, or a `data:` URI),
    /// e.g. a GLB/OBJ/PLY to be textured.
    pub mesh_url: String,
    /// Text prompt describing the desired surface appearance / material.
    pub prompt: String,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Desired per-map texture resolution in pixels (square). Omitted =
    /// provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl TextureRequest {
    /// Create a texture request for the given mesh and text prompt.
    #[must_use]
    pub fn from_mesh_and_prompt(mesh_url: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            mesh_url: mesh_url.into(),
            prompt: prompt.into(),
            model: None,
            resolution: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set the desired per-map texture resolution (square, in pixels).
    #[must_use]
    pub fn with_resolution(mut self, resolution: u32) -> Self {
        self.resolution = Some(resolution);
        self
    }
}

// ---------------------------------------------------------------------------
// Embedding (image / text / audio → vector)
// ---------------------------------------------------------------------------

/// The input to an [`crate::compute::traits::Embedding`] request: a single
/// piece of text, image, or audio to encode into a vector.
///
/// Serialized as an adjacently-tagged enum (`{"type": "...", "value": "..."}`)
/// so the modality is explicit on the wire while each variant keeps its scalar
/// payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum EmbeddingInput {
    /// Embed a piece of text.
    Text(String),
    /// Embed the image at the given URL (`http(s)://`, `file://`, or `data:`).
    ImageUrl(String),
    /// Embed the audio at the given URL (`http(s)://`, `file://`, or `data:`).
    AudioUrl(String),
}

impl Default for EmbeddingInput {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// Request to embed an image, text, or audio input into a dense vector.
///
/// This is the public seam for multimodal embedders (CLIP / `SigLIP` / CLAP /
/// sentence-transformer-class). The same model namespace serves every
/// modality so cross-modal vectors share an embedding space.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct EmbeddingRequest {
    /// The input to embed (text, image URL, or audio URL).
    pub input: EmbeddingInput,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl EmbeddingRequest {
    /// Create an embedding request for the given input.
    #[must_use]
    pub fn new(input: EmbeddingInput) -> Self {
        Self {
            input,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Create an embedding request for a piece of text.
    #[must_use]
    pub fn from_text(text: impl Into<String>) -> Self {
        Self::new(EmbeddingInput::Text(text.into()))
    }

    /// Create an embedding request for an image URL.
    #[must_use]
    pub fn from_image_url(url: impl Into<String>) -> Self {
        Self::new(EmbeddingInput::ImageUrl(url.into()))
    }

    /// Create an embedding request for an audio URL.
    #[must_use]
    pub fn from_audio_url(url: impl Into<String>) -> Self {
        Self::new(EmbeddingInput::AudioUrl(url.into()))
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Text-to-CAD (natural-language instruction -> CAD/bpy script -> mesh)
// ---------------------------------------------------------------------------

/// Request to generate a CAD model from a natural-language instruction.
///
/// This is the public seam for instruction-driven CAD code generators
/// (BlenderLLM-class) that turn a textual description of a part into an
/// executable CAD script (e.g. Blender `bpy`) and run it to emit a mesh.
/// Blazen ships no CAD backend today; private native CAD models (in the
/// zreg-only tier) implement this same trait so they can be injected behind the
/// public interface, exactly like [`crate::compute::Reconstruction`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CadRequest {
    /// Natural-language description of the part to model (e.g. "a hexagonal
    /// nut with a central hole").
    pub instruction: String,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters (e.g. `max_new_tokens`,
    /// `temperature`, `seed`).
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl CadRequest {
    /// Create a CAD request from a natural-language instruction.
    #[must_use]
    pub fn new(instruction: impl Into<String>) -> Self {
        Self {
            instruction: instruction.into(),
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Retopology (mesh -> clean quad-dominant mesh)
// ---------------------------------------------------------------------------

/// Request to retopologize a mesh into a clean, quad-dominant mesh.
///
/// This is the public seam for automatic retopology backends (`QuadriFlow` /
/// `QuadGPT` / Quad-Remesher-class): given a (typically dense, triangulated or
/// scanned) input `mesh_url`, a provider rebuilds the surface as an
/// even-density, quad-dominant mesh suitable for animation/subdivision. Blazen
/// ships no retopology backend today; private native retopologizers (in the
/// zreg-only tier) implement this same trait so they can be injected behind the
/// public interface, exactly like [`crate::compute::Reconstruction`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct RetopologyRequest {
    /// URL of the source mesh to retopologize (`http(s)://`, `file://`, or
    /// `data:` URI; e.g. a GLB/OBJ/PLY input).
    pub mesh_url: String,
    /// Target number of faces in the output mesh, if the backend supports
    /// budgeting the result density.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_face_count: Option<u32>,
    /// Desired quad dominance in `0.0..=1.0` (fraction of faces that should be
    /// quads vs triangles), if the backend exposes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quad_dominance: Option<f32>,
    /// Whether to preserve sharp feature edges/creases during retopology.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_sharp: Option<bool>,
    /// Symmetry axis/plane to enforce (e.g. `"x"`, `"none"`), if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<String>,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl RetopologyRequest {
    /// Create a retopology request from a source mesh URL.
    #[must_use]
    pub fn from_mesh(mesh_url: impl Into<String>) -> Self {
        Self {
            mesh_url: mesh_url.into(),
            target_face_count: None,
            quad_dominance: None,
            preserve_sharp: None,
            symmetry: None,
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// CAD reconstruction (point cloud -> parametric CAD model + program)
// ---------------------------------------------------------------------------

/// Request to reconstruct a parametric CAD model from a point cloud.
///
/// This is the public seam for point-cloud-to-CAD reverse-engineering
/// backends (`CAD-Recode`-class): given a sampled `point_cloud_url`, a provider
/// recovers an editable parametric model plus the CAD program (e.g. a `CadQuery`
/// Python script) that constructs it. It is the point-cloud sibling of
/// [`CadRequest`]'s instruction→CAD seam. Blazen ships no CAD-reconstruction
/// backend today; private native models (in the zreg-only tier) implement this
/// same trait so they can be injected behind the public interface, exactly like
/// [`crate::compute::Reconstruction`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CadReconstructionRequest {
    /// URL of the source point cloud (`http(s)://`, `file://`, or `data:` URI;
    /// e.g. a PLY/XYZ input).
    pub point_cloud_url: String,
    /// Model override (provider-specific model identifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Additional provider-specific parameters.
    #[serde(default)]
    pub parameters: serde_json::Value,
}

impl CadReconstructionRequest {
    /// Create a CAD-reconstruction request from a source point-cloud URL.
    #[must_use]
    pub fn from_point_cloud(point_cloud_url: impl Into<String>) -> Self {
        Self {
            point_cloud_url: point_cloud_url.into(),
            model: None,
            parameters: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Override the model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_request_builder() {
        let req = ImageRequest::new("a cat")
            .with_size(512, 512)
            .with_count(4)
            .with_negative_prompt("blurry")
            .with_model("flux-dev");
        assert_eq!(req.prompt, "a cat");
        assert_eq!(req.width, Some(512));
        assert_eq!(req.height, Some(512));
        assert_eq!(req.num_images, Some(4));
        assert_eq!(req.negative_prompt.as_deref(), Some("blurry"));
        assert_eq!(req.model.as_deref(), Some("flux-dev"));
    }

    #[test]
    fn image_edit_request_builder() {
        let req = ImageEditRequest::new(
            "https://example.com/src.png",
            "make it a watercolor",
            ImageEditType::Img2Img,
        )
        .with_strength(0.65)
        .with_size(768, 768)
        .with_count(2)
        .with_negative_prompt("blurry")
        .with_model("flux-img2img");
        assert_eq!(req.source_image_url, "https://example.com/src.png");
        assert_eq!(req.prompt, "make it a watercolor");
        assert_eq!(req.operation_type, ImageEditType::Img2Img);
        assert_eq!(req.strength, Some(0.65));
        assert_eq!(req.width, Some(768));
        assert_eq!(req.height, Some(768));
        assert_eq!(req.num_images, Some(2));
        assert_eq!(req.negative_prompt.as_deref(), Some("blurry"));
        assert_eq!(req.model.as_deref(), Some("flux-img2img"));
        assert!(req.mask_url.is_none());
    }

    #[test]
    fn image_edit_request_serde_roundtrip() {
        let req = ImageEditRequest::new(
            "https://example.com/src.png",
            "fill the hole",
            ImageEditType::Inpaint,
        )
        .with_mask("https://example.com/mask.png");
        let json = serde_json::to_string(&req).expect("serialize");
        // operation_type serializes in snake_case.
        assert!(json.contains("\"operation_type\":\"inpaint\""));
        let back: ImageEditRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.source_image_url, req.source_image_url);
        assert_eq!(back.prompt, req.prompt);
        assert_eq!(back.operation_type, ImageEditType::Inpaint);
        assert_eq!(
            back.mask_url.as_deref(),
            Some("https://example.com/mask.png")
        );
    }

    #[test]
    fn video_edit_request_serde_roundtrip() {
        let mut req = VideoEditRequest::new("inpaint", "replace the sky with aurora");
        req.reference_image_urls = vec!["https://example.com/ref.png".into()];
        req.control_video_url = Some("https://example.com/control.mp4".into());
        req.mask_url = Some("https://example.com/mask.mp4".into());
        req.frames = Some(81);
        req.steps = Some(30);
        req.guidance = Some(5.0);
        req.seed = Some(42);
        let json = serde_json::to_string(&req).expect("serialize");
        // task is a plain string discriminator.
        assert!(json.contains("\"task\":\"inpaint\""));
        let back: VideoEditRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.task, "inpaint");
        assert_eq!(back.prompt, "replace the sky with aurora");
        assert_eq!(back.reference_image_urls, req.reference_image_urls);
        assert_eq!(
            back.control_video_url.as_deref(),
            Some("https://example.com/control.mp4")
        );
        assert_eq!(
            back.mask_url.as_deref(),
            Some("https://example.com/mask.mp4")
        );
        assert_eq!(back.frames, Some(81));
        assert_eq!(back.steps, Some(30));
        assert_eq!(back.seed, Some(42));

        // Defaults: optional fields omitted from the wire.
        let plain = VideoEditRequest::new("reference", "a dragon");
        let value: serde_json::Value = serde_json::to_value(&plain).expect("serialize");
        let object = value.as_object().expect("object");
        assert!(!object.contains_key("control_video_url"));
        assert!(!object.contains_key("mask_url"));
        assert!(!object.contains_key("frames"));
    }

    #[test]
    fn video_edit_type_serde_roundtrip() {
        // VideoEditType serializes in snake_case.
        let json = serde_json::to_string(&VideoEditType::Outpaint).expect("serialize");
        assert_eq!(json, "\"outpaint\"");
        let back: VideoEditType = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, VideoEditType::Outpaint);
    }

    #[test]
    fn upscale_request_builder() {
        let req = UpscaleRequest::new("https://example.com/img.png", 4.0).with_model("esrgan");
        assert_eq!(req.image_url, "https://example.com/img.png");
        assert!((req.scale - 4.0).abs() < f32::EPSILON);
        assert_eq!(req.model.as_deref(), Some("esrgan"));
    }

    #[test]
    fn video_request_builder() {
        let req = VideoRequest::new("a sunset timelapse")
            .with_duration(5.0)
            .with_size(1920, 1080)
            .with_model("kling");
        assert_eq!(req.prompt, "a sunset timelapse");
        assert_eq!(req.duration_seconds, Some(5.0));
        assert_eq!(req.width, Some(1920));
        assert_eq!(req.height, Some(1080));
        assert_eq!(req.model.as_deref(), Some("kling"));
        assert!(req.image_url.is_none());
    }

    #[test]
    fn video_request_for_image() {
        let req = VideoRequest::for_image("https://example.com/img.png", "animate this");
        assert_eq!(req.prompt, "animate this");
        assert_eq!(
            req.image_url.as_deref(),
            Some("https://example.com/img.png")
        );
    }

    #[test]
    fn speech_request_builder() {
        let req = SpeechRequest::new("Hello world")
            .with_voice("alloy")
            .with_voice_url("https://example.com/voice.wav")
            .with_language("en")
            .with_speed(1.5)
            .with_model("tts-1");
        assert_eq!(req.text, "Hello world");
        assert_eq!(req.voice.as_deref(), Some("alloy"));
        assert_eq!(
            req.voice_url.as_deref(),
            Some("https://example.com/voice.wav")
        );
        assert_eq!(req.language.as_deref(), Some("en"));
        assert_eq!(req.speed, Some(1.5));
        assert_eq!(req.model.as_deref(), Some("tts-1"));
    }

    #[test]
    fn music_request_builder() {
        let req = MusicRequest::new("upbeat jazz")
            .with_duration(30.0)
            .with_model("musicgen");
        assert_eq!(req.prompt, "upbeat jazz");
        assert_eq!(req.duration_seconds, Some(30.0));
        assert_eq!(req.model.as_deref(), Some("musicgen"));
    }

    #[test]
    fn transcription_request_builder() {
        let req = TranscriptionRequest::new("https://example.com/audio.mp3")
            .with_language("fr")
            .with_diarize(true)
            .with_model("whisper-v3");
        assert_eq!(req.audio_url, "https://example.com/audio.mp3");
        assert_eq!(req.language.as_deref(), Some("fr"));
        assert!(req.diarize);
        assert_eq!(req.model.as_deref(), Some("whisper-v3"));
    }

    #[test]
    fn three_d_request_builder() {
        let req = ThreeDRequest::new("a 3D cat")
            .with_format("glb")
            .with_model("triposr");
        assert_eq!(req.prompt, "a 3D cat");
        assert_eq!(req.format.as_deref(), Some("glb"));
        assert_eq!(req.model.as_deref(), Some("triposr"));
        assert!(req.image_url.is_none());
    }

    #[test]
    fn three_d_request_from_image() {
        let req = ThreeDRequest::from_image("https://example.com/img.png").with_format("obj");
        assert_eq!(
            req.image_url.as_deref(),
            Some("https://example.com/img.png")
        );
        assert_eq!(req.format.as_deref(), Some("obj"));
    }

    #[test]
    fn segmentation_request_serde_roundtrip() {
        let req = SegmentationRequest::new("https://example.com/img.png")
            .with_prompt("the dog")
            .with_point(120.0, 80.0, true)
            .with_point(10.0, 10.0, false)
            .with_model("fal-ai/sam2/auto-segment");
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(json.contains("\"image_url\":\"https://example.com/img.png\""));
        assert!(json.contains("\"prompt\":\"the dog\""));
        let back: SegmentationRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.image_url, req.image_url);
        assert_eq!(back.prompt.as_deref(), Some("the dog"));
        assert_eq!(back.points.len(), 2);
        assert!((back.points[0].x - 120.0).abs() < f32::EPSILON);
        assert!(back.points[0].positive);
        assert!(!back.points[1].positive);
        assert_eq!(back.model.as_deref(), Some("fal-ai/sam2/auto-segment"));

        // Automatic segmentation: no prompt / points are omitted from the wire.
        let auto = SegmentationRequest::new("https://example.com/img.png");
        let value: serde_json::Value = serde_json::to_value(&auto).expect("serialize");
        let object = value.as_object().expect("object");
        assert!(!object.contains_key("prompt"));
        assert!(!object.contains_key("points"));
    }

    #[test]
    fn depth_request_serde_roundtrip() {
        let req = DepthRequest::new("https://example.com/img.png").with_model("marigold-depth");
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(json.contains("\"image_url\":\"https://example.com/img.png\""));
        let back: DepthRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.image_url, req.image_url);
        assert_eq!(back.model.as_deref(), Some("marigold-depth"));
    }

    #[test]
    fn caption_request_serde_roundtrip() {
        let req = CaptionRequest::new("https://example.com/img.png")
            .with_prompt("What color is the car?")
            .with_max_tokens(64)
            .with_model("fal-ai/florence-2-large/caption");
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(json.contains("\"image_url\":\"https://example.com/img.png\""));
        assert!(json.contains("\"prompt\":\"What color is the car?\""));
        assert!(json.contains("\"max_tokens\":64"));
        let back: CaptionRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.image_url, req.image_url);
        assert_eq!(back.prompt.as_deref(), Some("What color is the car?"));
        assert_eq!(back.max_tokens, Some(64));
        assert_eq!(
            back.model.as_deref(),
            Some("fal-ai/florence-2-large/caption")
        );

        // Free-form caption: prompt / max_tokens omitted from the wire.
        let plain = CaptionRequest::new("https://example.com/img.png");
        let value: serde_json::Value = serde_json::to_value(&plain).expect("serialize");
        let object = value.as_object().expect("object");
        assert!(!object.contains_key("prompt"));
        assert!(!object.contains_key("max_tokens"));
    }

    #[test]
    fn embedding_input_serde_roundtrip() {
        // Adjacently-tagged scalar variants round-trip with an explicit modality.
        for (input, ty, value) in [
            (EmbeddingInput::Text("a dragon".into()), "text", "a dragon"),
            (
                EmbeddingInput::ImageUrl("https://example.com/i.png".into()),
                "image_url",
                "https://example.com/i.png",
            ),
            (
                EmbeddingInput::AudioUrl("https://example.com/a.wav".into()),
                "audio_url",
                "https://example.com/a.wav",
            ),
        ] {
            let json = serde_json::to_string(&input).expect("serialize");
            assert!(json.contains(&format!("\"type\":\"{ty}\"")), "{json}");
            assert!(json.contains(&format!("\"value\":\"{value}\"")), "{json}");
            let back: EmbeddingInput = serde_json::from_str(&json).expect("deserialize");
            assert!(matches!(
                (&input, &back),
                (EmbeddingInput::Text(_), EmbeddingInput::Text(_))
                    | (EmbeddingInput::ImageUrl(_), EmbeddingInput::ImageUrl(_))
                    | (EmbeddingInput::AudioUrl(_), EmbeddingInput::AudioUrl(_))
            ));
        }
    }

    #[test]
    fn video_request_camera_roundtrip() {
        // `camera` is a backward-compatible optional JSON field.
        let req = VideoRequest::new("a drone shot")
            .with_camera(serde_json::json!({ "path": "orbit", "frames": 48 }));
        let json = serde_json::to_string(&req).expect("serialize");
        assert!(json.contains("\"camera\""), "{json}");
        let back: VideoRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.camera, req.camera);

        // Omitted on the wire when unset, and absent JSON deserializes to None.
        let plain = VideoRequest::new("no camera");
        let value: serde_json::Value = serde_json::to_value(&plain).expect("serialize");
        assert!(!value.as_object().expect("object").contains_key("camera"));
        let back: VideoRequest =
            serde_json::from_str(r#"{"prompt":"legacy"}"#).expect("deserialize legacy");
        assert!(back.camera.is_none());
    }
}
