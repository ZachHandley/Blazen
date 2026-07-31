//! Native [`VoiceCloning`] compute-provider.
//!
//! This module bridges Blazen's **public** voice-cloning capability
//! ([`blazen_llm_core::compute::traits::VoiceCloning`]) to zero-shot,
//! reference-driven clone synthesis. It exposes one type,
//! [`VoiceCloneProvider`], that implements [`ComputeProvider`] +
//! [`VoiceCloning`] + [`AudioGeneration`] + [`LocalModel`]. It manages the
//! on-disk voice store publicly; the native clone synthesizer (`SWivid`
//! F5-TTS) moved to the private `blazen-models-audio` crate (zreg-only) and
//! is wired in by the hosted API.
//!
//! # How cloning works (zero-shot, no training)
//!
//! F5-TTS / `MaskGCT`-style cloning is **reference-driven**: there is no
//! offline training step. [`VoiceCloneProvider::clone_voice`] simply
//! persists the caller's reference clip (plus an optional transcript)
//! under a per-voice directory keyed by the returned
//! [`VoiceHandle::id`], and synthesis later re-reads that clip and feeds
//! it to the F5 pipeline as the acoustic prompt. Concretely:
//!
//! ```text
//!   $BLAZEN_VOICE_CLONE_DIR/<voice-id>/
//!     ├── reference.wav   # the caller's reference clip (verbatim bytes)
//!     ├── reference.txt   # optional transcript of the clip
//!     └── meta.json       # name / language / description / provider
//! ```
//!
//! `clone_voice` / `list_voices` / `delete_voice` manage that directory;
//! they require **no** model weights, so they work in the crate's
//! default feature set. Synthesis of a cloned voice (routing a
//! [`SpeechRequest`] whose `voice` equals a [`VoiceHandle::id`] through
//! [`AudioGeneration::text_to_speech`]) is served by the private
//! `blazen-models-audio` F5 backend wired in by the hosted API; in this
//! public build `text_to_speech` returns [`BlazenError::Unsupported`].
//!
//! # Trait reconciliation
//!
//! Blazen carries two distinct voice-transform trait shapes; this
//! provider adapts between them rather than rewriting either:
//!
//! - the **compute** seam — [`VoiceCloning`] — speaks
//!   [`VoiceCloneRequest`] / [`VoiceHandle`] (URLs + JSON parameters,
//!   suitable for the cross-binding job surface). This is what
//!   `VoiceCloneProvider` implements.
//! - the **audio-domain** backend trait —
//!   [`crate::TtsBackend::clone_voice`] — speaks
//!   [`blazen_audio::CloneVoiceRequest`] (raw bytes + transcript). The
//!   provider decodes each `reference_url` to bytes and persists them in
//!   exactly the layout the F5 pipeline's reference loader expects.
//!
//! For source→target **voice conversion** (audio-in → audio-out, a
//! different request shape than text-driven cloning), the RVC engine in
//! `blazen-audio-vc` implements [`blazen_audio_vc::VoiceConversionBackend`].
//! When this crate is built with the `rvc` feature,
//! [`VoiceCloneProvider::convert_voice`] delegates to it.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;

use blazen_llm_core::compute::traits::{AudioGeneration, ComputeProvider, VoiceCloning};
use blazen_llm_core::compute::{
    AudioResult, ComputeRequest, ComputeResult, JobHandle, JobStatus, SpeechRequest,
    VoiceCloneRequest, VoiceHandle,
};
use blazen_llm_core::error::BlazenError;
use blazen_llm_core::traits::LocalModel;

/// Stable provider id surfaced via [`ComputeProvider::provider_id`].
pub const PROVIDER_ID: &str = "blazen-audio-clone";

/// Environment variable overriding the on-disk voice store root.
pub const VOICE_DIR_ENV: &str = "BLAZEN_VOICE_CLONE_DIR";

const REFERENCE_WAV: &str = "reference.wav";
const REFERENCE_TXT: &str = "reference.txt";
const META_FILENAME: &str = "meta.json";

/// On-disk metadata persisted alongside each cloned voice's reference
/// clip. Serialised to `meta.json` so [`VoiceCloneProvider::list_voices`]
/// can reconstruct a [`VoiceHandle`] without re-reading the audio.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct VoiceMeta {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    transcript: Option<String>,
}

/// Native zero-shot voice-cloning provider.
///
/// Cheap to clone (holds only the store root path) and safe to share
/// across tokio tasks. Construct via [`VoiceCloneProvider::new`] (default
/// store root) or [`VoiceCloneProvider::with_voices_dir`].
#[derive(Debug, Clone)]
pub struct VoiceCloneProvider {
    voices_dir: PathBuf,
}

impl Default for VoiceCloneProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceCloneProvider {
    /// Build a provider rooted at the default voice store
    /// (`$BLAZEN_VOICE_CLONE_DIR`, else `~/.cache/blazen/voices`, else
    /// `/tmp/blazen-voices`). No I/O is performed at construction.
    #[must_use]
    pub fn new() -> Self {
        Self {
            voices_dir: default_voices_dir(),
        }
    }

    /// Build a provider rooted at an explicit voice store directory.
    #[must_use]
    pub fn with_voices_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            voices_dir: dir.into(),
        }
    }

    /// The root directory under which per-voice sub-directories live.
    #[must_use]
    pub fn voices_dir(&self) -> &Path {
        &self.voices_dir
    }

    /// Directory holding a single voice's reference clip + metadata.
    fn voice_path(&self, voice_id: &str) -> PathBuf {
        self.voices_dir.join(voice_id)
    }

    /// Source→target voice **conversion** (audio-in → audio-out) via the
    /// RVC engine in `blazen-audio-vc`.
    ///
    /// This is distinct from text-driven cloning: it re-renders an
    /// existing utterance (`input_audio_path`, a 16-bit PCM WAV) in the
    /// voice of a precomputed RVC target profile. Returns a self-
    /// describing WAV byte buffer.
    ///
    /// Only available when this crate is built with the `rvc` feature.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError::Provider`] wrapping any
    /// [`blazen_audio_vc::VcError`] from the conversion pipeline.
    #[cfg(feature = "rvc")]
    pub async fn convert_voice(
        &self,
        input_audio_path: &Path,
        target_voice_id: &str,
    ) -> Result<Vec<u8>, BlazenError> {
        use blazen_audio_vc::{RvcBackend, VoiceConversionBackend};
        let backend = RvcBackend::new();
        backend
            .convert_voice(input_audio_path, target_voice_id)
            .await
            .map_err(|e| BlazenError::provider(PROVIDER_ID, e.to_string()))
    }
}

/// Resolve the default voice-store root.
fn default_voices_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os(VOICE_DIR_ENV)
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("blazen")
            .join("voices");
    }
    PathBuf::from("/tmp/blazen-voices")
}

/// Filesystem-safe slug for a human-readable voice name.
fn slugify(name: &str) -> String {
    let slug: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "voice".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// A short, collision-resistant suffix derived from the wall clock so two
/// clones of the same name land in distinct directories.
fn short_suffix() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    #[allow(
        clippy::cast_possible_truncation,
        reason = "we deliberately keep only the low 32 bits as a short suffix"
    )]
    let low = (nanos as u64) & 0xffff_ffff;
    format!("{low:08x}")
}

/// Decode a single `reference_url` into raw audio bytes.
///
/// Supports `data:` URIs (base64 payload), `file://` URLs, and bare
/// filesystem paths. Remote `http(s)` URLs are intentionally *not*
/// fetched here (to avoid a network dependency in the clone path);
/// callers should pre-fetch and pass a `data:` URI or local path.
fn load_reference_bytes(url: &str) -> Result<Vec<u8>, BlazenError> {
    if let Some(rest) = url.strip_prefix("data:") {
        // data:[<mediatype>][;base64],<data>
        let comma = rest.find(',').ok_or_else(|| {
            BlazenError::provider(PROVIDER_ID, "malformed data: URI (missing comma)")
        })?;
        let (meta, payload) = rest.split_at(comma);
        let payload = &payload[1..];
        if meta.contains(";base64") {
            return BASE64
                .decode(payload.as_bytes())
                .map_err(|e| BlazenError::provider(PROVIDER_ID, format!("data: base64: {e}")));
        }
        return Ok(payload.as_bytes().to_vec());
    }
    let path = if let Some(p) = url.strip_prefix("file://") {
        PathBuf::from(p)
    } else {
        PathBuf::from(url)
    };
    if path.is_file() {
        return std::fs::read(&path).map_err(|e| {
            BlazenError::provider(PROVIDER_ID, format!("read {}: {e}", path.display()))
        });
    }
    Err(BlazenError::provider(
        PROVIDER_ID,
        format!(
            "unsupported reference_url `{url}`: provide a `data:` URI, a `file://` URL, or a \
             local filesystem path (remote http(s) URLs must be pre-fetched by the caller)"
        ),
    ))
}

#[async_trait]
impl ComputeProvider for VoiceCloneProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    async fn submit(&self, _request: ComputeRequest) -> Result<JobHandle, BlazenError> {
        Err(BlazenError::unsupported(
            "blazen-audio-clone runs synchronously; call VoiceCloning::clone_voice / \
             AudioGeneration::text_to_speech directly",
        ))
    }

    async fn status(&self, _job: &JobHandle) -> Result<JobStatus, BlazenError> {
        Err(BlazenError::unsupported(
            "blazen-audio-clone does not expose a job queue",
        ))
    }

    async fn result(&self, _job: JobHandle) -> Result<ComputeResult, BlazenError> {
        Err(BlazenError::unsupported(
            "blazen-audio-clone does not expose a job queue",
        ))
    }

    async fn cancel(&self, _job: &JobHandle) -> Result<(), BlazenError> {
        Err(BlazenError::unsupported(
            "blazen-audio-clone synthesis is synchronous and cannot be cancelled",
        ))
    }
}

#[async_trait]
impl VoiceCloning for VoiceCloneProvider {
    async fn clone_voice(&self, request: VoiceCloneRequest) -> Result<VoiceHandle, BlazenError> {
        let first = request.reference_urls.first().ok_or_else(|| {
            BlazenError::provider(PROVIDER_ID, "clone_voice: `reference_urls` is empty")
        })?;
        let bytes = load_reference_bytes(first)?;
        if bytes.is_empty() {
            return Err(BlazenError::provider(
                PROVIDER_ID,
                "clone_voice: reference clip decoded to zero bytes",
            ));
        }

        // A transcript improves F5 clone fidelity; accept it from the
        // free-form `parameters` object under either key.
        let transcript = request
            .parameters
            .get("transcript")
            .or_else(|| request.parameters.get("reference_text"))
            .and_then(|v| v.as_str())
            .map(str::to_owned);

        let id = format!("{}-{}", slugify(&request.name), short_suffix());
        let dir = self.voice_path(&id);
        std::fs::create_dir_all(&dir).map_err(|e| {
            BlazenError::provider(PROVIDER_ID, format!("mkdir {}: {e}", dir.display()))
        })?;
        std::fs::write(dir.join(REFERENCE_WAV), &bytes)
            .map_err(|e| BlazenError::provider(PROVIDER_ID, format!("write reference: {e}")))?;
        if let Some(t) = transcript.as_deref() {
            std::fs::write(dir.join(REFERENCE_TXT), t).map_err(|e| {
                BlazenError::provider(PROVIDER_ID, format!("write transcript: {e}"))
            })?;
        }
        let meta = VoiceMeta {
            name: request.name.clone(),
            language: request.language.clone(),
            description: request.description.clone(),
            transcript,
        };
        let meta_json = serde_json::to_vec_pretty(&meta)
            .map_err(|e| BlazenError::provider(PROVIDER_ID, format!("encode meta: {e}")))?;
        std::fs::write(dir.join(META_FILENAME), meta_json)
            .map_err(|e| BlazenError::provider(PROVIDER_ID, format!("write meta: {e}")))?;

        Ok(VoiceHandle {
            id,
            name: request.name,
            provider: PROVIDER_ID.to_owned(),
            language: request.language,
            description: request.description,
            metadata: serde_json::json!({ "kind": "cloned", "engine": "f5-tts" }),
        })
    }

    async fn list_voices(&self) -> Result<Vec<VoiceHandle>, BlazenError> {
        if !self.voices_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let entries = std::fs::read_dir(&self.voices_dir)
            .map_err(|e| BlazenError::provider(PROVIDER_ID, format!("read voices dir: {e}")))?;
        for entry in entries {
            let entry =
                entry.map_err(|e| BlazenError::provider(PROVIDER_ID, format!("dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(id) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            // Skip directories that don't carry a reference clip.
            if !path.join(REFERENCE_WAV).is_file() {
                continue;
            }
            let meta: VoiceMeta = std::fs::read(path.join(META_FILENAME))
                .ok()
                .and_then(|raw| serde_json::from_slice(&raw).ok())
                .unwrap_or(VoiceMeta {
                    name: id.to_owned(),
                    language: None,
                    description: None,
                    transcript: None,
                });
            out.push(VoiceHandle {
                id: id.to_owned(),
                name: meta.name,
                provider: PROVIDER_ID.to_owned(),
                language: meta.language,
                description: meta.description,
                metadata: serde_json::json!({ "kind": "cloned", "engine": "f5-tts" }),
            });
        }
        Ok(out)
    }

    async fn delete_voice(&self, voice: &VoiceHandle) -> Result<(), BlazenError> {
        let dir = self.voice_path(&voice.id);
        if !dir.is_dir() {
            return Err(BlazenError::provider(
                PROVIDER_ID,
                format!("delete_voice: voice `{}` not found", voice.id),
            ));
        }
        std::fs::remove_dir_all(&dir).map_err(|e| {
            BlazenError::provider(PROVIDER_ID, format!("remove {}: {e}", dir.display()))
        })?;
        Ok(())
    }
}

#[async_trait]
impl AudioGeneration for VoiceCloneProvider {
    async fn text_to_speech(&self, request: SpeechRequest) -> Result<AudioResult, BlazenError> {
        if request.text.is_empty() {
            return Err(BlazenError::provider(
                PROVIDER_ID,
                "text_to_speech: empty `text`",
            ));
        }
        let Some(voice_id) = request.voice.as_deref() else {
            return Err(BlazenError::unsupported(
                "blazen-audio-clone synthesizes only cloned voices; set SpeechRequest.voice to a \
                 VoiceHandle.id returned by clone_voice",
            ));
        };
        let dir = self.voice_path(voice_id);
        let reference = dir.join(REFERENCE_WAV);
        if !reference.is_file() {
            return Err(BlazenError::provider(
                PROVIDER_ID,
                format!("voice `{voice_id}` is not a cloned voice managed by this provider"),
            ));
        }
        let transcript = std::fs::read_to_string(dir.join(REFERENCE_TXT)).ok();

        // The reference-driven zero-shot clone synthesizer (SWivid F5-TTS)
        // moved into the private `blazen-models-audio` crate (zreg-only). This
        // public provider still manages the on-disk voice store (clone_voice /
        // list_voices / delete_voice); the actual flow-matching synthesis is
        // served via the private F5 backend wired in by the hosted API.
        let _ = (reference, transcript);
        Err(BlazenError::unsupported(
            "cloned-voice synthesis (F5-TTS) moved to the private blazen-models-audio crate; \
             this public blazen-audio-tts build manages the voice store only",
        ))
    }
}

#[async_trait]
impl LocalModel for VoiceCloneProvider {
    async fn load(&self) -> Result<(), BlazenError> {
        Ok(())
    }

    async fn unload(&self) -> Result<(), BlazenError> {
        Ok(())
    }

    async fn is_loaded(&self) -> bool {
        true
    }

    fn device(&self) -> blazen_llm_core::device::Device {
        crate::metadata_device()
    }

    async fn load_adapter(
        &self,
        _adapter_dir: &Path,
        _options: blazen_llm_core::AdapterOptions,
    ) -> Result<blazen_llm_core::AdapterHandle, BlazenError> {
        Err(BlazenError::unsupported(
            "blazen-audio-clone does not support LoRA adapters",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid 16-bit mono PCM WAV (44-byte header) for a
    /// slice of i16 samples at `sr` Hz.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures are tiny; the WAV data chunk is u32 by spec"
    )]
    fn make_wav(samples: &[i16], sr: u32) -> Vec<u8> {
        let data_size = (samples.len() * 2) as u32;
        let byte_rate = sr * 2;
        let mut wav = Vec::with_capacity(44 + samples.len() * 2);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_size).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_size.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    /// A short sine-ish reference clip as a `data:` URI.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "test fixture sine generation; tiny magnitudes stay in range"
    )]
    fn reference_data_uri() -> String {
        let sr = 24_000_u32;
        let n = sr as usize / 2; // 0.5s
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let v = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.3;
            samples.push((v * f32::from(i16::MAX)) as i16);
        }
        let wav = make_wav(&samples, sr);
        format!("data:audio/wav;base64,{}", BASE64.encode(&wav))
    }

    fn temp_provider() -> (VoiceCloneProvider, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "blazen-clone-test-{}-{}",
            std::process::id(),
            short_suffix()
        ));
        (VoiceCloneProvider::with_voices_dir(&dir), dir)
    }

    #[test]
    fn slugify_is_filesystem_safe() {
        assert_eq!(slugify("Alice 2026!"), "alice-2026");
        assert_eq!(slugify("   "), "voice");
        assert_eq!(slugify("a/b\\c"), "a-b-c");
    }

    #[test]
    fn load_reference_decodes_data_uri() {
        let bytes = load_reference_bytes(&reference_data_uri()).expect("decode");
        assert!(bytes.len() > 44, "decoded WAV should carry payload");
        assert_eq!(&bytes[..4], b"RIFF");
    }

    #[test]
    fn load_reference_rejects_http() {
        let err = load_reference_bytes("https://example.com/a.wav").unwrap_err();
        assert!(matches!(err, BlazenError::Provider { .. }));
    }

    #[tokio::test]
    async fn provider_id_is_stable() {
        let p = VoiceCloneProvider::new();
        assert_eq!(ComputeProvider::provider_id(&p), "blazen-audio-clone");
    }

    #[tokio::test]
    async fn submit_is_unsupported() {
        let p = VoiceCloneProvider::new();
        let err = p
            .submit(ComputeRequest {
                model: "f5".into(),
                input: serde_json::Value::Null,
                webhook: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(err, BlazenError::Unsupported { .. }));
    }

    /// Store round-trip (no model weights): clone → list → delete.
    #[tokio::test]
    async fn clone_list_delete_roundtrip() {
        let (provider, dir) = temp_provider();
        let req = VoiceCloneRequest::new("Alice Test", vec![reference_data_uri()])
            .with_language("en")
            .with_description("test voice");

        let handle = provider.clone_voice(req).await.expect("clone_voice");
        assert_eq!(handle.provider, "blazen-audio-clone");
        assert!(handle.id.starts_with("alice-test-"));
        assert_eq!(handle.language.as_deref(), Some("en"));
        // Persisted reference must exist on disk.
        assert!(dir.join(&handle.id).join(REFERENCE_WAV).is_file());

        let listed = provider.list_voices().await.expect("list_voices");
        assert_eq!(listed.len(), 1, "exactly one cloned voice");
        assert_eq!(listed[0].id, handle.id);
        assert_eq!(listed[0].name, "Alice Test");

        provider.delete_voice(&handle).await.expect("delete_voice");
        assert!(provider.list_voices().await.expect("relist").is_empty());
        // Deleting a missing voice errors.
        assert!(provider.delete_voice(&handle).await.is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn clone_voice_rejects_empty_urls() {
        let provider = VoiceCloneProvider::new();
        let err = provider
            .clone_voice(VoiceCloneRequest::new("x", vec![]))
            .await
            .unwrap_err();
        assert!(matches!(err, BlazenError::Provider { .. }));
    }

    #[tokio::test]
    async fn tts_for_unknown_voice_errors() {
        let (provider, dir) = temp_provider();
        let req = SpeechRequest::new("hello").with_voice("does-not-exist");
        let err = AudioGeneration::text_to_speech(&provider, req)
            .await
            .unwrap_err();
        assert!(matches!(err, BlazenError::Provider { .. }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
