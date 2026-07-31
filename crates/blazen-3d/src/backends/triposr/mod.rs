//! `TripoSR` single-image-to-3D backend.
//!
//! Architecture: DINO `ViT-B/16` image encoder -> learned triplane
//! tokens -> `Transformer1D` cross-attention backbone -> triplane
//! upsample -> `NeRF`/SDF field -> marching cubes mesh. Output is a
//! vertex-colored GLB.
//!
//! Upstream: <https://github.com/VAST-AI-Research/TripoSR> (MIT,
//! VAST-AI-Research + Stability AI).
//!
//! # Cycle resolution: trait impl lives in `blazen-llm`
//!
//! `TripoSR` is conceptually one of the
//! `blazen_llm::compute::traits::ThreeDGeneration` providers (the
//! same trait that the existing fal-proxy
//! [`crate::backends::compat::Compat3dProvider`] flow routes through).
//! Implementing that trait inside `blazen-3d` would, however, require a
//! `blazen-3d -> blazen-llm` dependency edge, and `blazen-llm` already
//! depends on `blazen-3d` via its `threed` feature (see
//! `crates/blazen-llm/Cargo.toml`). That would close a hard dep cycle
//! that cargo refuses to compile.
//!
//! To break the cycle without giving up the trait surface, this module
//! defines [`TripoSrBackend`] **here** as a plain struct wrapping a
//! loaded [`TripoSrPipeline`], and the
//! `impl ThreeDGeneration for TripoSrBackend` block lives inside
//! `blazen-llm` (`crates/blazen-llm/src/backends/triposr.rs`), which is
//! free to write the impl because it already has `blazen-3d` as an
//! optional dep through the `threed` feature.
//!
//! # Feature gating
//!
//! The backend is gated on the `triposr` cargo feature, which is OFF
//! by default. Enabling `triposr` bundles the triplane + marching-cubes
//! 3D primitives locally (`triplane.rs`, `marching_cubes.rs`) and pulls
//! in `candle-core` (the tensor runtime used by every native Blazen ML
//! backend) plus `isosurface` (mesh extraction).

mod image_encoder;
mod marching_cubes;
mod nerf_field;
mod pipeline;
mod quant;
mod triplane;
mod triplane_transformer;
mod weights;

pub use pipeline::{TripoSrPipeline, TripoSrPipelineError};
pub use quant::{QuantLinear, TripoSrPrecision};

use std::path::Path;
use std::sync::Arc;

use candle_core::Device;

/// `TripoSR` single-image-to-3D backend.
///
/// Wraps a loaded [`TripoSrPipeline`] in an [`Arc`] so the backend is
/// cheap to clone and share across the `ThreeDGeneration` trait impl
/// (which lives in `blazen-llm` to avoid a dep cycle -- see module
/// docs).
///
/// Construct via [`TripoSrBackend::load_from_paths`] (synchronous, local
/// weights), [`TripoSrBackend::load_from_hf`] (async, downloads weights
/// from Hugging Face), or [`TripoSrBackend::from_pipeline`] when the
/// caller already holds a [`TripoSrPipeline`].
#[derive(Clone)]
pub struct TripoSrBackend {
    pipeline: Arc<TripoSrPipeline>,
}

impl TripoSrBackend {
    /// Construct from a pre-loaded pipeline.
    ///
    /// Useful when the caller wants to drive the pipeline lifecycle
    /// directly (e.g. tests, custom HF revisions, or hand-built fixtures)
    /// and then wrap the result in the backend surface that the
    /// `ThreeDGeneration` trait impl drives.
    #[must_use]
    pub fn from_pipeline(pipeline: TripoSrPipeline) -> Self {
        Self {
            pipeline: Arc::new(pipeline),
        }
    }

    /// Load synchronously from a local weights file/directory.
    ///
    /// `weights_path` is the directory containing the safetensors
    /// checkpoints for the `DINOv2` encoder, triplane transformer, and
    /// `NeRF` field (see [`TripoSrPipeline::load_from_paths`] for the
    /// exact layout). `precision` is the load-time weight-quantization
    /// knob ([`TripoSrPrecision::F32`] is byte-identical to the
    /// unquantized pipeline; construction sites without an explicit
    /// preference can use [`TripoSrPrecision::from_env`]).
    ///
    /// # Errors
    ///
    /// Forwards every [`TripoSrPipelineError`] variant raised by
    /// [`TripoSrPipeline::load_from_paths`].
    pub fn load_from_paths(
        weights_path: &Path,
        precision: TripoSrPrecision,
        device: &Device,
    ) -> Result<Self, TripoSrPipelineError> {
        let pipeline = TripoSrPipeline::load_from_paths(weights_path, precision, device)?;
        Ok(Self::from_pipeline(pipeline))
    }

    /// Download `TripoSR` weights from Hugging Face and load the
    /// backend.
    ///
    /// `hf_repo_id` is the HF repo (e.g. `"stabilityai/TripoSR"`).
    /// `revision` pins a specific git revision / tag / branch on the
    /// repo; `None` defaults to the repo's `main` branch. `precision`
    /// is the load-time weight-quantization knob (see
    /// [`Self::load_from_paths`]).
    ///
    /// # Errors
    ///
    /// Forwards every [`TripoSrPipelineError`] variant raised by
    /// [`TripoSrPipeline::load_from_hf`].
    pub async fn load_from_hf(
        hf_repo_id: &str,
        revision: Option<&str>,
        precision: TripoSrPrecision,
        device: &Device,
    ) -> Result<Self, TripoSrPipelineError> {
        let pipeline =
            TripoSrPipeline::load_from_hf(hf_repo_id, revision, precision, device).await?;
        Ok(Self::from_pipeline(pipeline))
    }

    /// Stable identifier for this backend, used by routing /
    /// telemetry layers.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        "triposr"
    }

    /// Direct access to the loaded pipeline for callers that don't go
    /// through the `ThreeDGeneration` trait surface (e.g. low-level
    /// integration tests, custom orchestrators).
    #[must_use]
    pub fn pipeline(&self) -> &TripoSrPipeline {
        &self.pipeline
    }
}

impl std::fmt::Debug for TripoSrBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TripoSrBackend")
            .field("id", &"triposr")
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// End-to-end identity check: load real weights and confirm the
    /// backend's stable id. Requires `TripoSR` weights to be available
    /// from Hugging Face, so it's ignored by default and opt-in via
    /// `cargo test -- --ignored`.
    #[tokio::test]
    #[ignore = "requires TripoSR weights from Hugging Face"]
    async fn triposr_id_is_stable_with_real_weights() {
        let device = Device::Cpu;
        let backend = TripoSrBackend::load_from_hf(
            "stabilityai/TripoSR",
            None,
            TripoSrPrecision::F32,
            &device,
        )
        .await
        .expect("load TripoSR weights");
        assert_eq!(backend.id(), "triposr");
    }

    /// Full image -> GLB smoke body shared by the `F32` and `Q8_0`
    /// opt-in tests below.
    ///
    /// Set `TRIPOSR_WEIGHTS` to a local `model.safetensors`
    /// (or `model.ckpt`) and `TRIPOSR_TEST_IMAGE` to an RGB(A) image.
    /// `TRIPOSR_MC_RES` overrides the marching-cubes grid resolution
    /// (default 128). Runs on Metal when available, else CPU.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn smoke_generates_glb(precision: TripoSrPrecision) {
        use std::path::PathBuf;

        let weights = std::env::var("TRIPOSR_WEIGHTS")
            .unwrap_or_else(|_| "/tmp/triposr_model.safetensors".to_string());
        let image_path = std::env::var("TRIPOSR_TEST_IMAGE")
            .unwrap_or_else(|_| "/tmp/triposr_chair.png".to_string());
        let res: usize = std::env::var("TRIPOSR_MC_RES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);

        let device = Device::new_metal(0).unwrap_or(Device::Cpu);
        eprintln!("[smoke] device={device:?} weights={weights} res={res} precision={precision:?}");

        let started = std::time::Instant::now();
        let backend = TripoSrBackend::load_from_paths(&PathBuf::from(&weights), precision, &device)
            .expect("load TripoSR weights");
        eprintln!("[smoke] weights loaded in {:?}", started.elapsed());

        // Decode image, composite any alpha over 0.5 gray (TripoSR's
        // expected background), produce interleaved RGB bytes.
        let dyn_img = image::open(&image_path).expect("open test image");
        let rgba = dyn_img.to_rgba8();
        let (w, h) = (rgba.width(), rgba.height());
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for px in rgba.pixels() {
            let a = f32::from(px[3]) / 255.0;
            for c in 0..3 {
                let fg = f32::from(px[c]) / 255.0;
                let blended = fg * a + 0.5 * (1.0 - a);
                rgb.push((blended * 255.0).round().clamp(0.0, 255.0) as u8);
            }
        }

        let t0 = std::time::Instant::now();
        let glb = backend
            .pipeline()
            .image_to_glb(&rgb, w, h, res)
            .expect("image_to_glb");
        eprintln!(
            "[smoke] mesh generated in {:?}, glb={} bytes",
            t0.elapsed(),
            glb.len()
        );

        // Parse the GLB: header + JSON chunk -> accessor counts + bounds.
        assert!(glb.len() > 28, "glb too short");
        assert_eq!(&glb[0..4], b"glTF", "bad GLB magic");
        let total = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, glb.len(), "GLB header length mismatch");
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("parse glTF JSON");

        let pos = &json["accessors"][0];
        let idx = &json["accessors"][2];
        let vertex_count = pos["count"].as_u64().unwrap();
        let index_count = idx["count"].as_u64().unwrap();
        let min = pos["min"].as_array().unwrap();
        let max = pos["max"].as_array().unwrap();
        eprintln!(
            "[smoke] vertices={vertex_count} faces={} bounds min={min:?} max={max:?}",
            index_count / 3
        );

        assert!(
            vertex_count > 100,
            "expected a non-trivial mesh, got {vertex_count} verts"
        );
        assert!(
            index_count >= 3 && index_count.is_multiple_of(3),
            "bad index count {index_count}"
        );
        for (lo, hi) in min.iter().zip(max.iter()) {
            let lo = lo.as_f64().unwrap();
            let hi = hi.as_f64().unwrap();
            assert!(hi > lo, "degenerate bounds");
            assert!(lo >= -1.0 && hi <= 1.0, "bounds outside radius: {lo}..{hi}");
        }
    }

    /// Dense-`F32` image -> GLB smoke against the real checkpoint
    /// (byte-identical to the pre-quantization pipeline).
    #[test]
    #[ignore = "requires local TripoSR weights + image; run manually"]
    fn triposr_metal_smoke_generates_glb() {
        smoke_generates_glb(TripoSrPrecision::F32);
    }

    /// Quantized (`Q8_0` weights) image -> GLB smoke against the real
    /// checkpoint: proves the quantized pipeline still produces a valid,
    /// non-degenerate mesh.
    #[test]
    #[ignore = "requires local TripoSR weights + image; run manually"]
    fn triposr_q8_smoke_generates_glb() {
        smoke_generates_glb(TripoSrPrecision::Q8_0);
    }
}
