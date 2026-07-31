//! EnCodec neural audio codec wrapper.
//!
//! Wraps [`candle_transformers::models::encodec::Model`] with a friendlier
//! API: load weights from Hugging Face Hub on demand, then `encode_pcm` /
//! `decode_tokens` against `&[f32]` / `&[u32]` slices instead of raw
//! candle tensors.
//!
//! The crate's default checkpoint is `facebook/encodec_24khz` (24 kHz
//! mono). The upstream `candle_transformers` [`Config::default()`] picks
//! the highest entry in `target_bandwidths` (24 kbps), which yields
//! **32 codebooks** of 1024 entries each at a 75 Hz frame rate (computed
//! as `1000 * 24.0 / (75 * 10) = 32`). Both the encoder and decoder run
//! on the device picked by [`pick_device`]; CUDA / Metal are used
//! automatically when the matching cargo feature is enabled.
//!
//! Adapted from the official `candle-examples/examples/encodec/main.rs`
//! reference and the previous home of this code in
//! `crates/blazen-audio-candle/src/encodec.rs`.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use blazen_audio::AudioBackend;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::encodec as upstream;
use serde::{Deserialize, Serialize};
use tokio::sync::OnceCell;

use crate::error::{CodecError, Result};
use crate::traits::CodecBackend;

// ---------------------------------------------------------------------------
// Config / device helpers
// ---------------------------------------------------------------------------

/// User-facing config for the [`EncodecBackend`] wrapper.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodecConfig {
    /// Hugging Face Hub repo identifier (default: `facebook/encodec_24khz`).
    pub hf_repo: String,
    /// Safetensors filename inside the repo (default: `model.safetensors`).
    pub weights_filename: String,
    /// Force CPU even when CUDA/Metal features are enabled.
    pub cpu_only: bool,
    /// Optional override for the hf-hub cache directory. `None` falls back
    /// to the default cache (`~/.cache/huggingface/hub`).
    pub cache_dir: Option<PathBuf>,
}

impl Default for EncodecConfig {
    fn default() -> Self {
        Self {
            hf_repo: "facebook/encodec_24khz".to_string(),
            weights_filename: "model.safetensors".to_string(),
            cpu_only: false,
            cache_dir: None,
        }
    }
}

/// Pick the best available candle [`Device`] honoring [`EncodecConfig::cpu_only`].
///
/// Falls back to [`Device::Cpu`] silently if the requested accelerator is
/// unavailable.
fn pick_device(cpu_only: bool) -> Device {
    if cpu_only {
        return Device::Cpu;
    }
    #[cfg(feature = "cuda")]
    {
        // Guard cudarc's panic-on-missing-driver: only probe CUDA when the
        // driver library actually loads, else fall through to Metal/CPU.
        if blazen_net::cuda_driver_available()
            && let Ok(dev) = Device::new_cuda(0)
        {
            return dev;
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return dev;
        }
    }
    Device::Cpu
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Loaded EnCodec model + its device.
struct LoadedModel {
    inner: upstream::Model,
    device: Device,
    /// Sampling rate baked into the config (Hz).
    sample_rate: u32,
    /// Number of residual-vector-quantizer codebooks the upstream `Config`
    /// resolves to at its selected target bandwidth. Cached at load time
    /// because the upstream method is private.
    num_codebooks: usize,
}

/// Replicate the upstream private `Config::num_quantizers()` calculation so
/// callers can read the codebook count without holding a loaded model.
///
/// Mirrors `candle_transformers::models::encodec::Config::num_quantizers`
/// (private in upstream): selects the **last** entry of `target_bandwidths`
/// (the highest, kbps), multiplies by 1000 to get bits/s, then divides by
/// `frame_rate * 10` (10 bits per codebook entry at codebook size 1024).
///
/// For the upstream `Config::default()` this yields
/// `1000 * 24.0 / (75 * 10) = 32`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn config_num_codebooks(cfg: &upstream::Config) -> usize {
    let last_bw = cfg.target_bandwidths.last().copied().unwrap_or(24.0_f64);
    let hop_length: usize = cfg.upsampling_ratios.iter().product();
    // `frame_rate = sampling_rate.div_ceil(hop_length)`; guard against a
    // degenerate config with zero upsampling ratios.
    let frame_rate = if hop_length == 0 {
        1
    } else {
        cfg.sampling_rate.div_ceil(hop_length)
    };
    let bits_per_second = 1000.0_f64 * last_bw;
    let denom = frame_rate.saturating_mul(10).max(1);
    (bits_per_second as usize) / denom
}

/// EnCodec backend. Cheap to construct (no I/O); the model is lazily
/// loaded on the first `encode_pcm` / `decode_tokens` / `load` call.
pub struct EncodecBackend {
    id: String,
    config: EncodecConfig,
    loaded: Arc<OnceCell<LoadedModel>>,
}

impl std::fmt::Debug for EncodecBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodecBackend")
            .field("id", &self.id)
            .field("config", &self.config)
            .field("loaded", &self.loaded.initialized())
            .finish()
    }
}

impl EncodecBackend {
    /// Construct a new backend with the given config. Does not load weights.
    #[must_use]
    pub fn new(config: EncodecConfig) -> Self {
        let id = format!("encodec:{}", config.hf_repo);
        Self {
            id,
            config,
            loaded: Arc::new(OnceCell::new()),
        }
    }

    /// Construct using the default `facebook/encodec_24khz` config.
    #[must_use]
    pub fn default_24khz() -> Self {
        Self::new(EncodecConfig::default())
    }

    /// Borrow the config.
    #[must_use]
    pub fn config(&self) -> &EncodecConfig {
        &self.config
    }

    /// Get the model's sample rate. Returns `None` until the model is
    /// loaded.
    #[must_use]
    pub fn sample_rate_loaded(&self) -> Option<u32> {
        self.loaded.get().map(|m| m.sample_rate)
    }

    /// Lazily load weights from the Hugging Face Hub.
    async fn ensure_loaded(&self) -> Result<&LoadedModel> {
        self.loaded
            .get_or_try_init(|| async { self.load_inner().await })
            .await
    }

    async fn load_inner(&self) -> Result<LoadedModel> {
        let repo = self.config.hf_repo.clone();
        let filename = self.config.weights_filename.clone();
        let cache_dir = self.config.cache_dir.clone();

        // hf-hub's async API is callback-heavy; the canonical pattern in
        // candle-examples is to spawn-blocking the sync API instead. The
        // sync API blocks on the runtime's IO thread, so we offload it to
        // a blocking worker explicitly.
        let weights_path = tokio::task::spawn_blocking(move || -> Result<PathBuf> {
            let mut builder = hf_hub::api::sync::ApiBuilder::new();
            if let Some(dir) = cache_dir {
                builder = builder.with_cache_dir(dir);
            }
            let api = builder.build().map_err(|e| CodecError::HfHub {
                repo: repo.clone(),
                source: std::io::Error::other(e.to_string()),
            })?;
            api.model(repo.clone())
                .get(&filename)
                .map_err(|e| CodecError::HfHub {
                    repo,
                    source: std::io::Error::other(e.to_string()),
                })
        })
        .await
        .map_err(|e| CodecError::other(format!("blocking task join failed: {e}")))??;

        let device = pick_device(self.config.cpu_only);
        let cfg = upstream::Config::default();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let sample_rate = cfg.sampling_rate as u32;
        let num_codebooks = config_num_codebooks(&cfg);

        // SAFETY: candle's `from_mmaped_safetensors` requires `unsafe`
        // because the safetensors file must outlive the mmap and the file
        // contents must not change underneath us. We pass a PathBuf rooted
        // in the hf-hub cache whose contents are immutable by convention.
        #[allow(unsafe_code)]
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::F32, &device)
                .map_err(CodecError::from)?
        };
        let inner = upstream::Model::new(&cfg, vb).map_err(CodecError::from)?;

        Ok(LoadedModel {
            inner,
            device,
            sample_rate,
            num_codebooks,
        })
    }
}

#[async_trait]
impl AudioBackend for EncodecBackend {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_kind(&self) -> &'static str {
        "codec"
    }

    async fn load(&self) -> std::result::Result<(), blazen_audio::AudioError> {
        self.ensure_loaded()
            .await
            .map_err(blazen_audio::AudioError::from)?;
        Ok(())
    }

    async fn is_loaded(&self) -> bool {
        self.loaded.initialized()
    }
}

#[async_trait]
impl CodecBackend for EncodecBackend {
    /// Encode mono PCM samples (`f32` in `[-1.0, 1.0]`) into discrete
    /// EnCodec codebook tokens.
    ///
    /// The input sample rate must match the model's native sample rate
    /// (24 kHz for the default checkpoint). Resample upstream if needed.
    ///
    /// Returns a flat token vector laid out as
    /// `[codebook_0_t0, codebook_0_t1, ..., codebook_1_t0, ...]` — the
    /// caller can reshape with `tokens.len() / num_codebooks` once they
    /// know the codebook count for their config.
    async fn encode_pcm(&self, samples: &[f32], sample_rate: u32) -> Result<Vec<u32>> {
        if samples.is_empty() {
            return Err(CodecError::invalid_input("PCM input is empty"));
        }
        let model = self.ensure_loaded().await?;
        if sample_rate != model.sample_rate {
            return Err(CodecError::invalid_input(format!(
                "expected sample rate {} Hz, got {} Hz -- resample first",
                model.sample_rate, sample_rate
            )));
        }

        // Shape: [1 (batch), 1 (channels), seqlen]
        let xs = Tensor::from_slice(samples, (1, 1, samples.len()), &model.device)
            .map_err(CodecError::from)?;
        let codes = model.inner.encode(&xs).map_err(CodecError::from)?;

        // `codes` shape: [batch, codebooks, seqlen]. Flatten batch + codebook +
        // seqlen into a single vector of u32 tokens.
        let codes = codes
            .i(0)
            .map_err(CodecError::from)?
            .flatten_all()
            .map_err(CodecError::from)?;
        codes.to_vec1::<u32>().map_err(CodecError::from)
    }

    /// Decode codebook tokens back into mono PCM samples.
    ///
    /// `tokens` must be a flat row-major `[codebooks * seqlen]` vector
    /// (the layout returned by [`Self::encode_pcm`]) with
    /// `num_codebooks` equal to the model's quantizer count
    /// (32 for `encodec_24khz` at the upstream `Config::default()`'s
    /// 24 kbps target bandwidth — call [`Self::num_codebooks`] to read the
    /// authoritative value instead of hardcoding).
    async fn decode_tokens(&self, tokens: &[u32], num_codebooks: usize) -> Result<Vec<f32>> {
        if num_codebooks == 0 {
            return Err(CodecError::invalid_input("num_codebooks must be > 0"));
        }
        if tokens.is_empty() || !tokens.len().is_multiple_of(num_codebooks) {
            return Err(CodecError::invalid_input(format!(
                "token count {} is not a positive multiple of num_codebooks {}",
                tokens.len(),
                num_codebooks
            )));
        }
        let model = self.ensure_loaded().await?;

        let seqlen = tokens.len() / num_codebooks;
        let codes = Tensor::from_slice(tokens, (1, num_codebooks, seqlen), &model.device)
            .map_err(CodecError::from)?;
        let audio = model.inner.decode(&codes).map_err(CodecError::from)?;
        // `audio` shape: [batch, channels, seqlen]; squeeze and flatten.
        let audio = audio
            .i(0)
            .map_err(CodecError::from)?
            .i(0)
            .map_err(CodecError::from)?
            .flatten_all()
            .map_err(CodecError::from)?;
        audio.to_vec1::<f32>().map_err(CodecError::from)
    }

    fn sample_rate(&self) -> u32 {
        // Returns the *config* sample rate even when not yet loaded — the
        // upstream `Config::default()` is 24 kHz.
        self.sample_rate_loaded().unwrap_or(24_000)
    }

    fn num_codebooks(&self) -> usize {
        // Authoritative once the model is loaded: cached from the upstream
        // `Config`'s (private) `num_quantizers()` calculation. Pre-load we
        // derive the same value from `upstream::Config::default()` so the
        // pre/post-load values agree for the default checkpoint.
        if let Some(model) = self.loaded.get() {
            model.num_codebooks
        } else {
            config_num_codebooks(&upstream::Config::default())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_24khz_repo() {
        let cfg = EncodecConfig::default();
        assert_eq!(cfg.hf_repo, "facebook/encodec_24khz");
        assert_eq!(cfg.weights_filename, "model.safetensors");
        assert!(!cfg.cpu_only);
        assert!(cfg.cache_dir.is_none());
    }

    #[test]
    fn default_24khz_constructor_matches_default_config() {
        let backend = EncodecBackend::default_24khz();
        assert_eq!(backend.config().hf_repo, "facebook/encodec_24khz");
        // No weights loaded yet — sample_rate and num_codebooks fall back to
        // the upstream `Config::default()`. At the default 24 kbps target
        // bandwidth this yields 32 codebooks (1000 * 24 / (75 * 10)).
        assert_eq!(CodecBackend::sample_rate(&backend), 24_000);
        assert_eq!(CodecBackend::num_codebooks(&backend), 32);
        assert!(backend.sample_rate_loaded().is_none());
    }

    #[test]
    fn config_num_codebooks_matches_default_24kbps() {
        // Sanity-check our local replica of the upstream private
        // `Config::num_quantizers()` formula: at the stock `Config::default()`
        // it must resolve to 32 (24 kbps / (75 Hz frame rate * 10 bits)).
        let cfg = upstream::Config::default();
        assert_eq!(config_num_codebooks(&cfg), 32);
    }

    #[test]
    fn id_includes_repo_name() {
        let backend = EncodecBackend::default_24khz();
        assert_eq!(backend.id(), "encodec:facebook/encodec_24khz");
        assert_eq!(backend.provider_kind(), "codec");
    }

    #[tokio::test]
    async fn encode_rejects_empty_pcm() {
        let backend = EncodecBackend::default_24khz();
        let err = backend.encode_pcm(&[], 24_000).await.unwrap_err();
        match err {
            CodecError::InvalidInput(msg) => assert!(msg.contains("empty")),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn decode_rejects_misaligned_tokens() {
        let backend = EncodecBackend::default_24khz();
        // 5 tokens cannot be reshaped as 4 codebooks × n.
        let err = backend
            .decode_tokens(&[1, 2, 3, 4, 5], 4)
            .await
            .unwrap_err();
        match err {
            CodecError::InvalidInput(msg) => {
                assert!(msg.contains("multiple"));
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn decode_rejects_zero_codebooks() {
        let backend = EncodecBackend::default_24khz();
        let err = backend.decode_tokens(&[1, 2, 3], 0).await.unwrap_err();
        match err {
            CodecError::InvalidInput(msg) => assert!(msg.contains("num_codebooks")),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn is_loaded_starts_false() {
        let backend = EncodecBackend::default_24khz();
        assert!(!AudioBackend::is_loaded(&backend).await);
    }

    // Live-models test: round-trip a 1-second sine wave at 24 kHz
    // through the real `facebook/encodec_24khz` checkpoint. Gated
    // because it fetches ~90 MB of safetensors weights on first run.
    #[cfg(feature = "live-models")]
    #[tokio::test]
    async fn live_round_trip_sine_wave_24khz() {
        let backend = EncodecBackend::default_24khz();
        AudioBackend::load(&backend)
            .await
            .expect("load default 24 kHz EnCodec weights");

        let sample_rate = backend.sample_rate_loaded().expect("loaded sample rate");
        assert_eq!(sample_rate, 24_000);

        // 1 second of a 440 Hz sine wave at 24 kHz, mono, amplitude 0.5.
        // The cast-precision-loss allow is fine here: `i` runs over
        // [0, 24_000) which is well within f32's exact-integer range
        // (<= 2^23 ≈ 1.6e7).
        let len = 24_000usize;
        let mut pcm: Vec<f32> = Vec::with_capacity(len);
        for i in 0..len {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f32 / 24_000.0;
            pcm.push(0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
        }

        let codes = backend
            .encode_pcm(&pcm, 24_000)
            .await
            .expect("encode 24 kHz sine wave");
        assert!(!codes.is_empty(), "encoded codes must not be empty");

        let num_codebooks = CodecBackend::num_codebooks(&backend);
        let decoded = backend
            .decode_tokens(&codes, num_codebooks)
            .await
            .expect("decode EnCodec codes");
        assert!(!decoded.is_empty(), "decoded PCM must not be empty");
        for s in &decoded {
            assert!(s.is_finite(), "decoded sample must be finite, got {s}");
        }
        // EnCodec is windowed; small drift on either side is normal.
        let tolerance = 2048usize;
        let diff = decoded.len().abs_diff(len);
        assert!(
            diff <= tolerance,
            "decoded len {} differs from input len {len} by more than {tolerance}",
            decoded.len()
        );
    }

    /// Best zero-mean Pearson correlation of `b` against `a` over a small
    /// lag search (the EnCodec conv encoder/decoder introduces a group
    /// delay, so a strict zero-lag compare understates fidelity).
    #[cfg(any(test, feature = "encodec"))]
    // Signal-alignment index math: the i64<->usize casts are bounds-checked
    // (`j < 0 || j as usize >= b.len()`) and the len->f32 cast is a sample-count
    // for averaging; all intentional and safe for this correlation helper.
    #[allow(
        clippy::needless_range_loop,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn best_lag_corr_and_snr(a: &[f32], b: &[f32], max_lag: i64) -> (f32, f32) {
        let mut best_corr = f32::MIN;
        let mut best_snr = f32::MIN;
        for lag in -max_lag..=max_lag {
            // Overlapping region of `a` and lag-shifted `b`.
            let (mut sa, mut sb): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
            for i in 0..a.len() {
                let j = i as i64 + lag;
                if j < 0 || j as usize >= b.len() {
                    continue;
                }
                sa.push(a[i]);
                sb.push(b[j as usize]);
            }
            if sa.len() < 1024 {
                continue;
            }
            let n = sa.len() as f32;
            let ma = sa.iter().sum::<f32>() / n;
            let mb = sb.iter().sum::<f32>() / n;
            let mut num = 0.0f32;
            let mut da = 0.0f32;
            let mut db = 0.0f32;
            let mut noise = 0.0f32;
            let mut sig = 0.0f32;
            for (x, y) in sa.iter().zip(&sb) {
                let xc = x - ma;
                let yc = y - mb;
                num += xc * yc;
                da += xc * xc;
                db += yc * yc;
                sig += xc * xc;
                noise += (xc - yc) * (xc - yc);
            }
            let corr = if da > 0.0 && db > 0.0 {
                num / (da.sqrt() * db.sqrt())
            } else {
                0.0
            };
            let snr = if noise > 0.0 {
                10.0 * (sig / noise).log10()
            } else {
                f32::INFINITY
            };
            if corr > best_corr {
                best_corr = corr;
                best_snr = snr;
            }
        }
        (best_corr, best_snr)
    }

    /// `#[ignore]`d round-trip *quality* smoke test against the real
    /// `facebook/encodec_24khz` weights. Unlike the length-only
    /// `live_*` test above, this asserts the decoded waveform actually
    /// reconstructs the input: a 440 Hz tone must come back with high
    /// correlation and a healthy SNR (EnCodec is lossy, so not bit-exact).
    ///
    /// Run with:
    /// `cargo test -p blazen-audio-codec --features encodec encodec_quality -- --ignored --nocapture`
    #[tokio::test]
    #[ignore = "fetches ~90 MB of real EnCodec weights from Hugging Face Hub"]
    async fn encodec_quality_round_trip_snr() {
        let backend = EncodecBackend::default_24khz();
        let t0 = std::time::Instant::now();
        AudioBackend::load(&backend)
            .await
            .expect("load default 24 kHz EnCodec weights");
        let load_ms = t0.elapsed().as_millis();

        let sr = backend.sample_rate_loaded().expect("loaded sample rate");
        assert_eq!(sr, 24_000);

        // 0.5 s of a 440 Hz sine at 24 kHz, amplitude 0.5.
        let len = 12_000usize;
        let mut pcm: Vec<f32> = Vec::with_capacity(len);
        for i in 0..len {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f32 / 24_000.0;
            pcm.push(0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
        }

        let t1 = std::time::Instant::now();
        let codes = backend.encode_pcm(&pcm, 24_000).await.expect("encode");
        let enc_ms = t1.elapsed().as_millis();

        let nb = CodecBackend::num_codebooks(&backend);
        let t2 = std::time::Instant::now();
        let decoded = backend.decode_tokens(&codes, nb).await.expect("decode");
        let dec_ms = t2.elapsed().as_millis();

        let (corr, snr) = best_lag_corr_and_snr(&pcm, &decoded, 256);
        eprintln!(
            "EnCodec 24kHz round-trip: sr={sr} codebooks={nb} codes={} \
             in={} out={} corr={corr:.4} snr={snr:.2}dB \
             load={load_ms}ms enc={enc_ms}ms dec={dec_ms}ms",
            codes.len(),
            pcm.len(),
            decoded.len(),
        );

        assert!(
            corr > 0.7,
            "decoded waveform correlation {corr:.4} too low — reconstruction failed"
        );
        assert!(
            snr > 3.0,
            "decoded SNR {snr:.2} dB too low — reconstruction failed"
        );
    }
}
