//! Weight-only GGUF-block quantization for the `TripoSR` linears.
//!
//! [`QuantLinear`] mirrors `candle_nn::Linear`'s `forward` contract but
//! can hold its weight as an upstream
//! [`candle_core::quantized::QMatMul`] built via
//! [`candle_core::quantized::QTensor::quantize`] at load time. The
//! mechanism is strictly "quantize-at-load, dequant-on-matmul": weights
//! are stored in a GGUF block format (`Q8_0` / `Q4_0`) and every
//! forward runs through candle's public quantized matmul kernels, while
//! activations and biases stay dense `F32`.
//!
//! [`TripoSrPrecision`] is the load-time knob that threads from
//! [`super::TripoSrBackend::load_from_paths`] /
//! [`super::TripoSrBackend::load_from_hf`] down into every sub-module
//! (`ViT` encoder, triplane transformer, `NeRF` field). With
//! [`TripoSrPrecision::F32`] (the default) each wrapper stores the raw
//! dense `Linear` and behaviour is byte-identical to the unquantized
//! pipeline.
//!
//! Everything here builds exclusively on the **upstream**
//! `candle_core::quantized` public API — this crate is published to
//! crates.io and must not (and does not) reference any private
//! quantization crate.

#![cfg(feature = "triposr")]
// Prose cites upstream PascalCase / GGUF dtype names (TripoSR, Q8_0,
// VarBuilder, ...) heavily; mirror the sibling modules' allow instead of
// backticking every mention.
#![allow(clippy::doc_markdown)]

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use candle_nn::Linear;
use serde::{Deserialize, Serialize};

/// Environment variable read by [`TripoSrPrecision::from_env`].
pub const PRECISION_ENV_VAR: &str = "BLAZEN_TRIPOSR_PRECISION";

/// Load-time weight precision for the `TripoSR` pipeline linears.
///
/// Serialises as lowercase (`"f32"` / `"q8_0"` / `"q4_0"`) so it
/// round-trips through JSON `parameters` objects and environment
/// variables with the same spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TripoSrPrecision {
    /// Dense `f32` weights — byte-identical to the unquantized pipeline.
    #[default]
    F32,
    /// GGUF `Q8_0` block quantization (~8.5 bits/weight, near-lossless;
    /// the deployable default when quantizing).
    Q8_0,
    /// GGUF `Q4_0` block quantization (~4.5 bits/weight).
    Q4_0,
}

impl TripoSrPrecision {
    /// The GGUF dtype weights are quantized to, or `None` for the dense
    /// [`TripoSrPrecision::F32`] passthrough.
    #[must_use]
    pub const fn ggml_dtype(self) -> Option<GgmlDType> {
        match self {
            Self::F32 => None,
            Self::Q8_0 => Some(GgmlDType::Q8_0),
            Self::Q4_0 => Some(GgmlDType::Q4_0),
        }
    }

    /// Read the precision from the [`PRECISION_ENV_VAR`]
    /// (`BLAZEN_TRIPOSR_PRECISION`) environment variable.
    ///
    /// Accepts `f32`, `q8_0`, and `q4_0` (case-insensitive). Unset or
    /// unrecognised values fall back to the [`TripoSrPrecision::F32`]
    /// default so construction sites never fail on a bad env value.
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var(PRECISION_ENV_VAR)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_default()
    }
}

impl std::str::FromStr for TripoSrPrecision {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "q8_0" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            other => Err(format!(
                "unknown TripoSR precision {other:?}; expected one of f32, q8_0, q4_0"
            )),
        }
    }
}

/// A linear layer whose weight is either the raw dense
/// [`candle_nn::Linear`] or a GGUF-block-quantized
/// [`candle_core::quantized::QMatMul`] with a dense `F32` bias.
///
/// Construct with [`QuantLinear::from_linear`]; `forward` has the same
/// signature and bias semantics as `candle_nn::Linear::forward`, so
/// call sites swap in without body changes.
#[derive(Debug)]
pub enum QuantLinear {
    /// Dense passthrough — behaviour is byte-identical to the wrapped
    /// `candle_nn::Linear`.
    Dense(Linear),
    /// Weight-only quantized path: `y = QMatMul(x) + bias`.
    Quantized {
        /// Quantized weight matmul (dequant-on-matmul via candle's
        /// public kernels).
        matmul: QMatMul,
        /// Dense `F32` bias, broadcast-added after the matmul.
        bias: Option<Tensor>,
        /// On-device byte footprint of the quantized weight storage,
        /// captured at construction (`QTensor::storage_size_in_bytes`).
        weight_bytes: usize,
    },
}

impl QuantLinear {
    /// Wrap a dense linear, quantizing its weight per `precision`.
    ///
    /// GGUF block formats pack the **last** (input) dimension in fixed
    /// blocks — `Q8_0` and `Q4_0` both use 32-wide blocks — so a weight
    /// whose input dim is not a multiple of the block size cannot be
    /// quantized to either format. Such layers (e.g. the `NeRF` first
    /// layer's `3 * 40 = 120` input) stay dense `F32`; this per-tensor
    /// fallback keeps the load infallible across the whole pipeline
    /// while every block-compatible linear still quantizes.
    ///
    /// # Errors
    ///
    /// Returns the underlying [`candle_core::Error`] when the weight is
    /// not a rank-2 tensor or the quantization kernel itself fails.
    pub fn from_linear(
        linear: Linear,
        precision: TripoSrPrecision,
    ) -> Result<Self, candle_core::Error> {
        let Some(dtype) = precision.ggml_dtype() else {
            return Ok(Self::Dense(linear));
        };
        let (_out_dim, in_dim) = linear.weight().dims2()?;
        if !in_dim.is_multiple_of(dtype.block_size()) {
            // No GGUF block dtype with a different block size would
            // rescue this tensor (Q8_0 and Q4_0 share block size 32),
            // so keep it dense rather than erroring the whole load.
            return Ok(Self::Dense(linear));
        }
        let qtensor = QTensor::quantize(linear.weight(), dtype)?;
        let weight_bytes = qtensor.storage_size_in_bytes();
        let matmul = QMatMul::from_qtensor(qtensor)?;
        Ok(Self::Quantized {
            matmul,
            bias: linear.bias().cloned(),
            weight_bytes,
        })
    }

    /// Apply the layer: `x @ W^T + b`, matching
    /// `candle_nn::Linear::forward` semantics on both arms.
    ///
    /// # Errors
    ///
    /// Returns the underlying [`candle_core::Error`] from the dense or
    /// quantized matmul / bias broadcast.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        match self {
            Self::Dense(linear) => linear.forward(x),
            Self::Quantized { matmul, bias, .. } => {
                // The quantized matmul kernels require a contiguous
                // input; `contiguous()` is a cheap clone when the
                // layout already is.
                let y = matmul.forward(&x.contiguous()?)?;
                match bias {
                    Some(b) => y.broadcast_add(b),
                    None => Ok(y),
                }
            }
        }
    }

    /// The device the layer's weight lives on.
    #[must_use]
    pub fn device(&self) -> Device {
        match self {
            Self::Dense(linear) => linear.weight().device().clone(),
            Self::Quantized { matmul, .. } => match matmul {
                QMatMul::QTensor(qt) => qt.device(),
                QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t.device().clone(),
            },
        }
    }

    /// On-device byte footprint of the weight storage: the quantized
    /// block-storage size for the quantized arm, `elem_count * dtype
    /// size` for the dense arm. Lets fit tests assert the quantization
    /// actually shrank the weights.
    #[must_use]
    pub fn quantized_bytes(&self) -> usize {
        match self {
            Self::Dense(linear) => {
                let w = linear.weight();
                w.elem_count() * w.dtype().size_in_bytes()
            }
            Self::Quantized { weight_bytes, .. } => *weight_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metal when the `triposr-metal` feature is on (this is the
    /// device-capable path exercised on the Metal gate), CPU otherwise.
    fn test_device() -> Device {
        if cfg!(feature = "triposr-metal") {
            Device::new_metal(0).unwrap_or(Device::Cpu)
        } else {
            Device::Cpu
        }
    }

    /// Deterministic pseudo-random tensor (sin sweep in `[-1, 1]`) so
    /// parity thresholds are stable across runs and machines.
    fn deterministic_tensor(rows: usize, cols: usize, seed: f32, dev: &Device) -> Tensor {
        #[allow(clippy::cast_precision_loss)]
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32).mul_add(0.37, seed)).sin())
            .collect();
        Tensor::from_vec(data, (rows, cols), dev).expect("build deterministic tensor")
    }

    fn deterministic_linear(out_dim: usize, in_dim: usize, dev: &Device) -> Linear {
        let weight = deterministic_tensor(out_dim, in_dim, 0.0, dev);
        let bias = deterministic_tensor(1, out_dim, 1.3, dev)
            .flatten_all()
            .expect("flatten bias");
        Linear::new(weight, Some(bias))
    }

    fn cosine(a: &Tensor, b: &Tensor) -> f32 {
        let a = a
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .expect("flatten a");
        let b = b
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .expect("flatten b");
        assert_eq!(a.len(), b.len(), "cosine over mismatched lengths");
        let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb)
    }

    /// Run one dense-vs-quantized parity check and return
    /// `(cosine, quantized_bytes, dense_bytes)`.
    fn parity(precision: TripoSrPrecision) -> (f32, usize, usize) {
        let dev = test_device();
        let linear = deterministic_linear(768, 768, &dev);
        let dense_bytes = linear.weight().elem_count() * 4;
        let x = deterministic_tensor(4, 768, 2.7, &dev);

        let reference = linear.forward(&x).expect("dense forward");
        let quantized = QuantLinear::from_linear(linear, precision).expect("quantize linear");
        assert!(
            matches!(quantized, QuantLinear::Quantized { .. }),
            "768-wide linear must take the quantized arm for {precision:?}"
        );
        let got = quantized.forward(&x).expect("quantized forward");
        assert_eq!(got.dims(), reference.dims());
        let cos = cosine(&got, &reference);
        let q_bytes = quantized.quantized_bytes();
        #[allow(clippy::cast_precision_loss)]
        let ratio = q_bytes as f32 / dense_bytes as f32;
        eprintln!(
            "[parity] precision={precision:?} device={dev:?} cosine={cos} \
             bytes={q_bytes}/{dense_bytes} (ratio {ratio:.4})"
        );
        (cos, q_bytes, dense_bytes)
    }

    #[test]
    fn quant_linear_q8_parity() {
        let (cos, q_bytes, dense_bytes) = parity(TripoSrPrecision::Q8_0);
        assert!(cos >= 0.999, "Q8_0 cosine {cos} below the 0.999 floor");
        #[allow(clippy::cast_precision_loss)]
        let ratio = q_bytes as f32 / dense_bytes as f32;
        assert!(
            ratio < 0.30,
            "Q8_0 bytes {q_bytes} not < 0.30x dense {dense_bytes} (ratio {ratio})"
        );
    }

    #[test]
    fn quant_linear_q4_parity() {
        let (cos, q_bytes, dense_bytes) = parity(TripoSrPrecision::Q4_0);
        assert!(cos >= 0.97, "Q4_0 cosine {cos} below the 0.97 floor");
        #[allow(clippy::cast_precision_loss)]
        let ratio = q_bytes as f32 / dense_bytes as f32;
        assert!(
            ratio < 0.16,
            "Q4_0 bytes {q_bytes} not < 0.16x dense {dense_bytes} (ratio {ratio})"
        );
    }

    #[test]
    fn f32_precision_is_dense_passthrough() {
        let dev = test_device();
        let linear = deterministic_linear(64, 64, &dev);
        let x = deterministic_tensor(2, 64, 0.5, &dev);
        let reference = linear.forward(&x).expect("dense forward");

        let wrapped =
            QuantLinear::from_linear(linear, TripoSrPrecision::F32).expect("wrap dense linear");
        assert!(matches!(wrapped, QuantLinear::Dense(_)));
        assert_eq!(wrapped.quantized_bytes(), 64 * 64 * 4);
        let got = wrapped.forward(&x).expect("wrapped forward");
        // Same Linear object, same kernel: bit-identical output.
        assert_eq!(
            got.flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .expect("flatten got"),
            reference
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .expect("flatten reference"),
        );
    }

    #[test]
    fn q4_falls_back_when_in_not_multiple_of_32() {
        let dev = test_device();
        // The NeRF-head shape class: input dim 4 is not a multiple of
        // the 32-wide GGUF block, so the layer must stay dense.
        let linear = deterministic_linear(8, 4, &dev);
        let x = deterministic_tensor(3, 4, 0.9, &dev);
        let wrapped = QuantLinear::from_linear(linear, TripoSrPrecision::Q4_0)
            .expect("fallback must not error");
        assert!(
            matches!(wrapped, QuantLinear::Dense(_)),
            "in=4 layer must fall back to the dense arm"
        );
        assert_eq!(wrapped.quantized_bytes(), 8 * 4 * 4);
        let y = wrapped.forward(&x).expect("fallback forward");
        assert_eq!(y.dims(), &[3, 8]);
    }

    #[test]
    fn precision_ggml_dtype_map() {
        assert_eq!(TripoSrPrecision::F32.ggml_dtype(), None);
        assert_eq!(TripoSrPrecision::Q8_0.ggml_dtype(), Some(GgmlDType::Q8_0));
        assert_eq!(TripoSrPrecision::Q4_0.ggml_dtype(), Some(GgmlDType::Q4_0));
        assert_eq!(TripoSrPrecision::default(), TripoSrPrecision::F32);
    }

    #[test]
    fn precision_serde_roundtrip() {
        for (prec, json) in [
            (TripoSrPrecision::F32, "\"f32\""),
            (TripoSrPrecision::Q8_0, "\"q8_0\""),
            (TripoSrPrecision::Q4_0, "\"q4_0\""),
        ] {
            assert_eq!(serde_json::to_string(&prec).expect("serialize"), json);
            let back: TripoSrPrecision = serde_json::from_str(json).expect("deserialize");
            assert_eq!(back, prec);
        }
    }

    #[test]
    fn precision_parses_env_style_strings() {
        // `from_env` delegates to `FromStr`; exercise the parser
        // directly so the test never mutates process-global env state.
        assert_eq!("f32".parse(), Ok(TripoSrPrecision::F32));
        assert_eq!("q8_0".parse(), Ok(TripoSrPrecision::Q8_0));
        assert_eq!("Q4_0".parse(), Ok(TripoSrPrecision::Q4_0));
        assert_eq!(" q8_0 ".parse(), Ok(TripoSrPrecision::Q8_0));
        assert!("q5_k".parse::<TripoSrPrecision>().is_err());
    }
}
