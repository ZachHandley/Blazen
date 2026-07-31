//! DINO ViT-B/16 image encoder for TripoSR.
//!
//! TripoSR conditions its triplane transformer on the per-token features
//! of a Hugging Face `ViTModel` loaded from `facebook/dino-vitb16` (the
//! `image_tokenizer.model.*` sub-tree of the checkpoint; see
//! `tsr/models/tokenizers/image.py`). This is the **original DINO** ViT
//! (patch 16, NOT DINOv2 / patch 14), run at the `512 x 512` conditioning
//! resolution, which gives a `32 x 32 = 1024` patch grid plus the CLS
//! token for a total of `1025` tokens of width `768`.
//!
//! The module re-implements the small slice of `ViTModel` that TripoSR
//! actually uses — patch embed, learned CLS token, **bicubic-interpolated**
//! position embeddings (`14 x 14 -> 32 x 32`, matching
//! `interpolate_pos_encoding=True`), 12 pre-norm transformer blocks, and
//! the trailing LayerNorm — and returns the full `last_hidden_state`
//! `(1, 1025, 768)` used as cross-attention context by the backbone.

// `load` (single-file safetensors entry point) and a couple of accessors
// are part of the stable backend surface but are not exercised by the
// pipeline's `load_from_var_builder` path; keep them without tripping the
// dead-code lint, matching the sibling `weights` / `pipeline` modules.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::needless_pass_by_value
)]

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, LayerNorm, VarBuilder, conv2d, layer_norm, linear};
use thiserror::Error;

use super::quant::{QuantLinear, TripoSrPrecision};

/// Side length (px) of the conditioning image fed to the ViT.
/// `512 = 32 * 16`, giving a `32 x 32` patch grid at `PATCH_SIZE = 16`.
pub const DINO_INPUT_SIZE: usize = 512;
/// ViT patch edge length in pixels (DINO ViT-B/16).
pub const PATCH_SIZE: usize = 16;
/// Transformer hidden width (`dino-vitb16`).
pub const HIDDEN_DIM: usize = 768;
/// Number of transformer blocks.
pub const NUM_LAYERS: usize = 12;
/// Number of attention heads.
pub const NUM_HEADS: usize = 12;
/// MLP inner width (`4 * HIDDEN_DIM`).
pub const INTERMEDIATE_DIM: usize = 3072;
/// Edge length of the pretrained position-embedding grid
/// (`sqrt(197 - 1) = 14`).
pub const BASE_POS_GRID: usize = 14;

/// Per-channel ImageNet mean used by the TripoSR image tokenizer.
pub const IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// Per-channel ImageNet standard deviation used by the TripoSR image
/// tokenizer.
pub const IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Errors raised while loading or running the TripoSR DINO image encoder.
#[derive(Debug, Error)]
pub enum TripoSrEncoderError {
    /// Filesystem error while reading the safetensors weights file.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Model construction failed (bad shapes, missing keys, …).
    #[error("model load failed: {0}")]
    ModelLoad(String),
    /// Inference / preprocessing failure surfaced from this wrapper.
    #[error("inference error: {0}")]
    Inference(String),
    /// A candle tensor operation failed.
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
}

/// One pre-norm ViT transformer block (HF `ViTLayer`).
#[derive(Debug)]
struct ViTLayer {
    ln_before: LayerNorm,
    q: QuantLinear,
    k: QuantLinear,
    v: QuantLinear,
    attn_out: QuantLinear,
    ln_after: LayerNorm,
    intermediate: QuantLinear,
    output: QuantLinear,
}

impl ViTLayer {
    fn load(vb: VarBuilder, precision: TripoSrPrecision) -> Result<Self, candle_core::Error> {
        let ln_before = layer_norm(HIDDEN_DIM, 1e-12, vb.pp("layernorm_before"))?;
        let attn = vb.pp("attention.attention");
        let q =
            QuantLinear::from_linear(linear(HIDDEN_DIM, HIDDEN_DIM, attn.pp("query"))?, precision)?;
        let k =
            QuantLinear::from_linear(linear(HIDDEN_DIM, HIDDEN_DIM, attn.pp("key"))?, precision)?;
        let v =
            QuantLinear::from_linear(linear(HIDDEN_DIM, HIDDEN_DIM, attn.pp("value"))?, precision)?;
        let attn_out = QuantLinear::from_linear(
            linear(HIDDEN_DIM, HIDDEN_DIM, vb.pp("attention.output.dense"))?,
            precision,
        )?;
        let ln_after = layer_norm(HIDDEN_DIM, 1e-12, vb.pp("layernorm_after"))?;
        let intermediate = QuantLinear::from_linear(
            linear(HIDDEN_DIM, INTERMEDIATE_DIM, vb.pp("intermediate.dense"))?,
            precision,
        )?;
        let output = QuantLinear::from_linear(
            linear(INTERMEDIATE_DIM, HIDDEN_DIM, vb.pp("output.dense"))?,
            precision,
        )?;
        Ok(Self {
            ln_before,
            q,
            k,
            v,
            attn_out,
            ln_after,
            intermediate,
            output,
        })
    }

    fn attention(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let (b, n, c) = x.dims3()?;
        let head_dim = c / NUM_HEADS;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let shape = (b, n, NUM_HEADS, head_dim);
        let q = self
            .q
            .forward(x)?
            .reshape(shape)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k
            .forward(x)?
            .reshape(shape)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v
            .forward(x)?
            .reshape(shape)?
            .transpose(1, 2)?
            .contiguous()?;
        let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let attn = candle_nn::ops::softmax(&attn, candle_core::D::Minus1)?;
        let ctx = attn.matmul(&v)?; // (b, heads, n, head_dim)
        let ctx = ctx.transpose(1, 2)?.reshape((b, n, c))?;
        self.attn_out.forward(&ctx)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let h = self.ln_before.forward(x)?;
        let h = self.attention(&h)?;
        let x = (x + h)?;
        let h = self.ln_after.forward(&x)?;
        let h = self.intermediate.forward(&h)?;
        let h = h.gelu_erf()?;
        let h = self.output.forward(&h)?;
        x + h
    }
}

/// DINO ViT-B/16 image encoder used by the TripoSR pipeline.
#[derive(Debug)]
pub struct TripoSrImageEncoder {
    patch_embed: Conv2d,
    cls_token: Tensor,
    /// Position embeddings pre-interpolated to `(1, 1025, 768)` for the
    /// `512 x 512` conditioning resolution.
    pos_embed: Tensor,
    layers: Vec<ViTLayer>,
    final_norm: LayerNorm,
    device: Device,
}

impl TripoSrImageEncoder {
    /// Load the encoder from a safetensors file rooted at
    /// `image_tokenizer.model`. `precision` selects the weight storage
    /// for every linear (see [`TripoSrPrecision`]); norms, the patch
    /// embed conv, and the learned tokens stay dense.
    #[allow(unsafe_code)]
    pub fn load(
        weights_path: &Path,
        precision: TripoSrPrecision,
        device: &Device,
    ) -> Result<Self, TripoSrEncoderError> {
        if !weights_path.exists() {
            return Err(TripoSrEncoderError::ModelLoad(format!(
                "DINO weights file does not exist: {}",
                weights_path.display()
            )));
        }
        // SAFETY: read-only mmap of an immutable checkpoint, matching the
        // standard candle-backend pattern across this workspace.
        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, device) }
                .map_err(|e| {
                    TripoSrEncoderError::ModelLoad(format!("mmap {}: {e}", weights_path.display()))
                })?;
        Self::load_from_var_builder(vb.pp("image_tokenizer").pp("model"), precision, device)
    }

    /// Load the encoder from an existing `VarBuilder` rooted at
    /// `image_tokenizer.model`. `precision` selects the weight storage
    /// for every linear (see [`TripoSrPrecision`]).
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_from_var_builder(
        vb: VarBuilder,
        precision: TripoSrPrecision,
        device: &Device,
    ) -> Result<Self, TripoSrEncoderError> {
        let conv_cfg = Conv2dConfig {
            stride: PATCH_SIZE,
            ..Default::default()
        };
        let patch_embed = conv2d(
            3,
            HIDDEN_DIM,
            PATCH_SIZE,
            conv_cfg,
            vb.pp("embeddings.patch_embeddings.projection"),
        )?;
        let cls_token = vb.get((1, 1, HIDDEN_DIM), "embeddings.cls_token")?;
        let base_tokens = BASE_POS_GRID * BASE_POS_GRID + 1;
        let raw_pos = vb.get(
            (1, base_tokens, HIDDEN_DIM),
            "embeddings.position_embeddings",
        )?;
        let pos_embed = interpolate_pos_embed(&raw_pos, device)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            layers.push(ViTLayer::load(
                vb.pp(format!("encoder.layer.{i}")),
                precision,
            )?);
        }
        let final_norm = layer_norm(HIDDEN_DIM, 1e-12, vb.pp("layernorm"))?;
        Ok(Self {
            patch_embed,
            cls_token,
            pos_embed,
            layers,
            final_norm,
            device: device.clone(),
        })
    }

    /// Encode a pre-decoded RGB image into the ViT `last_hidden_state`
    /// `(1, 1025, 768)` cross-attention context.
    ///
    /// `image_rgb` is interleaved `R, G, B` byte order at
    /// `(height, width, 3)`.
    pub fn encode(
        &self,
        image_rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Tensor, TripoSrEncoderError> {
        let input = self.preprocess(image_rgb, width, height)?;
        self.forward(&input).map_err(TripoSrEncoderError::Candle)
    }

    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor, candle_core::Error> {
        // Patch embed: (1, 3, 512, 512) -> (1, 768, 32, 32).
        let x = self.patch_embed.forward(pixel_values)?;
        let (b, c, h, w) = x.dims4()?;
        // -> (1, 1024, 768).
        let x = x.reshape((b, c, h * w))?.transpose(1, 2)?;
        // Prepend CLS token, add position embeddings.
        let cls = self.cls_token.broadcast_as((b, 1, c))?;
        let x = Tensor::cat(&[&cls, &x], 1)?;
        let x = x.broadcast_add(&self.pos_embed)?;
        let mut x = x.contiguous()?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        self.final_norm.forward(&x)
    }

    /// Preprocess interleaved RGB bytes into a normalised
    /// `(1, 3, 512, 512)` f32 tensor on the encoder's device.
    pub(crate) fn preprocess(
        &self,
        image_rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Tensor, TripoSrEncoderError> {
        preprocess_to_dino_tensor(image_rgb, width, height, &self.device)
    }

    /// The device the encoder's weights live on.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Bicubic cubic-convolution kernel (`a = -0.75`), matching PyTorch's
/// `F.interpolate(mode="bicubic")`.
fn cubic_weight(t: f32) -> f32 {
    const A: f32 = -0.75;
    let t = t.abs();
    if t <= 1.0 {
        (A + 2.0) * t * t * t - (A + 3.0) * t * t + 1.0
    } else if t < 2.0 {
        A * t * t * t - 5.0 * A * t * t + 8.0 * A * t - 4.0 * A
    } else {
        0.0
    }
}

/// Interpolate the pretrained `(1, 197, 768)` position embeddings to the
/// `(1, 1025, 768)` grid used at `512 x 512` (bicubic, align_corners=False,
/// edge-clamped) — the load-time equivalent of HF ViT's
/// `interpolate_pos_encoding`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn interpolate_pos_embed(raw: &Tensor, device: &Device) -> Result<Tensor, TripoSrEncoderError> {
    let out_grid = DINO_INPUT_SIZE / PATCH_SIZE; // 32
    let in_grid = BASE_POS_GRID; // 14
    let dim = HIDDEN_DIM;

    // (1, 197, 768) -> cls (1,768) + patch (196, 768).
    let cls = raw.i((0, 0..1))?; // (1, 768)
    let patch = raw.i((0, 1..))?.to_vec2::<f32>()?; // (196, 768)

    // Bicubic resample patch grid in_grid x in_grid -> out_grid x out_grid.
    let scale = in_grid as f32 / out_grid as f32;
    let mut out = vec![0f32; out_grid * out_grid * dim];
    let clamp = |i: i32| i.clamp(0, in_grid as i32 - 1) as usize;
    for oy in 0..out_grid {
        let sy = (oy as f32 + 0.5) * scale - 0.5;
        let y0 = sy.floor() as i32;
        let wy: [f32; 4] = [
            cubic_weight(sy - (y0 - 1) as f32),
            cubic_weight(sy - y0 as f32),
            cubic_weight(sy - (y0 + 1) as f32),
            cubic_weight(sy - (y0 + 2) as f32),
        ];
        for ox in 0..out_grid {
            let sx = (ox as f32 + 0.5) * scale - 0.5;
            let x0 = sx.floor() as i32;
            let wx: [f32; 4] = [
                cubic_weight(sx - (x0 - 1) as f32),
                cubic_weight(sx - x0 as f32),
                cubic_weight(sx - (x0 + 1) as f32),
                cubic_weight(sx - (x0 + 2) as f32),
            ];
            let dst = (oy * out_grid + ox) * dim;
            for (j, wyj) in wy.iter().enumerate() {
                let row = clamp(y0 - 1 + j as i32);
                for (i, wxi) in wx.iter().enumerate() {
                    let col = clamp(x0 - 1 + i as i32);
                    let w = wyj * wxi;
                    if w == 0.0 {
                        continue;
                    }
                    let src_row = &patch[row * in_grid + col];
                    for d in 0..dim {
                        out[dst + d] += w * src_row[d];
                    }
                }
            }
        }
    }
    let patch_t = Tensor::from_vec(out, (out_grid * out_grid, dim), device)?;
    let full = Tensor::cat(&[&cls, &patch_t], 0)?; // (1025, 768)
    Ok(full.reshape((1, out_grid * out_grid + 1, dim))?)
}

/// Resize + normalise interleaved RGB bytes (`H x W x 3`) into the
/// `(1, 3, 512, 512)` f32 tensor the DINO ViT expects. Bilinear resize
/// with half-pixel centers, then per-channel ImageNet normalisation.
fn preprocess_to_dino_tensor(
    image_rgb: &[u8],
    width: u32,
    height: u32,
    device: &Device,
) -> Result<Tensor, TripoSrEncoderError> {
    let w = width as usize;
    let h = height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| {
            TripoSrEncoderError::Inference(format!(
                "image dimensions overflow usize: {width}x{height}"
            ))
        })?;
    if w == 0 || h == 0 {
        return Err(TripoSrEncoderError::Inference(format!(
            "image dimensions must be non-zero: {width}x{height}"
        )));
    }
    if image_rgb.len() != expected {
        return Err(TripoSrEncoderError::Inference(format!(
            "image_rgb length mismatch: got {} bytes, expected {expected} for {width}x{height}x3",
            image_rgb.len()
        )));
    }

    let s = DINO_INPUT_SIZE;
    let plane = s * s;
    let mut chw = vec![0.0_f32; 3 * plane];
    let scale_x = w as f32 / s as f32;
    let scale_y = h as f32 / s as f32;
    let w_max = (w - 1) as isize;
    let h_max = (h - 1) as isize;

    for dy in 0..s {
        let sy = (dy as f32 + 0.5) * scale_y - 0.5;
        let sy_floor = sy.floor();
        let y0 = (sy_floor as isize).clamp(0, h_max) as usize;
        let y1 = (sy_floor as isize + 1).clamp(0, h_max) as usize;
        let wy = (sy - sy_floor).clamp(0.0, 1.0);
        let wy_inv = 1.0 - wy;
        for dx in 0..s {
            let sx = (dx as f32 + 0.5) * scale_x - 0.5;
            let sx_floor = sx.floor();
            let x0 = (sx_floor as isize).clamp(0, w_max) as usize;
            let x1 = (sx_floor as isize + 1).clamp(0, w_max) as usize;
            let wx = (sx - sx_floor).clamp(0.0, 1.0);
            let wx_inv = 1.0 - wx;

            let w00 = wy_inv * wx_inv;
            let w01 = wy_inv * wx;
            let w10 = wy * wx_inv;
            let w11 = wy * wx;

            let off00 = (y0 * w + x0) * 3;
            let off01 = (y0 * w + x1) * 3;
            let off10 = (y1 * w + x0) * 3;
            let off11 = (y1 * w + x1) * 3;

            let dst_pixel = dy * s + dx;
            for c in 0..3 {
                let p00 = f32::from(image_rgb[off00 + c]);
                let p01 = f32::from(image_rgb[off01 + c]);
                let p10 = f32::from(image_rgb[off10 + c]);
                let p11 = f32::from(image_rgb[off11 + c]);
                let blended = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11;
                let v = blended / 255.0;
                chw[c * plane + dst_pixel] = (v - IMAGE_MEAN[c]) / IMAGE_STD[c];
            }
        }
    }

    Tensor::from_vec(chw, (1, 3, s, s), device).map_err(TripoSrEncoderError::Candle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_resizes_to_dino_input_size() {
        let device = Device::Cpu;
        let (w, h) = (256_u32, 256_u32);
        let mut img = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                img.push((x % 256) as u8);
                img.push((y % 256) as u8);
                img.push(((x + y) % 256) as u8);
            }
        }
        let t = preprocess_to_dino_tensor(&img, w, h, &device).expect("preprocess ok");
        assert_eq!(t.dims(), &[1, 3, DINO_INPUT_SIZE, DINO_INPUT_SIZE]);
    }

    #[test]
    fn cubic_weight_partition_of_unity() {
        // For any fractional offset the 4 cubic taps sum to ~1.0.
        for k in 0..10 {
            let f = k as f32 / 10.0;
            let s = cubic_weight(f + 1.0)
                + cubic_weight(f)
                + cubic_weight(f - 1.0)
                + cubic_weight(f - 2.0);
            assert!((s - 1.0).abs() < 1e-5, "cubic taps sum to {s} at f={f}");
        }
    }

    #[test]
    fn load_surfaces_missing_file() {
        let bogus = Path::new("/nonexistent/blazen-triposr-dino-missing.safetensors");
        let err =
            TripoSrImageEncoder::load(bogus, TripoSrPrecision::F32, &Device::Cpu).unwrap_err();
        assert!(matches!(err, TripoSrEncoderError::ModelLoad(_)));
    }
}
