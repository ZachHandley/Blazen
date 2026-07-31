//! TripoSR triplane backbone: learned triplane tokens -> `Transformer1D`
//! cross-attention decoder -> upsampled triplane.
//!
//! Mirrors `tsr/models/transformer/transformer_1d.py` +
//! `tsr/models/tokenizers/triplane.py` +
//! `tsr/models/network_utils.py::TriplaneUpsampleNetwork`. The flow is:
//!
//! 1. `Triplane1DTokenizer` exposes a learned `(3, 1024, 32, 32)`
//!    embedding, flattened to `(1, 1024, 3072)` query tokens.
//! 2. `Transformer1D` (GroupNorm -> `proj_in` -> 16 diffusers
//!    `BasicTransformerBlock`s with self-attn, cross-attn onto the DINO
//!    image tokens, and a GEGLU MLP -> `proj_out`, with a global
//!    residual) maps the query tokens to refined triplane tokens.
//! 3. `TriplaneUpsampleNetwork` (a `ConvTranspose2d(1024 -> 40, k2, s2)`)
//!    detokenizes to three `(1, 1024, 32, 32)` planes and upsamples each
//!    to `(1, 40, 64, 64)`.
//!
//! The three output planes are returned in `[xy, xz, yz]` order to match
//! [`super::triplane::Triplane`]'s sampling convention.

#![allow(
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown
)]

use super::quant::{QuantLinear, TripoSrPrecision};
use super::triplane::{Triplane, TriplaneError};
use candle_core::{IndexOp, Module, Tensor};
use candle_nn::{
    ConvTranspose2d, ConvTranspose2dConfig, GroupNorm, LayerNorm, VarBuilder, conv_transpose2d,
    group_norm, layer_norm, linear, linear_no_bias,
};
use thiserror::Error;

/// Hyperparameters for the TripoSR triplane backbone (the `TripoSR`-base
/// release values).
#[derive(Debug, Clone, Copy)]
pub struct TripoSrTransformerConfig {
    /// Width of the incoming DINO image tokens (cross-attention K/V dim).
    pub image_token_dim: usize,
    /// Edge length of the learned (pre-upsample) triplane token grid.
    pub plane_size: usize,
    /// Channels per plane after the upsample network.
    pub triplane_channels: usize,
    /// Transformer hidden / token width.
    pub hidden_dim: usize,
    /// Number of attention heads.
    pub num_attention_heads: usize,
    /// Per-head dimension (`hidden_dim / num_attention_heads`).
    pub head_dim: usize,
    /// Number of stacked transformer blocks.
    pub num_layers: usize,
    /// GroupNorm group count for the `Transformer1D` input norm.
    pub norm_num_groups: usize,
}

impl TripoSrTransformerConfig {
    /// `TripoSR`-base defaults: image dim 768, plane 32, 40 out channels,
    /// hidden 1024 (16 heads x 64), 16 layers, 32 GroupNorm groups.
    #[must_use]
    pub const fn base_default() -> Self {
        Self {
            image_token_dim: 768,
            plane_size: 32,
            triplane_channels: 40,
            hidden_dim: 1024,
            num_attention_heads: 16,
            head_dim: 64,
            num_layers: 16,
            norm_num_groups: 32,
        }
    }

    /// Edge length of each upsampled output plane (`plane_size * 2`).
    #[must_use]
    #[allow(dead_code)]
    pub const fn triplane_resolution(self) -> usize {
        self.plane_size * 2
    }
}

/// Errors raised by [`TripoSrTransformer`].
#[derive(Debug, Error)]
pub enum TripoSrTransformerError {
    /// A tensor had the wrong rank or a mismatched dimension.
    #[error("invalid shape: {0}")]
    InvalidShape(String),
    /// A candle tensor / module operation failed.
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
    /// Constructing the output [`Triplane`] failed.
    #[error("blazen-3d-core error: {0}")]
    Core3d(String),
}

impl From<TriplaneError> for TripoSrTransformerError {
    fn from(err: TriplaneError) -> Self {
        Self::Core3d(err.to_string())
    }
}

/// Scaled-dot-product multi-head attention with separate Q / K-V sources.
fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
) -> Result<Tensor, candle_core::Error> {
    let (b, nq, c) = q.dims3()?;
    let nk = k.dim(1)?;
    let head_dim = c / num_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let q = q
        .reshape((b, nq, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let k = k
        .reshape((b, nk, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let v = v
        .reshape((b, nk, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
    let attn = candle_nn::ops::softmax(&attn, candle_core::D::Minus1)?;
    let ctx = attn.matmul(&v)?; // (b, heads, nq, head_dim)
    ctx.transpose(1, 2)?.reshape((b, nq, c))
}

/// A diffusers `Attention` module (`to_q/to_k/to_v` + `to_out.0`).
#[derive(Debug)]
struct Attn {
    to_q: QuantLinear,
    to_k: QuantLinear,
    to_v: QuantLinear,
    to_out: QuantLinear,
    num_heads: usize,
}

impl Attn {
    fn load(
        query_dim: usize,
        kv_dim: usize,
        num_heads: usize,
        head_dim: usize,
        vb: VarBuilder,
        precision: TripoSrPrecision,
    ) -> Result<Self, candle_core::Error> {
        let inner = num_heads * head_dim;
        let to_q =
            QuantLinear::from_linear(linear_no_bias(query_dim, inner, vb.pp("to_q"))?, precision)?;
        let to_k =
            QuantLinear::from_linear(linear_no_bias(kv_dim, inner, vb.pp("to_k"))?, precision)?;
        let to_v =
            QuantLinear::from_linear(linear_no_bias(kv_dim, inner, vb.pp("to_v"))?, precision)?;
        let to_out =
            QuantLinear::from_linear(linear(inner, query_dim, vb.pp("to_out.0"))?, precision)?;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            num_heads,
        })
    }

    fn forward(&self, x: &Tensor, context: &Tensor) -> Result<Tensor, candle_core::Error> {
        let q = self.to_q.forward(x)?;
        let k = self.to_k.forward(context)?;
        let v = self.to_v.forward(context)?;
        let ctx = attention(&q, &k, &v, self.num_heads)?;
        self.to_out.forward(&ctx)
    }
}

/// GEGLU feed-forward: `proj` to `2 * inner`, gate the first half with
/// `gelu(second half)`, project back.
#[derive(Debug)]
struct GeGlu {
    proj: QuantLinear,
    out: QuantLinear,
    inner: usize,
}

impl GeGlu {
    fn load(
        dim: usize,
        inner: usize,
        vb: VarBuilder,
        precision: TripoSrPrecision,
    ) -> Result<Self, candle_core::Error> {
        let proj =
            QuantLinear::from_linear(linear(dim, inner * 2, vb.pp("net.0.proj"))?, precision)?;
        let out = QuantLinear::from_linear(linear(inner, dim, vb.pp("net.2"))?, precision)?;
        Ok(Self { proj, out, inner })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let h = self.proj.forward(x)?;
        let a = h.narrow(candle_core::D::Minus1, 0, self.inner)?;
        let g = h.narrow(candle_core::D::Minus1, self.inner, self.inner)?;
        let h = (a * g.gelu_erf()?)?;
        self.out.forward(&h)
    }
}

/// One diffusers `BasicTransformerBlock` (self-attn -> cross-attn ->
/// GEGLU, each pre-normed with a residual add).
#[derive(Debug)]
struct Block {
    norm1: LayerNorm,
    attn1: Attn,
    norm2: LayerNorm,
    attn2: Attn,
    norm3: LayerNorm,
    ff: GeGlu,
}

impl Block {
    fn load(
        cfg: &TripoSrTransformerConfig,
        vb: VarBuilder,
        precision: TripoSrPrecision,
    ) -> Result<Self, candle_core::Error> {
        let d = cfg.hidden_dim;
        let norm1 = layer_norm(d, 1e-5, vb.pp("norm1"))?;
        let attn1 = Attn::load(
            d,
            d,
            cfg.num_attention_heads,
            cfg.head_dim,
            vb.pp("attn1"),
            precision,
        )?;
        let norm2 = layer_norm(d, 1e-5, vb.pp("norm2"))?;
        let attn2 = Attn::load(
            d,
            cfg.image_token_dim,
            cfg.num_attention_heads,
            cfg.head_dim,
            vb.pp("attn2"),
            precision,
        )?;
        let norm3 = layer_norm(d, 1e-5, vb.pp("norm3"))?;
        let ff = GeGlu::load(d, d * 4, vb.pp("ff"), precision)?;
        Ok(Self {
            norm1,
            attn1,
            norm2,
            attn2,
            norm3,
            ff,
        })
    }

    fn forward(&self, x: &Tensor, image_tokens: &Tensor) -> Result<Tensor, candle_core::Error> {
        let h = self.norm1.forward(x)?;
        let h = self.attn1.forward(&h, &h)?;
        let x = (x + h)?;
        let h = self.norm2.forward(&x)?;
        let h = self.attn2.forward(&h, image_tokens)?;
        let x = (x + h)?;
        let h = self.norm3.forward(&x)?;
        let h = self.ff.forward(&h)?;
        x + h
    }
}

/// TripoSR triplane backbone (learned tokens + `Transformer1D` +
/// upsample network), producing the sampled [`Triplane`].
#[derive(Debug)]
pub struct TripoSrTransformer {
    /// Learned `(3, hidden_dim, plane_size, plane_size)` triplane tokens.
    embeddings: Tensor,
    norm: GroupNorm,
    proj_in: QuantLinear,
    blocks: Vec<Block>,
    proj_out: QuantLinear,
    upsample: ConvTranspose2d,
    config: TripoSrTransformerConfig,
}

impl TripoSrTransformer {
    /// Build the backbone. `backbone_vb` is rooted at `backbone.*`,
    /// `tokenizer_vb` at `tokenizer.*`, `post_processor_vb` at
    /// `post_processor.*`. `precision` selects the weight storage for
    /// every linear (see [`TripoSrPrecision`]); the learned tokens,
    /// norms, and the upsample conv stay dense.
    pub fn load(
        backbone_vb: VarBuilder,
        tokenizer_vb: VarBuilder,
        post_processor_vb: VarBuilder,
        config: TripoSrTransformerConfig,
        precision: TripoSrPrecision,
    ) -> Result<Self, TripoSrTransformerError> {
        if config.hidden_dim != config.num_attention_heads * config.head_dim {
            return Err(TripoSrTransformerError::InvalidShape(format!(
                "hidden_dim ({}) must equal heads ({}) * head_dim ({})",
                config.hidden_dim, config.num_attention_heads, config.head_dim
            )));
        }
        let d = config.hidden_dim;
        let ps = config.plane_size;
        let embeddings = tokenizer_vb.get((3, d, ps, ps), "embeddings")?;
        let norm = group_norm(config.norm_num_groups, d, 1e-6, backbone_vb.pp("norm"))?;
        let proj_in =
            QuantLinear::from_linear(linear(d, d, backbone_vb.pp("proj_in"))?, precision)?;
        let mut blocks = Vec::with_capacity(config.num_layers);
        let blocks_vb = backbone_vb.pp("transformer_blocks");
        for i in 0..config.num_layers {
            blocks.push(Block::load(
                &config,
                blocks_vb.pp(i.to_string()),
                precision,
            )?);
        }
        let proj_out =
            QuantLinear::from_linear(linear(d, d, backbone_vb.pp("proj_out"))?, precision)?;
        let up_cfg = ConvTranspose2dConfig {
            stride: 2,
            ..Default::default()
        };
        let upsample = conv_transpose2d(
            d,
            config.triplane_channels,
            2,
            up_cfg,
            post_processor_vb.pp("upsample"),
        )?;
        Ok(Self {
            embeddings,
            norm,
            proj_in,
            blocks,
            proj_out,
            upsample,
            config,
        })
    }

    /// Forward pass. `image_tokens` is the DINO `last_hidden_state`
    /// `(1, num_image_tokens, image_token_dim)`. Returns the upsampled
    /// [`Triplane`] (`[xy, xz, yz]`, each `(1, channels, res, res)`).
    pub fn forward(&self, image_tokens: &Tensor) -> Result<Triplane, TripoSrTransformerError> {
        let (b, _t, c) = image_tokens.dims3().map_err(|e| {
            TripoSrTransformerError::InvalidShape(format!(
                "image_tokens must be (1, T, image_token_dim); got {e}"
            ))
        })?;
        if c != self.config.image_token_dim {
            return Err(TripoSrTransformerError::InvalidShape(format!(
                "image_tokens last dim must be {}, got {c}",
                self.config.image_token_dim
            )));
        }

        let d = self.config.hidden_dim;
        let ps = self.config.plane_size;
        let seq = 3 * ps * ps;

        // Tokenizer: (3, d, ps, ps) -> (1, d, 3*ps*ps) query tokens.
        // rearrange "Np Ct Hp Wp -> Ct (Np Hp Wp)".
        let tokens = self
            .embeddings
            .permute((1, 0, 2, 3))? // (d, 3, ps, ps)
            .reshape((1, d, seq))?
            .broadcast_as((b, d, seq))?
            .contiguous()?;

        let residual = tokens.clone();
        // GroupNorm over (B, C=d, seq).
        let h = self.norm.forward(&tokens)?;
        // (B, seq, d) for the linear stack.
        let mut h = self.proj_in.forward(&h.permute((0, 2, 1))?.contiguous()?)?;
        for block in &self.blocks {
            h = block.forward(&h, image_tokens)?;
        }
        let h = self.proj_out.forward(&h)?;
        // Back to (B, d, seq) and add the global residual.
        let h = h.permute((0, 2, 1))?.contiguous()?;
        let tokens_out = (h + residual)?;

        // Detokenize: (B, d, 3*ps*ps) -> (B, 3, d, ps, ps), then split
        // and upsample each plane to (B, channels, 2*ps, 2*ps).
        let planes5 = tokens_out
            .reshape((b, d, 3, ps, ps))?
            .permute((0, 2, 1, 3, 4))? // (B, 3, d, ps, ps)
            .contiguous()?;
        let mut planes: Vec<Tensor> = Vec::with_capacity(3);
        for i in 0..3 {
            let plane = planes5.i((.., i))?; // (B, d, ps, ps)
            let up = self.upsample.forward(&plane.contiguous()?)?; // (B, channels, 2ps, 2ps)
            planes.push(up.contiguous()?);
        }
        let planes_arr: [Tensor; 3] = planes.try_into().map_err(|_| {
            TripoSrTransformerError::InvalidShape("expected exactly 3 planes".into())
        })?;
        Triplane::new(planes_arr).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn config_base_default_matches_reference() {
        let cfg = TripoSrTransformerConfig::base_default();
        assert_eq!(cfg.image_token_dim, 768);
        assert_eq!(cfg.plane_size, 32);
        assert_eq!(cfg.triplane_channels, 40);
        assert_eq!(cfg.hidden_dim, 1024);
        assert_eq!(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_dim);
        assert_eq!(cfg.num_layers, 16);
        assert_eq!(cfg.triplane_resolution(), 64);
    }

    fn small_config() -> TripoSrTransformerConfig {
        TripoSrTransformerConfig {
            image_token_dim: 32,
            plane_size: 4,
            triplane_channels: 8,
            hidden_dim: 32,
            num_attention_heads: 4,
            head_dim: 8,
            num_layers: 2,
            norm_num_groups: 4,
        }
    }

    fn forward_shape_check(precision: TripoSrPrecision) {
        let dev = Device::Cpu;
        let cfg = small_config();
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let transformer = TripoSrTransformer::load(
            vb.pp("backbone"),
            vb.pp("tokenizer"),
            vb.pp("post_processor"),
            cfg,
            precision,
        )
        .expect("backbone build from zero-init VarBuilder");

        let image_tokens = Tensor::zeros((1, 5, cfg.image_token_dim), DType::F32, &dev).unwrap();
        let triplane = transformer.forward(&image_tokens).expect("forward");
        assert_eq!(triplane.channels_per_plane(), cfg.triplane_channels);
        assert_eq!(triplane.resolution(), cfg.triplane_resolution());
    }

    #[test]
    fn forward_shape_matches_triplane_contract() {
        forward_shape_check(TripoSrPrecision::F32);
    }

    /// Same contract through the quantized-weight path: with
    /// `hidden_dim = 32` every linear is 32-block-aligned, so the whole
    /// backbone runs on `QMatMul` weights.
    #[test]
    fn forward_shape_matches_with_q8_precision() {
        forward_shape_check(TripoSrPrecision::Q8_0);
    }
}
