//! TripoSR `NeRFMLP` decoder sampled from triplane features.
//!
//! Mirrors `tsr/models/network_utils.py::NeRFMLP` +
//! `tsr/models/nerf_renderer.py::TriplaneNeRFRenderer.query_triplane`.
//! For each query point (already projected/sampled into a
//! `(N, 3 * channels_per_plane)` triplane feature) the MLP runs a stack
//! of `Linear -> SiLU` layers terminated by a `Linear(.., 4)` head, then
//! splits the 4 channels into 1 density + 3 colour channels:
//!
//! - `density_act = exp(raw_density + density_bias)` (`density_bias = -1`),
//! - `color = sigmoid(raw_features)`.
//!
//! The checkpoint stores the layers as a `nn.Sequential`, so the learned
//! `Linear`s land at the **even** state-dict indices
//! `decoder.layers.{0, 2, 4, …, 18}` (the odd indices are the in-place
//! activations and carry no parameters).

#![allow(
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::doc_markdown
)]

use super::quant::{QuantLinear, TripoSrPrecision};
use super::triplane::{Triplane, TriplaneError};
use candle_core::{IndexOp, Tensor};
use candle_nn::{VarBuilder, linear};
use thiserror::Error;

/// Hyperparameters for [`TripoSrNerfField`] (the `TripoSR`-base values).
#[derive(Debug, Clone, Copy)]
pub struct NerfFieldConfig {
    /// Channels stored in **one** triplane (`MLP` input is `3 *` this).
    pub triplane_channels_per_plane: usize,
    /// Hidden width of every internal MLP layer.
    pub hidden_dim: usize,
    /// Number of `Linear` layers (input projection + hidden + 4-ch head).
    pub num_linear_layers: usize,
    /// Additive bias applied to the raw density before `exp`.
    pub density_bias: f32,
}

impl NerfFieldConfig {
    /// `TripoSR`-base defaults: 40 ch/plane (120 in), 64 neurons, 10
    /// linear layers, `density_bias = -1.0`, SiLU activations.
    #[must_use]
    pub const fn base_default() -> Self {
        Self {
            triplane_channels_per_plane: 40,
            hidden_dim: 64,
            num_linear_layers: 10,
            density_bias: -1.0,
        }
    }
}

/// Result of [`TripoSrNerfField::query`].
#[derive(Debug)]
pub struct NerfFieldOutput {
    /// Per-point density (`exp(raw + bias)`), shape `(N, 1)`.
    pub density: Tensor,
    /// Per-point RGB colour (sigmoid), shape `(N, 3)`.
    pub color: Tensor,
}

/// NeRF/SDF field MLP that consumes a [`Triplane`] and emits per-point
/// `(density, color)` pairs.
#[derive(Debug)]
pub struct TripoSrNerfField {
    layers: Vec<QuantLinear>,
    config: NerfFieldConfig,
}

impl TripoSrNerfField {
    /// Build the MLP. `vb` is rooted at `decoder.*`; the learned linears
    /// are read from the even Sequential indices `layers.{0, 2, …}`.
    /// `precision` selects the weight storage per linear (see
    /// [`TripoSrPrecision`]); layers whose input width is not a multiple
    /// of the 32-wide GGUF block (the `3 * channels` first layer at the
    /// base config) automatically stay dense.
    pub fn load_from_var_builder(
        vb: VarBuilder,
        config: NerfFieldConfig,
        precision: TripoSrPrecision,
    ) -> Result<Self, NerfFieldError> {
        if config.num_linear_layers < 2 {
            return Err(NerfFieldError::InvalidShape(format!(
                "num_linear_layers must be >= 2, got {}",
                config.num_linear_layers
            )));
        }
        let input_dim = config.triplane_channels_per_plane * 3;
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(config.num_linear_layers);
        // PyTorch Sequential index of the i-th Linear (activations occupy
        // the odd slots): 0, 2, 4, …
        for i in 0..config.num_linear_layers {
            let seq_idx = i * 2;
            let (din, dout) = if i == 0 {
                (input_dim, config.hidden_dim)
            } else if i == config.num_linear_layers - 1 {
                (config.hidden_dim, 4)
            } else {
                (config.hidden_dim, config.hidden_dim)
            };
            layers.push(QuantLinear::from_linear(
                linear(din, dout, layers_vb.pp(seq_idx.to_string()))?,
                precision,
            )?);
        }
        Ok(Self { layers, config })
    }

    /// Given a [`Triplane`] and a `(N, 3)` tensor of query points in
    /// normalised `[-1, 1]³` grid coordinates, return per-point
    /// `(density, color)`.
    pub fn query(
        &self,
        triplane: &Triplane,
        points: &Tensor,
    ) -> Result<NerfFieldOutput, NerfFieldError> {
        let feats = triplane.sample(points)?; // (N, 3 * channels_per_plane)
        let last = self.layers.len() - 1;
        let mut x = feats;
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x)?;
            if i != last {
                x = candle_nn::ops::silu(&x)?;
            }
        }
        // x is (N, 4): channel 0 density, channels 1..4 colour.
        let density_raw = x.i((.., 0..1))?;
        let color_raw = x.i((.., 1..4))?;

        // density = exp(raw + bias), clamping the exponent to keep f32
        // finite (trunc_exp's forward is a plain exp).
        let biased = (density_raw + f64::from(self.config.density_bias))?;
        let cap = Tensor::full(80.0_f32, biased.shape(), biased.device())?;
        let density = biased.minimum(&cap)?.exp()?;
        let color = candle_nn::ops::sigmoid(&color_raw)?;
        Ok(NerfFieldOutput { density, color })
    }

    /// Bake the post-activation density field on a regular
    /// `(resolution, resolution, resolution)` grid spanning normalised
    /// `[-1, 1]³`.
    ///
    /// Grid layout matches the `(D, H, W)` row-major convention of
    /// [`super::marching_cubes::MarchingCubes::extract`]:
    /// `offset = (ix * R + iy) * R + iz`, `x` slowest, `z` fastest.
    pub fn density_grid(
        &self,
        triplane: &Triplane,
        resolution: usize,
    ) -> Result<Tensor, NerfFieldError> {
        const BATCH_POINTS: usize = 128 * 1024;

        if resolution < 2 {
            return Err(NerfFieldError::InvalidShape(format!(
                "density grid resolution must be >= 2, got {resolution}"
            )));
        }
        // Build the query grid on the same device the field weights live
        // on (Metal / CUDA / CPU). Hardcoding CPU here put the points on a
        // different device than the triplane + MLP weights, tripping a
        // `device mismatch in matmul` once GPU features are enabled.
        let device = self
            .layers
            .first()
            .map_or(candle_core::Device::Cpu, QuantLinear::device);
        let total = resolution
            .checked_mul(resolution)
            .and_then(|hw| hw.checked_mul(resolution))
            .ok_or_else(|| {
                NerfFieldError::InvalidShape(format!(
                    "density grid resolution {resolution} overflows usize when cubed"
                ))
            })?;
        let res_minus_one = (resolution as f32 - 1.0).max(1.0);
        let mut coords: Vec<f32> = Vec::with_capacity(total * 3);
        for ix in 0..resolution {
            let x = -1.0 + 2.0 * (ix as f32) / res_minus_one;
            for iy in 0..resolution {
                let y = -1.0 + 2.0 * (iy as f32) / res_minus_one;
                for iz in 0..resolution {
                    let z = -1.0 + 2.0 * (iz as f32) / res_minus_one;
                    coords.push(x);
                    coords.push(y);
                    coords.push(z);
                }
            }
        }

        let mut density_chunks: Vec<Tensor> = Vec::new();
        let mut start = 0usize;
        while start < total {
            let end = (start + BATCH_POINTS).min(total);
            let n = end - start;
            let slice = &coords[start * 3..end * 3];
            let points = Tensor::from_slice(slice, (n, 3), &device)?;
            let out = self.query(triplane, &points)?;
            density_chunks.push(out.density.squeeze(1)?);
            start = end;
        }

        let flat = if density_chunks.len() == 1 {
            density_chunks.pop().expect("len == 1")
        } else {
            Tensor::cat(&density_chunks, 0)?
        };
        Ok(flat.reshape((resolution, resolution, resolution))?)
    }
}

/// Errors raised by [`TripoSrNerfField`].
#[derive(Debug, Error)]
pub enum NerfFieldError {
    /// A tensor had the wrong rank / dimension, or the config was invalid.
    #[error("invalid shape: {0}")]
    InvalidShape(String),
    /// A candle tensor / module operation failed.
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
    /// A [`Triplane`] sampling / construction step failed.
    #[error("blazen-3d-core error: {0}")]
    Core3d(String),
}

impl From<TriplaneError> for NerfFieldError {
    fn from(err: TriplaneError) -> Self {
        Self::Core3d(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    fn zero_triplane(channels: usize, resolution: usize, dev: &Device) -> Triplane {
        let plane = Tensor::zeros((1, channels, resolution, resolution), DType::F32, dev).unwrap();
        Triplane::new([plane.clone(), plane.clone(), plane]).unwrap()
    }

    #[test]
    fn nerf_field_query_shapes() {
        let dev = Device::Cpu;
        let cfg = NerfFieldConfig {
            triplane_channels_per_plane: 8,
            hidden_dim: 16,
            num_linear_layers: 3,
            density_bias: -1.0,
        };
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let field =
            TripoSrNerfField::load_from_var_builder(vb, cfg, TripoSrPrecision::F32).expect("build");
        let triplane = zero_triplane(cfg.triplane_channels_per_plane, 4, &dev);
        let points = Tensor::zeros((10, 3), DType::F32, &dev).unwrap();
        let out = field.query(&triplane, &points).expect("query");
        assert_eq!(out.density.dims(), &[10, 1]);
        assert_eq!(out.color.dims(), &[10, 3]);
    }

    /// Quantized-path shape check: with 32 channels/plane the first
    /// layer's input is `3 * 32 = 96` (32-block-aligned) and the hidden
    /// layers are 32-wide, so every layer quantizes — including the
    /// `32 -> 4` head, since only the *input* dim is block-packed.
    #[test]
    fn nerf_field_query_shapes_q8() {
        let dev = Device::Cpu;
        let cfg = NerfFieldConfig {
            triplane_channels_per_plane: 32,
            hidden_dim: 32,
            num_linear_layers: 3,
            density_bias: -1.0,
        };
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let field = TripoSrNerfField::load_from_var_builder(vb, cfg, TripoSrPrecision::Q8_0)
            .expect("build");
        let triplane = zero_triplane(cfg.triplane_channels_per_plane, 4, &dev);
        let points = Tensor::zeros((10, 3), DType::F32, &dev).unwrap();
        let out = field.query(&triplane, &points).expect("query");
        assert_eq!(out.density.dims(), &[10, 1]);
        assert_eq!(out.color.dims(), &[10, 3]);
    }

    #[test]
    fn density_grid_shape() {
        let dev = Device::Cpu;
        let cfg = NerfFieldConfig {
            triplane_channels_per_plane: 8,
            hidden_dim: 16,
            num_linear_layers: 3,
            density_bias: -1.0,
        };
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let field =
            TripoSrNerfField::load_from_var_builder(vb, cfg, TripoSrPrecision::F32).expect("build");
        let triplane = zero_triplane(cfg.triplane_channels_per_plane, 4, &dev);
        let grid = field.density_grid(&triplane, 16).expect("density_grid");
        assert_eq!(grid.dims(), &[16, 16, 16]);
    }

    #[test]
    fn density_exp_bias_at_zero_weights() {
        // Zero weights -> raw density 0 -> exp(0 + (-1)) = e^-1 ≈ 0.3679.
        let dev = Device::Cpu;
        let cfg = NerfFieldConfig {
            triplane_channels_per_plane: 4,
            hidden_dim: 8,
            num_linear_layers: 2,
            density_bias: -1.0,
        };
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let field =
            TripoSrNerfField::load_from_var_builder(vb, cfg, TripoSrPrecision::F32).unwrap();
        let triplane = zero_triplane(cfg.triplane_channels_per_plane, 4, &dev);
        let points = Tensor::zeros((3, 3), DType::F32, &dev).unwrap();
        let out = field.query(&triplane, &points).unwrap();
        let vals = out.density.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for v in vals {
            assert!((v - std::f32::consts::E.recip()).abs() < 1e-5, "got {v}");
        }
    }
}
