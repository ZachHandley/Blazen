//! Triplane feature decoder primitives.
//!
//! Triplane decoders represent a 3D feature volume as three orthogonal
//! 2D feature planes — one for each cardinal plane (XY, YZ, XZ). At
//! query time, a 3D point `(x, y, z) ∈ [-1, 1]³` is projected onto each
//! plane, the corresponding plane is sampled, and the three per-plane
//! feature vectors are concatenated into the final per-point feature
//! consumed by a downstream MLP (typically an NeRF-style density/color
//! head).
//!
//! This is the representation used by EG3D / `TripoSR` / Stable
//! Zero123-XL-Triplane and many subsequent ports.
//!
//! # Sampling notes
//!
//! Candle 0.10 does not expose a `grid_sample` analogue, so
//! [`Triplane::sample`] implements **bilinear** grid sampling by hand:
//! per query point it gathers the four surrounding texels from each
//! plane (via `Tensor::index_select`) and blends them with the
//! fractional weights. The coordinate convention matches `PyTorch`'s
//! `torch.nn.functional.grid_sample(..., mode="bilinear",
//! align_corners=False, padding_mode="zeros")`, which is what the
//! `TripoSR` reference uses (see `tsr/models/nerf_renderer.py`):
//! a normalised coordinate `g ∈ [-1, 1]` maps to the source pixel
//! `((g + 1) * size - 1) / 2`, and out-of-range texels contribute zero.

use candle_core::{IndexOp, Tensor};
use thiserror::Error;

/// A triplane feature container: three orthogonal feature planes
/// covering the XY, XZ and YZ axes of the unit cube.
///
/// Each plane has shape `(1, channels_per_plane, resolution,
/// resolution)`. The order is fixed as `[xy, xz, yz]` (matching the
/// `TripoSR` triplane-token layout) so consumers can assume a stable
/// concatenation order.
#[derive(Debug, Clone)]
pub struct Triplane {
    /// Per-plane feature tensors of shape
    /// `(1, channels_per_plane, resolution, resolution)`.
    ///
    /// Order: `[xy, xz, yz]`.
    planes: [Tensor; 3],
    channels_per_plane: usize,
    resolution: usize,
}

impl Triplane {
    /// Build a [`Triplane`] from three feature planes.
    ///
    /// All three planes must share the same shape
    /// `(1, channels_per_plane, resolution, resolution)`.
    pub fn new(planes: [Tensor; 3]) -> Result<Self, TriplaneError> {
        let (b0, c0, h0, w0) = planes[0].dims4().map_err(|e| {
            TriplaneError::InvalidShape(format!("plane[0] must be 4-D (1, C, H, W); got {e}"))
        })?;
        if b0 != 1 {
            return Err(TriplaneError::InvalidShape(format!(
                "plane[0] batch dim must be 1, got {b0}"
            )));
        }
        if h0 != w0 {
            return Err(TriplaneError::InvalidShape(format!(
                "plane[0] must be square; got {h0}x{w0}"
            )));
        }
        for (i, plane) in planes.iter().enumerate().skip(1) {
            let (b, c, h, w) = plane.dims4().map_err(|e| {
                TriplaneError::InvalidShape(format!("plane[{i}] must be 4-D (1, C, H, W); got {e}"))
            })?;
            if (b, c, h, w) != (b0, c0, h0, w0) {
                return Err(TriplaneError::InvalidShape(format!(
                    "plane[{i}] shape ({b}, {c}, {h}, {w}) does not match plane[0] \
                     ({b0}, {c0}, {h0}, {w0})"
                )));
            }
        }
        Ok(Self {
            planes,
            channels_per_plane: c0,
            resolution: h0,
        })
    }

    /// Sample per-point features at `points: (N, 3)` in `[-1, 1]³`.
    ///
    /// Returns a tensor of shape
    /// `(N, channels_per_plane * 3)` — the three per-plane feature
    /// vectors concatenated along the channel axis in `[xy, xz, yz]`
    /// order (matching the `TripoSR` `feature_reduction = "concat"`
    /// layout consumed by the `NeRF` decoder).
    ///
    /// Points are projected onto each plane as `(u, v)` where `u`
    /// indexes the plane width (last axis) and `v` indexes the plane
    /// height (second-to-last axis):
    /// - XY plane (index 0) uses `u = x`, `v = y`.
    /// - XZ plane (index 1) uses `u = x`, `v = z`.
    /// - YZ plane (index 2) uses `u = y`, `v = z`.
    ///
    /// Sampling is **bilinear** with `PyTorch`'s
    /// `grid_sample(align_corners=False, padding_mode="zeros")`
    /// convention: a normalised coordinate `g` maps to the source pixel
    /// `((g + 1) * size - 1) / 2`, the four surrounding texels are
    /// gathered with `index_select` and blended with the fractional
    /// weights, and any texel that falls outside `[0, size)` contributes
    /// zero.
    #[allow(clippy::similar_names)]
    pub fn sample(&self, points: &Tensor) -> Result<Tensor, TriplaneError> {
        let (_n, three) = points.dims2().map_err(|e| {
            TriplaneError::InvalidShape(format!("points must be 2-D (N, 3); got {e}"))
        })?;
        if three != 3 {
            return Err(TriplaneError::InvalidShape(format!(
                "points last dim must be 3, got {three}"
            )));
        }

        let device = points.device();
        let pts = points.to_vec2::<f32>()?;
        let res = self.resolution;
        let c = self.channels_per_plane;

        // (u, v) projection per plane in [xy, xz, yz] order.
        // Index 0: u = x, v = y. Index 1: u = x, v = z. Index 2: u = y, v = z.
        let projections: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

        let mut plane_feats: Vec<Tensor> = Vec::with_capacity(3);
        for (plane_idx, &(ui, vi)) in projections.iter().enumerate() {
            // Flatten the plane to (C, H * W) for index_select gathers.
            let flat = self.planes[plane_idx]
                .i(0)? // (C, H, W)
                .reshape((c, res * res))?
                .to_device(device)?;
            let sampled = bilinear_gather(&flat, &pts, ui, vi, res, device)?; // (N, C)
            plane_feats.push(sampled);
        }

        let out = Tensor::cat(&[&plane_feats[0], &plane_feats[1], &plane_feats[2]], 1)?;
        Ok(out)
    }

    /// Number of feature channels stored in a single plane.
    ///
    /// The concatenated per-point output of [`Triplane::sample`] has
    /// `channels_per_plane() * 3` channels.
    #[must_use]
    #[allow(dead_code)] // public geometry accessor; not used internally
    pub fn channels_per_plane(&self) -> usize {
        self.channels_per_plane
    }

    /// Edge length of each square feature plane (in feature pixels).
    #[must_use]
    #[allow(dead_code)] // public geometry accessor; not used internally
    pub fn resolution(&self) -> usize {
        self.resolution
    }
}

/// Bilinear `grid_sample` of a single flattened plane.
///
/// `flat` is `(C, H * W)` (row-major `H` then `W`), `pts` is the
/// `(N, 3)` point list, and `(ui, vi)` select which point components map
/// to the horizontal (`u`/width) and vertical (`v`/height) axes. Returns
/// `(N, C)`.
///
/// Matches `grid_sample(align_corners=False, padding_mode="zeros")`:
/// `pixel = ((g + 1) * size - 1) / 2`, four-tap blend, zero outside.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::many_single_char_names
)]
fn bilinear_gather(
    flat: &Tensor,
    pts: &[Vec<f32>],
    ui: usize,
    vi: usize,
    res: usize,
    device: &candle_core::Device,
) -> Result<Tensor, TriplaneError> {
    let n = pts.len();
    let size_f = res as f32;
    let max_idx = (res - 1) as i64;

    // Corner flat indices (clamped into range so index_select is always
    // valid) plus per-corner blend weights (zeroed when the *true* texel
    // is out of bounds, reproducing zero padding).
    let mut idx00 = vec![0u32; n];
    let mut idx01 = vec![0u32; n];
    let mut idx10 = vec![0u32; n];
    let mut idx11 = vec![0u32; n];
    let mut w00 = vec![0f32; n];
    let mut w01 = vec![0f32; n];
    let mut w10 = vec![0f32; n];
    let mut w11 = vec![0f32; n];

    for (k, p) in pts.iter().enumerate() {
        // align_corners=False mapping into pixel space.
        let fu = ((p[ui] + 1.0) * size_f - 1.0) * 0.5;
        let fv = ((p[vi] + 1.0) * size_f - 1.0) * 0.5;
        let u0 = fu.floor();
        let v0 = fv.floor();
        let du = fu - u0;
        let dv = fv - v0;
        let u0i = u0 as i64;
        let v0i = v0 as i64;
        let u1i = u0i + 1;
        let v1i = v0i + 1;

        let in_u0 = u0i >= 0 && u0i <= max_idx;
        let in_u1 = u1i >= 0 && u1i <= max_idx;
        let in_v0 = v0i >= 0 && v0i <= max_idx;
        let in_v1 = v1i >= 0 && v1i <= max_idx;

        let cu0 = u0i.clamp(0, max_idx);
        let cu1 = u1i.clamp(0, max_idx);
        let cv0 = v0i.clamp(0, max_idx);
        let cv1 = v1i.clamp(0, max_idx);
        let rw = res as i64;
        idx00[k] = (cv0 * rw + cu0) as u32;
        idx01[k] = (cv0 * rw + cu1) as u32;
        idx10[k] = (cv1 * rw + cu0) as u32;
        idx11[k] = (cv1 * rw + cu1) as u32;

        let f = |a: bool, b: bool, w: f32| if a && b { w } else { 0.0 };
        w00[k] = f(in_v0, in_u0, (1.0 - dv) * (1.0 - du));
        w01[k] = f(in_v0, in_u1, (1.0 - dv) * du);
        w10[k] = f(in_v1, in_u0, dv * (1.0 - du));
        w11[k] = f(in_v1, in_u1, dv * du);
    }

    let gather = |idx: &[u32], w: &[f32]| -> Result<Tensor, TriplaneError> {
        let idx_t = Tensor::from_slice(idx, n, device)?;
        // (C, N) gathered, then weight per column and transpose to (N, C).
        let g = flat.index_select(&idx_t, 1)?; // (C, N)
        let w_t = Tensor::from_slice(w, (1, n), device)?; // (1, N) broadcast over C
        let weighted = g.broadcast_mul(&w_t)?;
        Ok(weighted.t()?.contiguous()?) // (N, C)
    };

    let acc = gather(&idx00, &w00)?;
    let acc = (acc + gather(&idx01, &w01)?)?;
    let acc = (acc + gather(&idx10, &w10)?)?;
    let acc = (acc + gather(&idx11, &w11)?)?;
    Ok(acc)
}

/// Errors raised by [`Triplane`] construction and sampling.
#[derive(Debug, Error)]
pub enum TriplaneError {
    /// A plane tensor had the wrong rank, mismatched dimensions, a
    /// non-unit batch, or non-square spatial dims; or `points` was not
    /// `(N, 3)`.
    #[error("invalid triplane shape: {0}")]
    InvalidShape(String),
    /// A candle tensor operation (slice / stack / cat / device move)
    /// failed.
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    fn make_plane(channels: usize, res: usize, dev: &Device) -> Tensor {
        // Deterministic ramp so test results are reproducible without
        // pulling rand into a dev-dep.
        let total = channels * res * res;
        let data: Vec<f32> = (0..total).map(|i| i as f32).collect();
        Tensor::from_vec(data, (1, channels, res, res), dev).unwrap()
    }

    #[test]
    fn sample_shape_matches_query() {
        let dev = Device::Cpu;
        let channels = 4;
        let res = 8;
        let planes = [
            make_plane(channels, res, &dev),
            make_plane(channels, res, &dev),
            make_plane(channels, res, &dev),
        ];
        let tri = Triplane::new(planes).unwrap();
        assert_eq!(tri.channels_per_plane(), channels);
        assert_eq!(tri.resolution(), res);

        // Five points spread across [-1, 1]^3 (corners + center).
        let pts = Tensor::from_vec(
            vec![
                -1.0_f32, -1.0, -1.0, //
                1.0, 1.0, 1.0, //
                0.0, 0.0, 0.0, //
                -0.5, 0.25, 0.75, //
                0.5, -0.25, -0.75,
            ],
            (5, 3),
            &dev,
        )
        .unwrap();

        let out = tri.sample(&pts).unwrap();
        assert_eq!(out.dims(), &[5, channels * 3]);
        assert_eq!(out.dtype(), DType::F32);
    }

    #[test]
    fn sample_is_bilinear_not_nearest() {
        // Single-channel 2x2 plane with a horizontal ramp [0, 1] on row 0
        // and [0, 1] on row 1. A point whose `u` lands exactly between the
        // two columns must read the mean of the two texels (0.5), which a
        // nearest-neighbour sampler could never produce.
        let dev = Device::Cpu;
        // plane shape (1, 1, 2, 2); values: row-major [[0,1],[0,1]].
        let p = Tensor::from_vec(vec![0.0f32, 1.0, 0.0, 1.0], (1, 1, 2, 2), &dev).unwrap();
        let tri = Triplane::new([p.clone(), p.clone(), p]).unwrap();
        // align_corners=False: pixel = ((g+1)*2 - 1)/2. For the texel
        // midpoint (between u=0 and u=1) we need pixel = 0.5 => g = 0.
        let pts = Tensor::from_vec(vec![0.0f32, 0.0, 0.0], (1, 3), &dev).unwrap();
        let out = tri.sample(&pts).unwrap().to_vec2::<f32>().unwrap();
        // 3 planes concatenated; every plane reads ~0.5 at u-midpoint.
        for v in &out[0] {
            assert!(
                (*v - 0.5).abs() < 1e-5,
                "expected bilinear midpoint 0.5, got {v}"
            );
        }
    }

    #[test]
    fn new_rejects_mismatched_planes() {
        let dev = Device::Cpu;
        let res = 4;
        let planes = [
            make_plane(4, res, &dev),
            make_plane(4, res, &dev),
            make_plane(5, res, &dev), // channel mismatch
        ];
        let err = Triplane::new(planes).unwrap_err();
        assert!(matches!(err, TriplaneError::InvalidShape(_)));
    }
}
