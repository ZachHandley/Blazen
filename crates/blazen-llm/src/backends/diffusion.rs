//! The `blazen-image-diffusion` compute-trait bridge moved into that crate.
//!
//! The `impl ComputeProvider`, `impl ImageGeneration`, and `impl LocalModel`
//! for [`blazen_image_diffusion::DiffusionProvider`] now live in
//! `blazen-image-diffusion::model_impl` (the crate that owns the type), so the
//! orphan rule is satisfied without routing the impls through this facade.
//! The trait impls are still reachable here via the facade's
//! `blazen-image-diffusion` dependency.
