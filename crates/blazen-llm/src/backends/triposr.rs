//! `TripoSR` bridge — moved to `blazen-3d`.
//!
//! The `ComputeProvider` + `ThreeDGeneration` impls for
//! `blazen_3d::backends::triposr::TripoSrBackend` previously lived here
//! to work around a `blazen-llm -> blazen-3d -> blazen-llm` dep cycle.
//!
//! That cycle is gone: the shared compute / media types now live in
//! `blazen-llm-core`, and `blazen-3d` depends on `blazen-llm-core`
//! one-way. The impls therefore moved into `blazen-3d` (see
//! `blazen-3d/src/model_impl.rs`), where `TripoSrBackend` is a local
//! type and Rust's orphan rule is satisfied without the bridge crate.
//!
//! The impls remain reachable from this facade via the `blazen-3d`
//! dependency, e.g.
//! `<blazen_3d::backends::triposr::TripoSrBackend as crate::compute::ThreeDGeneration>::generate_3d`.
