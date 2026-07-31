//! Shared media DTOs for Blazen's capability surfaces.
//!
//! This is a pure leaf crate: it depends only on `serde` and `thiserror`
//! (plus an optional, default-off `candle-core` edge for two error
//! conversions). It exists to break the dependency cycle between
//! `blazen-llm-core` and the media engine crates
//! (`blazen-3d`, `blazen-audio-music`, `blazen-audio-vc`):
//!
//! - `blazen-llm-core` needs the request/result/error DTOs to declare its
//!   `ThreeDProvider` / `MusicProvider` / `VcProvider` capability traits and
//!   the matching `From<…Error> for BlazenError` impls.
//! - The media engine crates need `blazen-llm-core` to implement its
//!   `LocalModel` / `ComputeProvider` traits.
//!
//! Hoisting the shared *types* here lets both sides depend on this leaf
//! instead of each other.
//!
//! Each home crate re-exports the moved types (`pub use
//! blazen_media_types::…`) so its public API and internal call sites are
//! unchanged.

#![deny(missing_docs)]

pub mod music;
pub mod threed;
pub mod vc;

pub use music::{MusicChunk, MusicError};
pub use threed::{
    AnimateRequest, AnimateResult, Animator3dError, PbrMaps, RefineRequest, RefineResult,
    RefineStats, Refiner3dError, RigRequest, RigResult, Rigger3dError, TexturizeRequest,
    TexturizeResult, Texturizer3dError,
};
pub use vc::VcError;
