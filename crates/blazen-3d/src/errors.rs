//! Error types for the four 3D-pipeline capability traits.
//!
//! The canonical definitions now live in the `blazen-media-types` leaf
//! crate (so both `blazen-3d` and `blazen-llm-core` can depend on the
//! types without forming a cycle). They are re-exported here unchanged so
//! this crate's public API and internal `use crate::errors::…` paths keep
//! working.

pub use blazen_media_types::{Animator3dError, Refiner3dError, Rigger3dError, Texturizer3dError};
