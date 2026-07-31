//! # Blazen Control Plane
//!
//! Distributed workflow control plane for Blazen. Unlike [`blazen_peer`],
//! which models a flat mesh of peer processes that dial each other
//! directly, this crate provides a **central server that workers connect
//! into**. The control plane owns the authoritative view of running
//! workflows, the worker registry, and the assignment queue; workers and
//! orchestrators are clients of it.
//!
//! ## Topology
//!
//! ```text
//!   orchestrator ──┐
//!                  │  unary + server-stream RPCs
//!                  ▼
//!         BlazenControlPlane (server)
//!                  ▲
//!                  │  bidi `WorkerSession` stream
//!   worker ────────┘  (worker opens the connection)
//! ```
//!
//! Workers always open the connection outbound. This inverts the
//! [`blazen_peer`] model (where peers are equal and either side can dial)
//! and makes the system NAT-friendly: only the control plane needs to be
//! reachable on a public address.
//!
//! ## Admission modes
//!
//! Three admission modes will be supported (see [`server`]):
//!
//! 1. **Open** — any client with the shared bearer token can register.
//! 2. **Allowlist** — workers must present an identity that matches a
//!    configured allowlist (mTLS subject DN, JWT claim, …).
//! 3. **Signed-handshake** — workers present a signed enrollment token
//!    issued out-of-band; the control plane verifies the signature.
//!
//! ## Wire format
//!
//! The gRPC schema (see [`pb`]) is intentionally minimal: every RPC takes
//! a single `PostcardRequest { bytes postcard_payload }` and returns a
//! `PostcardResponse { bytes postcard_payload }`. The actual payload
//! types live in [`protocol`] and are serialized with [`postcard`].
//! Per-message versioning is carried by an `envelope_version` field on
//! each payload struct (see [`protocol::ENVELOPE_VERSION`]) — the proto
//! schema itself never has to change to add a new field.
//!
//! ## Feature flags
//!
//! - `server` (default): build the tonic server-side service.
//! - `client` (default): build the tonic client stubs used by both
//!   workers and orchestrators.
//! - `http-transport`: build an [`axum`]-based HTTP/SSE bridge for
//!   environments that cannot speak HTTP/2 (browsers, some serverless
//!   platforms). Mirrors the trick [`blazen_peer`] uses for the
//!   wasi-http fallback.
//! - `http-rest`: build the OpenAI-compatible REST + Blazen-admin
//!   endpoints on top of the `ManagerHandle` trait. See
//!   [`http::build_router`] for the entry point.

// The generated tonic/prost types and the gRPC server / client that consume
// them are unavailable on wasm32-wasi* (tonic does not compile there). The
// `http` module under the `http-transport` feature is the wasm-friendly
// alternative for those targets.
#[cfg(not(any(target_os = "wasi", target_arch = "wasm32")))]
#[allow(clippy::all, clippy::pedantic)]
pub mod pb {
    //! Generated tonic/prost types for the `blazen.controlplane.v1`
    //! service.
    //!
    //! This module is produced by [`tonic_prost_build`] from
    //! `proto/blazen_controlplane.proto` at build time. The contents are
    //! intentionally not part of the public API — consumers should use
    //! [`super::protocol`] for the postcard-encoded payload types and the
    //! [`super::server`] / [`super::client`] / [`super::worker`] modules
    //! for the transport.
    tonic::include_proto!("blazen.controlplane.v1");
}

/// Generated tonic/prost types for the PR5 `blazen.modelserver.v1`
/// service. Same envelope shape as [`pb`] but a separate proto package
/// so the generated service trait doesn't collide.
#[cfg(all(
    any(feature = "model-server", feature = "model-client"),
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
#[allow(clippy::all, clippy::pedantic)]
pub mod model_pb {
    tonic::include_proto!("blazen.modelserver.v1");
}

pub mod auth;
pub mod error;
pub mod protocol;
// Injectable open-core seams for per-job key delivery + registration
// trust-label policy. Definitions only — the confidentiality construction and
// the enforcement policy live in the installed implementor, never here (this
// crate publishes; it carries only the opaque wire envelope + these seams).
pub mod seams;

// PR5: postcard wire types for the BlazenModelServer service. Built
// unconditionally — the types are pure data and may be useful in
// bindings that don't pull in the tonic server / client.
pub mod model_protocol;

#[cfg(not(any(target_os = "wasi", target_arch = "wasm32")))]
pub mod tls;

#[cfg(all(
    feature = "server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub mod server;

// Run-metrics telemetry exporter (OTLP spans + Prometheus). Depends on the
// `server::metrics_store` types, so it shares the `server` + native gating;
// it additionally needs `metrics-otlp` for the `blazen-telemetry` dep.
#[cfg(all(
    feature = "metrics-otlp",
    feature = "server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub mod telemetry;

#[cfg(feature = "client")]
pub mod worker;

// P5 wiring: bridge blazen-llm's local-model fallback seam onto the control
// plane's in-process `ManagerHandle`. Needs the `model-server` `ManagerHandle`
// trait + the model-protocol wire structs.
#[cfg(all(
    feature = "model-server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub mod model_adapter;

#[cfg(feature = "client")]
pub mod client;

#[cfg(any(feature = "http-transport", feature = "http-rest"))]
pub mod http;

pub use error::ControlPlaneError;
pub use seams::{
    AgreementVerifier, JobKeyHandle, JobKeySealer, NoJobKeySealer, NoTrustSanitizer,
    RejectAgreementVerifier, TrustLabelSanitizer, agreement_verifier, install_agreement_verifier,
    install_job_key_sealer, install_trust_sanitizer, job_key_sealer, trust_sanitizer,
};

#[cfg(feature = "client")]
pub use client::{Client, ControlPlaneKeyClient};

#[cfg(feature = "client")]
pub use worker::{
    AssignmentContext, AssignmentFailure, AssignmentHandler, RetryPolicy, Worker, WorkerConfig,
};

#[cfg(all(
    feature = "server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use server::{
    AssignmentStore, ControlPlaneServer, EnvFileKeyStore, KeyStore, MemoryAssignmentStore,
    SharedKey,
};

#[cfg(all(
    feature = "server",
    feature = "valkey-store",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use server::ValkeyAssignmentStore;

#[cfg(all(
    feature = "metrics",
    feature = "server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use server::{
    MemoryMetricsStore, MetricsStore, RunMetricsSummary, RunOutcome, UsageEventMetric,
};

#[cfg(all(
    feature = "server",
    feature = "metrics-store-valkey",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use server::ValkeyMetricsStore;

#[cfg(all(
    feature = "metrics-otlp",
    feature = "server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use telemetry::{MetricsExporter, MetricsExporterConfig};

// PR5: re-exports for the BlazenModelServer service.
#[cfg(all(
    feature = "model-server",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use server::{ManagerHandle, ModelServerState, ModelService};

#[cfg(all(
    feature = "model-client",
    not(any(target_os = "wasi", target_arch = "wasm32"))
))]
pub use client::ModelClient;

// PR5 phase 2: re-exports for the OpenAI-compat REST surface.
#[cfg(feature = "http-rest")]
pub use http::{
    ContentStore, HttpError as RestHttpError, RestMetrics, RestState, StoredBlob, build_router,
    build_router_with_state,
};
