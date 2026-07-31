//! Tonic server implementation for the `BlazenControlPlane` gRPC service.
//!
//! See [`ControlPlaneServer`] for the entry point. Submodules:
//!
//! - [`registry`] — connected-worker registry with capability index.
//! - [`queue`] — assignment queue (per-capability FIFO).
//! - [`admission`] — server-side admission enforcement.
//! - [`session`] — bidi `WorkerSession` stream handler.
//! - [`rpc`] — unary submit/cancel/describe/list/drain handlers.
//! - [`subscribe`] — server-streaming event subscribers.
//! - [`interceptor`] — bearer-token auth interceptor.

pub mod admission;
pub mod interceptor;
pub mod key_store;
#[cfg(feature = "metrics")]
pub mod metrics_store;
pub mod queue;
pub mod registry;
pub mod rpc;
pub mod service;
pub mod session;
pub mod store;
pub mod subscribe;
#[cfg(feature = "metrics-store-valkey")]
pub mod valkey_metrics_store;
#[cfg(feature = "valkey-store")]
pub mod valkey_store;

// PR5: remote-mode ModelManager server side. Gated behind the
// `model-server` feature so the host can keep the workflow control
// plane without pulling in the model-server symbols (and vice versa).
#[cfg(feature = "model-server")]
pub mod model_manager;
#[cfg(feature = "model-server")]
pub mod model_service;

pub use key_store::{EnvFileKeyStore, KeyStore, SharedKey};
#[cfg(feature = "metrics")]
pub use metrics_store::{
    MemoryMetricsStore, MetricsStore, RunMetricsSummary, RunOutcome, UsageEventMetric,
};
pub use service::ControlPlaneService;
pub use store::{AssignmentStore, MemoryAssignmentStore};
#[cfg(feature = "metrics-store-valkey")]
pub use valkey_metrics_store::ValkeyMetricsStore;
#[cfg(feature = "valkey-store")]
pub use valkey_store::ValkeyAssignmentStore;

#[cfg(feature = "model-server")]
pub use model_manager::{ManagerHandle, ModelServerState};
#[cfg(feature = "model-server")]
pub use model_service::ModelService;

use std::net::SocketAddr;
use std::sync::Arc;

use tokio::sync::broadcast;

use blazen_core::distributed::RunEvent;

use crate::error::ControlPlaneError;

/// Broadcast capacity for the per-server [`RunEvent`] fan-out bus.
/// Subscribers that fall this far behind receive `BroadcastStreamRecvError::Lagged`
/// (silently dropped by the subscribe handlers).
const EVENT_BUS_CAPACITY: usize = 1024;

/// The Blazen control-plane gRPC server.
///
/// Build with [`ControlPlaneServer::new`], optionally configure TLS via
/// [`ControlPlaneServer::with_tls`], then call [`ControlPlaneServer::serve`]
/// to bind a socket and run until shutdown.
pub struct ControlPlaneServer {
    // `node_id` is surfaced to workers via `shared.node_id` in the
    // `Welcome` handshake; the field is retained on the struct for
    // future use (e.g. self-identifying server logs / metrics) and to
    // keep the constructor signature stable across phases.
    #[allow(dead_code)]
    pub(crate) node_id: String,
    pub(crate) shared: Arc<SharedState>,
    pub(crate) tls: Option<tonic::transport::ServerTlsConfig>,
    #[cfg(any(feature = "http-transport", feature = "http-rest"))]
    pub(crate) http_addr: Option<SocketAddr>,
    /// Optional model-manager handle. When set (via
    /// [`ControlPlaneServer::with_model_manager`]) the OpenAI-compatible
    /// REST surface (`crate::http::build_router`) is mounted on the HTTP
    /// listener alongside (or instead of) the `http-transport` SSE bridge.
    #[cfg(feature = "http-rest")]
    pub(crate) model_manager: Option<std::sync::Arc<dyn ManagerHandle>>,
    /// OTLP + Prometheus exporter for terminal run metrics. Set either by
    /// the env-driven auto-enable in [`Self::new`] (mirrored onto the queue
    /// there) or explicitly via [`Self::with_metrics_otlp`]. Retained on the
    /// struct so a later [`Self::with_store`] rebuild can re-wire it into the
    /// freshly-constructed queue.
    #[cfg(feature = "metrics-otlp")]
    pub(crate) metrics_exporter: Option<crate::telemetry::MetricsExporter>,
}

/// Shared state owned by the server and shared with every handler /
/// session task. All fields are `Arc`s or contain interior mutability so
/// the struct itself does not need to be wrapped.
pub struct SharedState {
    pub registry: registry::WorkerRegistry,
    pub queue: queue::AssignmentQueue,
    pub admission: admission::Admission,
    /// Local node identifier surfaced to workers in `Welcome`.
    pub node_id: String,
    /// Per-server broadcast bus for [`RunEvent`]s. Producers: worker
    /// `Event` frames (via [`session::handle_worker_session`]) plus
    /// queue status transitions (via [`queue::AssignmentQueue`]'s
    /// `mark_*` / `update_run_to_running` mutators). Consumers: the
    /// `SubscribeRunEvents` / `SubscribeAll` server-streaming handlers
    /// and (when `http-transport` is on) the matching SSE routes.
    pub events: broadcast::Sender<RunEvent>,
    /// Per-place provider-key store. The session handler consults this on
    /// a worker `KeyRequest`, scoping the lookup to the worker's
    /// server-authenticated place. Defaults to
    /// [`key_store::EnvFileKeyStore`]; override with
    /// [`ControlPlaneServer::with_key_store`]. Keys resolved here NEVER
    /// touch an [`Assignment`](crate::protocol::Assignment) and are never
    /// logged.
    pub key_store: Arc<dyn key_store::KeyStore>,
    /// Run-usage metrics sink. The `WorkerSession` relay records each
    /// `UsageEvent` here ([`session::handle_worker_frame`]) and the queue's
    /// terminal mutators record the [`RunOutcome`](metrics_store::RunOutcome).
    /// Defaults to an in-process [`MemoryMetricsStore`]; override with
    /// [`ControlPlaneServer::with_metrics_store`]. Shared (by `Arc`) with the
    /// queue so both relay and terminal paths accumulate into the same store.
    #[cfg(feature = "metrics")]
    pub metrics_store: Arc<dyn metrics_store::MetricsStore>,
    /// Per-session state for the HTTP/SSE worker tier. Keyed by
    /// `session_id` returned to the worker by `worker_register`. Each
    /// entry's `outbound_rx` is taken exactly once by the matching
    /// `worker_stream` handler.
    #[cfg(feature = "http-transport")]
    pub http_sessions: dashmap::DashMap<uuid::Uuid, Arc<crate::http::HttpWorkerState>>,
}

impl SharedState {
    /// Mint + seal a per-job content key to a target node's accepted agreement
    /// material via the installed [`JobKeySealer`](crate::seams::JobKeySealer),
    /// deliver the resulting OPAQUE sealed blob over that node's authenticated
    /// `WorkerSession`, and return the opaque cleartext
    /// [`JobKeyHandle`](crate::seams::JobKeyHandle) to the caller (e.g. to
    /// encrypt the run's weight shards).
    ///
    /// This is the per-job key-delivery seam `ZataNexus` drives at assignment
    /// time. The public control plane holds no confidentiality logic: the
    /// injected sealer produces the opaque blob, and only ciphertext ever
    /// travels the wire. With no sealer installed the fail-closed default
    /// errors — the control plane never ships an unsealed per-job key.
    ///
    /// # Errors
    /// Returns [`ControlPlaneError`] when the node is not connected, advertised
    /// no accepted agreement key (so no target to seal to), no sealer is
    /// installed / the seal fails, or the worker's outbound channel is closed.
    pub async fn deliver_job_key(
        &self,
        node_id: &str,
        run_id: uuid::Uuid,
    ) -> Result<crate::seams::JobKeyHandle, ControlPlaneError> {
        let session_id = self.registry.session_for_node(node_id).ok_or_else(|| {
            ControlPlaneError::Transport(format!("no connected session for node {node_id}"))
        })?;
        let handle = self.registry.get(session_id).ok_or_else(|| {
            ControlPlaneError::Transport(format!("session vanished for node {node_id}"))
        })?;
        let agreement_pubkey = handle.agreement_pubkey.ok_or_else(|| {
            ControlPlaneError::Transport(format!(
                "node {node_id} advertised no accepted agreement key; \
                 cannot seal a per-job key to it"
            ))
        })?;

        let (sealed, key_handle) = crate::seams::job_key_sealer()
            .seal(&agreement_pubkey, run_id.as_bytes())
            .map_err(|e| ControlPlaneError::Transport(format!("seal per-job key: {e}")))?;

        let frame = crate::protocol::ServerToWorker::JobKey(crate::protocol::JobKeyDelivery {
            envelope_version: crate::protocol::ENVELOPE_VERSION,
            run_id,
            sealed,
        });
        handle.outbound.send(frame).await.map_err(|_| {
            ControlPlaneError::Transport(format!(
                "worker outbound closed before JobKey could be sent to {node_id}"
            ))
        })?;
        Ok(key_handle)
    }
}

impl ControlPlaneServer {
    /// Build a fresh server with an empty registry and queue.
    #[must_use]
    pub fn new(node_id: impl Into<String>) -> Self {
        let node_id = node_id.into();
        let (events_tx, _) = broadcast::channel(EVENT_BUS_CAPACITY);
        #[cfg(feature = "metrics")]
        let metrics_store: Arc<dyn metrics_store::MetricsStore> =
            Arc::new(metrics_store::MemoryMetricsStore::new());
        // Auto-enable: when `metrics-otlp` is compiled in, env-enable the
        // OTLP + Prometheus exporter (see [`auto_metrics_exporter`]). The
        // resulting exporter is wired into the queue AND retained on the
        // struct so a later `with_store` rebuild can re-attach it.
        #[cfg(feature = "metrics-otlp")]
        let metrics_exporter = auto_metrics_exporter();
        #[cfg(feature = "metrics")]
        let queue = {
            let q = queue::AssignmentQueue::with_events(events_tx.clone());
            // When the `metrics` feature is compiled in, every run is observed
            // into the default in-memory store.
            #[cfg(feature = "metrics-otlp")]
            let q = q.with_metrics(metrics_store.clone(), metrics_exporter.clone());
            #[cfg(not(feature = "metrics-otlp"))]
            let q = q.with_metrics(metrics_store.clone());
            q
        };
        #[cfg(not(feature = "metrics"))]
        let queue = queue::AssignmentQueue::with_events(events_tx.clone());
        let shared = Arc::new(SharedState {
            registry: registry::WorkerRegistry::new(),
            queue,
            admission: admission::Admission::new(),
            node_id: node_id.clone(),
            events: events_tx,
            key_store: key_store::default_key_store(),
            #[cfg(feature = "metrics")]
            metrics_store,
            #[cfg(feature = "http-transport")]
            http_sessions: dashmap::DashMap::new(),
        });
        Self {
            node_id,
            shared,
            tls: None,
            #[cfg(any(feature = "http-transport", feature = "http-rest"))]
            http_addr: None,
            #[cfg(feature = "http-rest")]
            model_manager: None,
            #[cfg(feature = "metrics-otlp")]
            metrics_exporter,
        }
    }

    /// Attach a TLS configuration. See [`crate::tls`].
    #[must_use]
    pub fn with_tls(mut self, tls: tonic::transport::ServerTlsConfig) -> Self {
        self.tls = Some(tls);
        self
    }

    /// Replace the default in-memory [`AssignmentStore`] with a
    /// caller-supplied implementation. Use this to wire in a
    /// Valkey-backed store (or any other durable backing) so queue
    /// mutations survive a control-plane restart.
    ///
    /// Builder-style: must be called BEFORE [`Self::serve`]. Internally
    /// rebuilds the [`SharedState`] so the queue is constructed against
    /// the supplied store. The previous `SharedState` is dropped; any
    /// references handed out before this call (none, in normal builder
    /// flow) would be orphaned.
    #[must_use]
    pub fn with_store(mut self, store: Arc<dyn store::AssignmentStore>) -> Self {
        let (events_tx, _) = broadcast::channel(EVENT_BUS_CAPACITY);
        // Preserve any previously-configured key store across the rebuild —
        // builder-method ordering must not silently drop a key store the
        // caller set with `with_key_store` first.
        let key_store = self.shared.key_store.clone();
        // Preserve the previously-configured metrics store + exporter across
        // the rebuild for the same reason (`with_metrics_store` /
        // `with_metrics_otlp` may have run first).
        #[cfg(feature = "metrics")]
        let metrics_store = self.shared.metrics_store.clone();
        #[cfg(feature = "metrics")]
        let queue = {
            let q = queue::AssignmentQueue::with_events_and_store(events_tx.clone(), store);
            #[cfg(feature = "metrics-otlp")]
            let q = q.with_metrics(metrics_store.clone(), self.metrics_exporter.clone());
            #[cfg(not(feature = "metrics-otlp"))]
            let q = q.with_metrics(metrics_store.clone());
            q
        };
        #[cfg(not(feature = "metrics"))]
        let queue = queue::AssignmentQueue::with_events_and_store(events_tx.clone(), store);
        let new_shared = Arc::new(SharedState {
            registry: registry::WorkerRegistry::new(),
            queue,
            admission: admission::Admission::new(),
            node_id: self.node_id.clone(),
            events: events_tx,
            key_store,
            #[cfg(feature = "metrics")]
            metrics_store,
            #[cfg(feature = "http-transport")]
            http_sessions: dashmap::DashMap::new(),
        });
        self.shared = new_shared;
        self
    }

    /// Replace the default [`key_store::EnvFileKeyStore`] with a
    /// caller-supplied [`key_store::KeyStore`]. Use this to wire in a
    /// tenant-aware secret manager so the control plane can serve per-place
    /// provider keys to workers over the authenticated session.
    ///
    /// Builder-style: must be called BEFORE [`Self::serve`]. Mutates the
    /// existing [`SharedState`] in place via `Arc::make_mut`-free swap — the
    /// field is the only thing replaced, so any sibling builder
    /// (`with_store`) ordering is preserved.
    ///
    /// # Panics
    ///
    /// Panics only if the internal `SharedState` `Arc` is unexpectedly
    /// shared at build time (it is not in the normal builder flow, where
    /// the server holds the sole reference until `serve`).
    #[must_use]
    pub fn with_key_store(mut self, key_store: Arc<dyn key_store::KeyStore>) -> Self {
        let shared = Arc::get_mut(&mut self.shared)
            .expect("SharedState must be uniquely held during builder configuration");
        shared.key_store = key_store;
        self
    }

    /// Replace the default in-process [`metrics_store::MemoryMetricsStore`]
    /// with a caller-supplied [`metrics_store::MetricsStore`] — e.g. the
    /// Valkey-backed
    /// [`ValkeyMetricsStore`](metrics_store::super::valkey_metrics_store::ValkeyMetricsStore)
    /// so per-run usage accumulation is durable across horizontally-scaled
    /// control-plane replicas. Mirrors [`Self::with_store`]: the store is
    /// shared (by `Arc`) between the `WorkerSession` usage relay
    /// ([`SharedState::metrics_store`]) and the queue's terminal-outcome path,
    /// so both observe the same accumulator.
    ///
    /// Builder-style: call BEFORE [`Self::serve`]. Mutates the existing
    /// [`SharedState`] + queue in place via `Arc::get_mut`.
    ///
    /// # Panics
    ///
    /// Panics if the internal `SharedState` `Arc` is unexpectedly shared at
    /// build time (it is not in the normal builder flow).
    #[cfg(feature = "metrics")]
    #[must_use]
    pub fn with_metrics_store(
        mut self,
        metrics_store: Arc<dyn metrics_store::MetricsStore>,
    ) -> Self {
        let shared = Arc::get_mut(&mut self.shared)
            .expect("SharedState must be uniquely held during builder configuration");
        shared.metrics_store = metrics_store.clone();
        shared.queue.set_metrics_store(metrics_store);
        self
    }

    /// Explicitly install the OTLP + Prometheus run-metrics exporter from
    /// `config`, overriding the env-driven auto-enable performed in
    /// [`Self::new`]. Calls [`MetricsExporter::init`](crate::telemetry::MetricsExporter::init),
    /// which installs the OTLP tracing layer (idempotent across the process)
    /// and, when `config.prometheus_port` is set, the Prometheus `/metrics`
    /// listener — then wires the exporter into the queue so every terminal
    /// run summary is pushed out.
    ///
    /// Builder-style: call BEFORE [`Self::serve`].
    ///
    /// # Panics
    ///
    /// Panics if the internal `SharedState` `Arc` is unexpectedly shared at
    /// build time (it is not in the normal builder flow).
    #[cfg(feature = "metrics-otlp")]
    #[must_use]
    pub fn with_metrics_otlp(mut self, config: crate::telemetry::MetricsExporterConfig) -> Self {
        let exporter = crate::telemetry::MetricsExporter::init(config);
        self.metrics_exporter = Some(exporter.clone());
        let shared = Arc::get_mut(&mut self.shared)
            .expect("SharedState must be uniquely held during builder configuration");
        shared.queue.set_metrics_exporter(Some(exporter));
        self
    }

    /// Additionally serve the HTTP listener on `addr`. With the
    /// `http-transport` feature this mounts the HTTP/SSE worker tier; with
    /// the `http-rest` feature (and a handle set via
    /// [`Self::with_model_manager`]) it mounts the OpenAI-compatible REST
    /// surface. When both features are enabled, both routers are merged
    /// onto this single listener.
    #[cfg(any(feature = "http-transport", feature = "http-rest"))]
    #[must_use]
    pub fn with_http(mut self, addr: SocketAddr) -> Self {
        self.http_addr = Some(addr);
        self
    }

    /// Attach a model-manager handle, enabling the OpenAI-compatible REST
    /// surface (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`,
    /// the `/v1/blazen/*` admin routes, etc.) on the HTTP listener
    /// configured via [`Self::with_http`]. Requires the `http-rest`
    /// feature. Without a handle, the REST router is not mounted even if
    /// `http-rest` is compiled in.
    #[cfg(feature = "http-rest")]
    #[must_use]
    pub fn with_model_manager(mut self, handle: std::sync::Arc<dyn ManagerHandle>) -> Self {
        self.model_manager = Some(handle);
        self
    }

    /// Bind the gRPC service to `addr` and serve until the future is
    /// dropped. Auth via [`crate::server::interceptor::BearerAuthInterceptor`]
    /// is always installed.
    ///
    /// To additionally serve the HTTP/SSE worker tier (for browsers / wasi),
    /// build the server with the `http-transport` feature enabled and call
    /// [`ControlPlaneServer::with_http`] before `serve`.
    ///
    /// Downstream services that need to attach their own auth / context
    /// (e.g. JWT validation, per-caller `CallerCtx` in request extensions)
    /// should call [`Self::serve_with_interceptor`] instead — this method
    /// is a thin wrapper that supplies the default
    /// [`crate::server::interceptor::BearerAuthInterceptor`].
    ///
    /// # Errors
    ///
    /// Returns [`ControlPlaneError::Transport`] for any bind / TLS / accept
    /// failure.
    pub async fn serve(self, addr: SocketAddr) -> Result<(), ControlPlaneError> {
        use crate::server::interceptor::BearerAuthInterceptor;
        self.serve_with_interceptor(addr, BearerAuthInterceptor::new())
            .await
    }

    /// Like [`Self::serve`], but allows the caller to supply a custom tonic
    /// [`tonic::service::Interceptor`] instead of the default
    /// [`crate::server::interceptor::BearerAuthInterceptor`].
    ///
    /// Useful for downstream services that have their own auth layer
    /// (e.g. JWT validation) and want to attach a `CallerCtx` to each
    /// gRPC request's extensions before the handler runs.
    ///
    /// # Errors
    ///
    /// Returns [`ControlPlaneError::Transport`] for any bind / TLS / accept
    /// failure, identical to [`Self::serve`].
    pub async fn serve_with_interceptor<I>(
        self,
        addr: SocketAddr,
        interceptor: I,
    ) -> Result<(), ControlPlaneError>
    where
        I: tonic::service::Interceptor + Clone + Send + Sync + 'static,
    {
        use crate::pb::blazen_control_plane_server::BlazenControlPlaneServer;
        use crate::server::service::ControlPlaneService;

        // Cold-start recovery: re-hydrate the queue's in-memory cache
        // from the persisted [`AssignmentStore`] before accepting any
        // gRPC connections. With the default in-memory store this is a
        // no-op; with a durable store (e.g. Valkey) it surrenders work
        // owned by the previous process back into the pending pool.
        self.shared.queue.recover_from_store().await?;

        let service = ControlPlaneService::new(self.shared.clone());
        let svc = BlazenControlPlaneServer::with_interceptor(service, interceptor);

        let mut builder = tonic::transport::Server::builder();
        builder = builder
            .http2_keepalive_interval(Some(std::time::Duration::from_secs(20)))
            .http2_keepalive_timeout(Some(std::time::Duration::from_secs(20)))
            .tcp_keepalive(Some(std::time::Duration::from_secs(30)));
        if let Some(tls) = self.tls {
            builder = builder
                .tls_config(tls)
                .map_err(|e| ControlPlaneError::Tls(e.to_string()))?;
        }

        // Build ONE merged axum router from whichever HTTP surfaces are
        // enabled and serve it on the single `http_addr` listener. The
        // transport SSE bridge (`/v1/cp/*`) and the OpenAI-compat REST
        // surface (`/v1/chat/completions`, `/v1/embeddings`, …) live in
        // disjoint path namespaces, so `Router::merge` is collision-free.
        #[cfg(any(feature = "http-transport", feature = "http-rest"))]
        let http_handle: Option<tokio::task::JoinHandle<Result<(), ControlPlaneError>>> = {
            #[allow(unused_mut)]
            let mut router = axum::Router::new();
            // `http-transport` always contributes a router when compiled in;
            // `http-rest` only contributes when a handle was supplied.
            #[allow(unused_mut)]
            let mut mounted = cfg!(feature = "http-transport");

            #[cfg(feature = "http-transport")]
            {
                router = router.merge(crate::http::router(self.shared.clone()));
            }

            #[cfg(feature = "http-rest")]
            if let Some(handle) = self.model_manager.clone() {
                router = router.merge(crate::http::build_router(handle));
                mounted = true;
            }

            match (self.http_addr, mounted) {
                (Some(http_addr), true) => {
                    let handle = tokio::spawn(async move {
                        let listener = tokio::net::TcpListener::bind(http_addr)
                            .await
                            .map_err(|e| ControlPlaneError::Transport(format!("bind http: {e}")))?;
                        axum::serve(listener, router)
                            .await
                            .map_err(|e| ControlPlaneError::Transport(format!("axum serve: {e}")))
                    });
                    Some(handle)
                }
                _ => None,
            }
        };

        let grpc_result = builder
            .add_service(svc)
            .serve(addr)
            .await
            .map_err(|e| ControlPlaneError::Transport(format!("grpc serve: {e}")));

        #[cfg(any(feature = "http-transport", feature = "http-rest"))]
        if let Some(handle) = http_handle {
            handle.abort();
            // Ignore JoinError — abort is the normal shutdown path.
            let _ = handle.await;
        }

        grpc_result
    }
}

/// Env-driven auto-enable for the run-metrics OTLP + Prometheus exporter.
///
/// Called once from [`ControlPlaneServer::new`] when the `metrics-otlp`
/// feature is compiled in. The exporter is installed by default (the whole
/// point of compiling the feature in is to export); set
/// `BLAZEN_METRICS_OTLP=0` / `false` / `off` to opt out at runtime without
/// recompiling. The OTLP endpoint is resolved from `BLAZEN_OTLP_ENDPOINT`
/// (see [`crate::telemetry::MetricsExporterConfig`]); the Prometheus
/// `/metrics` listener is started only when `BLAZEN_METRICS_PROMETHEUS_PORT`
/// names a port.
///
/// [`ControlPlaneServer::with_metrics_otlp`] overrides whatever this returns.
#[cfg(feature = "metrics-otlp")]
fn auto_metrics_exporter() -> Option<crate::telemetry::MetricsExporter> {
    let disabled = std::env::var("BLAZEN_METRICS_OTLP").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off"
        )
    });
    if disabled {
        return None;
    }
    let prometheus_port = std::env::var("BLAZEN_METRICS_PROMETHEUS_PORT")
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok());
    let config = crate::telemetry::MetricsExporterConfig {
        prometheus_port,
        ..crate::telemetry::MetricsExporterConfig::default()
    };
    Some(crate::telemetry::MetricsExporter::init(config))
}
