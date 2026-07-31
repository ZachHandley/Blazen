//! Blazen-specific admin endpoints.
//!
//! These complement the OpenAI-compat surface in
//! [`super::openai_compat`]: they expose lifecycle / introspection verbs
//! the `OpenAI` API doesn't model (adapter load/unload, register-and-load
//! from Hugging Face Hub, status, health, metrics).
//!
//! Routes (all under `/v1/blazen`):
//!
//! - `POST   /adapters/{model_id}/load` — body specifies the adapter
//!   source. Maps to [`crate::server::model_manager::ManagerHandle::load_adapter`].
//! - `DELETE /adapters/{model_id}/{adapter_id}` — unmount an adapter.
//! - `GET    /adapters/{model_id}` — list mounted adapters.
//! - `POST   /models/load_from_hf` — register-and-load from a HF repo.
//! - `GET    /models/{id}/status` — per-model snapshot.
//! - `GET    /health` — liveness probe (no upstream call).
//! - `GET    /metrics` — Prometheus exposition.
//!
//! ## Authentication
//!
//! Every route above **except `/health` and `/metrics`** validates the
//! `Authorization: Bearer <token>` header against `BLAZEN_PEER_TOKEN` via
//! [`crate::auth::validate_bearer`] — the same check the control plane's
//! HTTP/SSE tier (`super::transport`) applies to each of its routes. As
//! there, an unset `BLAZEN_PEER_TOKEN` means the deployment has opted out
//! of shared-secret auth and the check passes; a deployment that serves
//! this router on an untrusted network must set that variable (or front the
//! router with its own mTLS / gateway guard).
//!
//! `/health` and `/metrics` stay unauthenticated deliberately: they take no
//! caller input, mutate nothing, and are the two endpoints infrastructure
//! (load-balancer probes, Prometheus scrapers) reaches before it has any
//! credential to present. `/metrics` exposes only aggregate per-RPC counters
//! and timestamps — see [`super::RestMetrics::render_prometheus`] — never
//! model ids, filesystem paths, or request content.
//!
//! The adapter-listing and per-model-status reads are authenticated along
//! with the mutations: both disclose deployment internals (`source_dir` is a
//! server-side filesystem path, and the status snapshot carries GPU
//! placement and memory figures).

use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json2;

use crate::model_protocol::{
    AdapterMountStrategyWire, AdapterStatusWire, BackendHintWire, ListAdaptersRequest,
    LoadAdapterRequest, LoadFromHfRequest, MODEL_ENVELOPE_VERSION, ModelStatusWire, PoolWire,
    StatusRequest, UnloadAdapterRequest,
};

use super::error::HttpError;
use super::rest_state::RestState;

/// Build the `/v1/blazen/*` sub-router.
pub fn router(state: Arc<RestState>) -> Router {
    Router::new()
        .route("/v1/blazen/adapters/{model_id}/load", post(load_adapter))
        .route(
            "/v1/blazen/adapters/{model_id}/{adapter_id}",
            delete(unload_adapter),
        )
        .route("/v1/blazen/adapters/{model_id}", get(list_adapters))
        .route("/v1/blazen/models/load_from_hf", post(load_from_hf))
        .route("/v1/blazen/models/{model_id}/status", get(model_status))
        .route("/v1/blazen/health", get(health))
        .route("/v1/blazen/metrics", get(metrics))
        .with_state(state)
}

/// Validate the `Authorization: Bearer <token>` header against the
/// configured `BLAZEN_PEER_TOKEN`.
///
/// Mirrors `check_auth` in the control plane's HTTP/SSE tier
/// (`super::transport`) so both HTTP surfaces accept exactly the same
/// credential; the only difference is that failures render as this module's
/// `OpenAI`-shaped [`HttpError::Unauthorized`] rather than the transport
/// tier's error enum.
fn check_auth(headers: &HeaderMap) -> Result<(), HttpError> {
    let raw = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    crate::auth::validate_bearer(raw).map_err(HttpError::unauthorized)
}

// ---------------------------------------------------------------------------
// Adapter load
// ---------------------------------------------------------------------------

/// Source descriptor for an adapter load. Mirrors the `AdapterSource`
/// enum in `blazen_manager` without taking that crate as a dep — both
/// sides serialise to the same JSON shape.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AdapterSourceSpec {
    /// A path on the **server's** filesystem.
    ///
    /// Because that path arrives from the network, it is honoured only when
    /// the operator has nominated a base directory via
    /// [`ADAPTER_BASE_DIR_ENV`](super::rest_state::ADAPTER_BASE_DIR_ENV); the
    /// request path is then canonicalised and must resolve inside it. With no
    /// base directory configured this variant is refused — see
    /// [`confine_local_adapter_dir`].
    LocalFs { path: String },
    /// Hugging Face Hub repo (caller is responsible for prior auth).
    HfHub {
        repo: String,
        #[serde(default)]
        revision: Option<String>,
        #[serde(default)]
        hf_token: Option<String>,
    },
    /// Adapter previously staged in the [`super::ContentStore`] via a
    /// chunked upload. The id is the UUID returned from
    /// `POST /v1/blazen/content`.
    ContentStore { handle: String },
}

#[derive(Debug, Deserialize)]
pub struct LoadAdapterBody {
    pub adapter_id: String,
    pub scale: f32,
    pub source: AdapterSourceSpec,
}

#[derive(Debug, Serialize)]
struct LoadAdapterResponseBody {
    adapter_id: String,
    memory_bytes: u64,
    mount_strategy: &'static str,
}

async fn load_adapter(
    State(state): State<Arc<RestState>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<LoadAdapterBody>,
) -> Result<Json<LoadAdapterResponseBody>, HttpError> {
    check_auth(&headers)?;
    state.metrics.record("load_adapter");
    let adapter_dir = resolve_adapter_dir(&state, &body.source)?;
    let wire = LoadAdapterRequest {
        envelope_version: MODEL_ENVELOPE_VERSION,
        model_id,
        adapter_dir,
        adapter_id: body.adapter_id.clone(),
        scale: body.scale,
    };
    let resp = state.handle.load_adapter(wire).await?;
    Ok(Json(LoadAdapterResponseBody {
        adapter_id: resp.adapter_id,
        memory_bytes: resp.memory_bytes,
        mount_strategy: mount_strategy_name(resp.mount_strategy),
    }))
}

/// Resolve a caller-supplied `local_fs` path against the operator-configured
/// adapter base directory.
///
/// The returned path is always the fully-canonicalised form of a directory
/// that lives inside `base`. Rejects, in order:
///
/// 1. every request, when no base directory is configured — a network-chosen
///    server path is not accepted by default;
/// 2. any path containing a `..` component;
/// 3. an absolute path that is not lexically under the base — checked
///    *before* touching the filesystem, so this cannot be used to probe the
///    existence of paths outside the base;
/// 4. a path whose canonical form escapes the base. `canonicalize` resolves
///    symlinks completely, so a symlink planted inside the base that points
///    outside it resolves to its target and fails here;
/// 5. anything that is not a directory.
fn confine_local_adapter_dir(
    base: Option<&std::path::Path>,
    requested: &str,
) -> Result<String, HttpError> {
    use std::path::{Component, Path};

    let Some(raw_base) = base else {
        return Err(HttpError::forbidden(
            "local_fs adapter sources are disabled; set BLAZEN_ADAPTER_BASE_DIR to the \
             directory adapters may be loaded from, or supply the adapter as an hf_hub \
             repo or a content_store handle",
        ));
    };
    // Canonicalise the base too: it may itself be a symlink (`/tmp` ->
    // `/private/tmp` on macOS), and the authoritative containment test below
    // compares fully-resolved forms.
    let base = std::fs::canonicalize(raw_base).map_err(|e| {
        HttpError::internal(format!(
            "configured adapter base dir {} is unusable: {e}",
            raw_base.display()
        ))
    })?;

    let requested_path = Path::new(requested);
    if requested_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(HttpError::forbidden(
            "adapter path must not contain '..' components",
        ));
    }

    // An absolute path is honoured only if it is already under the base; a
    // relative one is interpreted against the base.
    let candidate = if requested_path.is_absolute() {
        // Cheap lexical pre-filter, so a path outside the base is refused
        // without the server ever stat-ing it — otherwise the distinction
        // between "exists but forbidden" and "does not exist" would turn
        // this endpoint into an existence oracle for the whole filesystem.
        //
        // Accept EITHER spelling of the base: the operator's configured one
        // or its canonical form. The two differ whenever the base is reached
        // through a symlink (`/tmp` -> `/private/tmp` on macOS), and a caller
        // legitimately addressing `<configured base>/lora-1` must not be
        // turned away. Containment is still enforced authoritatively after
        // canonicalisation below.
        if !requested_path.starts_with(raw_base) && !requested_path.starts_with(&base) {
            return Err(HttpError::forbidden(
                "adapter path resolves outside the configured adapter base dir",
            ));
        }
        requested_path.to_path_buf()
    } else {
        base.join(requested_path)
    };

    let resolved = std::fs::canonicalize(&candidate)
        .map_err(|e| HttpError::not_found(format!("adapter path {requested}: {e}")))?;
    if !resolved.starts_with(&base) {
        return Err(HttpError::forbidden(
            "adapter path resolves outside the configured adapter base dir",
        ));
    }
    if !resolved.is_dir() {
        return Err(HttpError::bad_request(format!(
            "adapter path {requested} is not a directory"
        )));
    }
    Ok(resolved.to_string_lossy().into_owned())
}

fn resolve_adapter_dir(state: &RestState, source: &AdapterSourceSpec) -> Result<String, HttpError> {
    match source {
        AdapterSourceSpec::LocalFs { path } => {
            confine_local_adapter_dir(state.adapter_base_dir.as_deref(), path)
        }
        AdapterSourceSpec::HfHub { repo, revision, .. } => {
            // Hosts that wire `LoadAdapter` through a Hugging Face puller
            // expect a `hf://repo[@revision]` URI in `adapter_dir`. This
            // mirrors the convention used by `blazen-manager`'s loader.
            let mut s = format!("hf://{repo}");
            if let Some(rev) = revision {
                s.push('@');
                s.push_str(rev);
            }
            Ok(s)
        }
        AdapterSourceSpec::ContentStore { handle } => {
            let id = uuid::Uuid::parse_str(handle).map_err(|e| {
                HttpError::bad_request(format!("invalid content-store handle: {e}"))
            })?;
            let blob = state.content_store.get(id).ok_or_else(|| {
                HttpError::not_found(format!("unknown content-store handle {id}"))
            })?;
            // For the MVP we materialise the blob into a temp dir under
            // the system tmp root and hand the path to the manager. The
            // manager removes it after consuming. This avoids forcing
            // every backend to learn a new "in-memory blob" code path.
            let dir = std::env::temp_dir().join(format!("blazen-adapter-{id}"));
            std::fs::create_dir_all(&dir).map_err(|e| {
                HttpError::internal(format!("create adapter dir {}: {e}", dir.display()))
            })?;
            // `blob.filename` is whatever the multipart part declared in its
            // `Content-Disposition; filename=` (see
            // `super::uploads::read_multipart_file`), i.e. caller-controlled.
            // Keep only the final component: `Path::join` with an absolute
            // path discards the base entirely, and `../` escapes it, so an
            // unsanitised name here would be an arbitrary file write with
            // attacker-chosen bytes. `file_name` yields `None` for `..`, a
            // bare root, or a trailing `..`, which falls back to the default.
            let filename = blob
                .filename
                .as_deref()
                .map(std::path::Path::new)
                .and_then(std::path::Path::file_name)
                .and_then(std::ffi::OsStr::to_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("adapter.bin");
            let target = dir.join(filename);
            std::fs::write(&target, blob.data.as_slice()).map_err(|e| {
                HttpError::internal(format!("write adapter blob {}: {e}", target.display()))
            })?;
            Ok(dir.to_string_lossy().into_owned())
        }
    }
}

fn mount_strategy_name(s: AdapterMountStrategyWire) -> &'static str {
    match s {
        AdapterMountStrategyWire::Attached => "attached",
        AdapterMountStrategyWire::Rebuilt => "rebuilt",
        AdapterMountStrategyWire::Merged => "merged",
    }
}

// ---------------------------------------------------------------------------
// Adapter unload + list
// ---------------------------------------------------------------------------

async fn unload_adapter(
    State(state): State<Arc<RestState>>,
    Path((model_id, adapter_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<StatusCode, HttpError> {
    check_auth(&headers)?;
    state.metrics.record("unload_adapter");
    let wire = UnloadAdapterRequest {
        envelope_version: MODEL_ENVELOPE_VERSION,
        model_id,
        adapter_id,
    };
    state.handle.unload_adapter(wire).await?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Debug, Serialize)]
struct AdapterListResponse {
    adapters: Vec<AdapterDescriptor>,
}

#[derive(Debug, Serialize)]
struct AdapterDescriptor {
    adapter_id: String,
    scale: f32,
    source_dir: String,
    memory_bytes: u64,
}

impl From<AdapterStatusWire> for AdapterDescriptor {
    fn from(a: AdapterStatusWire) -> Self {
        Self {
            adapter_id: a.adapter_id,
            scale: a.scale,
            source_dir: a.source_dir,
            memory_bytes: a.memory_bytes,
        }
    }
}

async fn list_adapters(
    State(state): State<Arc<RestState>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<AdapterListResponse>, HttpError> {
    check_auth(&headers)?;
    state.metrics.record("list_adapters");
    let wire = ListAdaptersRequest {
        envelope_version: MODEL_ENVELOPE_VERSION,
        model_id,
    };
    let resp = state.handle.list_adapters(wire).await?;
    Ok(Json(AdapterListResponse {
        adapters: resp.adapters.into_iter().map(Into::into).collect(),
    }))
}

// ---------------------------------------------------------------------------
// Models: load_from_hf
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct LoadFromHfBody {
    pub model_id: String,
    pub repo: String,
    #[serde(default)]
    pub memory_estimate_bytes: Option<u64>,
    #[serde(default)]
    pub backend_hint: Option<BackendHintSpec>,
    #[serde(default)]
    pub gguf_file: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub hf_token: Option<String>,
    #[serde(default)]
    pub extra_options: Option<Json2>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendHintSpec {
    Auto,
    MistralRs,
    Candle,
    LlamaCpp,
}

impl From<BackendHintSpec> for BackendHintWire {
    fn from(h: BackendHintSpec) -> Self {
        match h {
            BackendHintSpec::Auto => Self::Auto,
            BackendHintSpec::MistralRs => Self::MistralRs,
            BackendHintSpec::Candle => Self::Candle,
            BackendHintSpec::LlamaCpp => Self::LlamaCpp,
        }
    }
}

#[derive(Debug, Serialize)]
struct LoadFromHfResponseBody {
    chosen_backend: &'static str,
}

async fn load_from_hf(
    State(state): State<Arc<RestState>>,
    headers: HeaderMap,
    Json(body): Json<LoadFromHfBody>,
) -> Result<Json<LoadFromHfResponseBody>, HttpError> {
    check_auth(&headers)?;
    state.metrics.record("load_from_hf");
    let extra_options_json = match &body.extra_options {
        Some(v) => serde_json::to_vec(v)?,
        None => Vec::new(),
    };
    let wire = LoadFromHfRequest {
        envelope_version: MODEL_ENVELOPE_VERSION,
        model_id: body.model_id,
        repo: body.repo,
        memory_estimate_bytes: body.memory_estimate_bytes,
        backend_hint: body.backend_hint.map(Into::into),
        gguf_file: body.gguf_file,
        revision: body.revision,
        hf_token: body.hf_token,
        extra_options_json,
    };
    let resp = state.handle.load_from_hf(wire).await?;
    Ok(Json(LoadFromHfResponseBody {
        chosen_backend: backend_name(resp.chosen_backend),
    }))
}

fn backend_name(b: BackendHintWire) -> &'static str {
    match b {
        BackendHintWire::Auto => "auto",
        BackendHintWire::MistralRs => "mistralrs",
        BackendHintWire::Candle => "candle",
        BackendHintWire::LlamaCpp => "llamacpp",
    }
}

// ---------------------------------------------------------------------------
// Per-model status
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct ModelStatusBody {
    id: String,
    loaded: bool,
    memory_estimate_bytes: u64,
    pool: PoolDescriptor,
    adapters: Vec<AdapterDescriptor>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PoolDescriptor {
    Cpu,
    Gpu { device: u32 },
    Remote,
}

impl From<PoolWire> for PoolDescriptor {
    fn from(p: PoolWire) -> Self {
        match p {
            PoolWire::Cpu => Self::Cpu,
            PoolWire::Gpu(d) => Self::Gpu { device: d },
            PoolWire::Remote => Self::Remote,
        }
    }
}

impl From<ModelStatusWire> for ModelStatusBody {
    fn from(m: ModelStatusWire) -> Self {
        Self {
            id: m.id,
            loaded: m.loaded,
            memory_estimate_bytes: m.memory_estimate_bytes,
            pool: m.pool.into(),
            adapters: m.adapters.into_iter().map(Into::into).collect(),
        }
    }
}

async fn model_status(
    State(state): State<Arc<RestState>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<ModelStatusBody>, HttpError> {
    check_auth(&headers)?;
    state.metrics.record("status");
    let req = StatusRequest {
        envelope_version: MODEL_ENVELOPE_VERSION,
    };
    let snap = state.handle.status(req).await?;
    snap.models
        .into_iter()
        .find(|m| m.id == model_id)
        .map(|m| Json(m.into()))
        .ok_or_else(|| HttpError::not_found(format!("unknown model '{model_id}'")))
}

// ---------------------------------------------------------------------------
// Health + metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct Health {
    status: &'static str,
    envelope_version: u32,
}

async fn health() -> Json<Health> {
    Json(Health {
        status: "ok",
        envelope_version: MODEL_ENVELOPE_VERSION,
    })
}

async fn metrics(State(state): State<Arc<RestState>>) -> Response {
    let body = state.metrics.render_prometheus();
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4"),
    );
    resp
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // These tests hold `crate::auth::ENV_TEST_LOCK` across `.await` points by
    // necessity: the routes read the process-global `BLAZEN_PEER_TOKEN` while
    // a request is in flight, so the guard has to span the whole request.
    // Each `#[tokio::test]` gets its own current-thread runtime driving a
    // single task, so the lint's actual hazard — one task blocking a worker
    // that a lock-holding sibling task needs — cannot arise; contention here
    // is between test harness OS threads, which a std `Mutex` handles.
    #![allow(clippy::await_holding_lock)]

    use super::*;
    use crate::server::model_manager::test_support::MockManagerHandle;
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use tower::ServiceExt;

    /// Build a router whose state has `adapter_base_dir` set explicitly,
    /// rather than inherited from the ambient environment, so these tests
    /// are independent of whether the developer has
    /// `BLAZEN_ADAPTER_BASE_DIR` exported.
    fn router_with_base(base: Option<std::path::PathBuf>) -> (axum::Router, Arc<RestState>) {
        let mut state = RestState::new(MockManagerHandle::new());
        state.adapter_base_dir = base;
        let state = Arc::new(state);
        (router(state.clone()), state)
    }

    fn router_with_mock() -> (axum::Router, Arc<RestState>) {
        router_with_base(None)
    }

    /// Serialize every test in this module against the process-global
    /// `BLAZEN_PEER_TOKEN`, and leave it unset so the bearer check is inert
    /// unless a test opts in via [`TokenGuard`].
    ///
    /// Mirrors the discipline documented on [`crate::auth::ENV_TEST_LOCK`]:
    /// the variable is process-wide, so any test that reads or writes it
    /// must hold this lock for the duration.
    #[allow(unsafe_code)]
    fn env_guard() -> std::sync::MutexGuard<'static, ()> {
        let g = crate::auth::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: the lock above serializes all BLAZEN_PEER_TOKEN mutation
        // across this crate's test binary, so no other thread can be
        // reading the variable while it is being cleared here.
        unsafe { std::env::remove_var(crate::auth::PEER_TOKEN_ENV) };
        g
    }

    /// Holds the env lock with `BLAZEN_PEER_TOKEN` set to a known value, and
    /// clears it again on drop (including on panic) so a failing assertion
    /// cannot leave shared-secret auth switched on for the rest of the run.
    struct TokenGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    impl TokenGuard {
        const TOKEN: &'static str = "s3cret-admin-token";

        #[allow(unsafe_code)]
        fn new() -> Self {
            let g = env_guard();
            // SAFETY: `env_guard` holds the process-wide lock that
            // serializes every read and write of this variable in the test
            // binary.
            unsafe { std::env::set_var(crate::auth::PEER_TOKEN_ENV, Self::TOKEN) };
            Self(g)
        }

        fn header() -> String {
            format!("Bearer {}", Self::TOKEN)
        }
    }

    impl Drop for TokenGuard {
        #[allow(unsafe_code)]
        fn drop(&mut self) {
            // SAFETY: the guard still owns the env lock at drop time.
            unsafe { std::env::remove_var(crate::auth::PEER_TOKEN_ENV) };
        }
    }

    async fn body_json(resp: axum::http::Response<Body>) -> Json2 {
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn body_text(resp: axum::http::Response<Body>) -> String {
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    fn json_request(method: &str, path: &str, body: &Json2) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(body).unwrap()))
            .unwrap()
    }

    /// Same as [`json_request`] but carrying a valid bearer credential.
    fn authed_json_request(method: &str, path: &str, body: &Json2) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .header(header::AUTHORIZATION, TokenGuard::header())
            .body(Body::from(serde_json::to_vec(body).unwrap()))
            .unwrap()
    }

    fn load_body(path: &str) -> Json2 {
        serde_json::json!({
            "adapter_id": "lora-1",
            "scale": 0.5,
            "source": { "type": "local_fs", "path": path },
        })
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let req = Request::builder()
            .method("GET")
            .uri("/v1/blazen/health")
            .body(Body::empty())
            .unwrap();
        let resp = r.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["status"], "ok");
        assert_eq!(v["envelope_version"], MODEL_ENVELOPE_VERSION);
    }

    #[tokio::test]
    async fn metrics_are_prometheus_shaped() {
        let _g = env_guard();
        let (r, state) = router_with_mock();
        // Drive one dispatch through health (doesn't record) and one
        // through list_adapters (does record).
        let req = Request::builder()
            .method("GET")
            .uri("/v1/blazen/adapters/qwen")
            .body(Body::empty())
            .unwrap();
        let _ = r.clone().oneshot(req).await.unwrap();

        let req = Request::builder()
            .method("GET")
            .uri("/v1/blazen/metrics")
            .body(Body::empty())
            .unwrap();
        let resp = r.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let txt = body_text(resp).await;
        assert!(txt.contains("blazen_rest_calls_total"));
        assert!(txt.contains("rpc=\"list_adapters\""));
        let _ = state; // ensure state Arc lives through assert
    }

    /// A legitimate adapter directory inside the configured base still
    /// loads, addressed relative to the base.
    #[tokio::test]
    async fn load_adapter_local_fs_roundtrip() {
        let _g = env_guard();
        let base = tempfile::tempdir().unwrap();
        std::fs::create_dir(base.path().join("lora-1")).unwrap();
        let (r, _) = router_with_base(Some(base.path().to_path_buf()));

        let resp = r
            .oneshot(json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("lora-1"),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["adapter_id"], "lora-1");
        assert_eq!(v["mount_strategy"], "attached");
    }

    /// The same directory addressed by its absolute path is also accepted,
    /// since it is genuinely inside the base — in BOTH spellings of that
    /// path. On macOS a temp dir sits under a symlinked prefix (`/var` ->
    /// `/private/var`), so the operator's configured spelling and the
    /// canonical one differ, and a legitimate caller may use either.
    #[tokio::test]
    async fn load_adapter_local_fs_absolute_path_under_base_ok() {
        let _g = env_guard();
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join("lora-1");
        std::fs::create_dir(&dir).unwrap();
        let (r, _) = router_with_base(Some(base.path().to_path_buf()));

        let canonical = std::fs::canonicalize(&dir).unwrap();
        for spelling in [dir.clone(), canonical] {
            let resp = r
                .clone()
                .oneshot(json_request(
                    "POST",
                    "/v1/blazen/adapters/qwen/load",
                    &load_body(&spelling.to_string_lossy()),
                ))
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "{} should be accepted",
                spelling.display()
            );
        }
    }

    #[tokio::test]
    async fn load_adapter_hf_hub_builds_uri() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let body = serde_json::json!({
            "adapter_id": "lora-1",
            "scale": 1.0,
            "source": {
                "type": "hf_hub",
                "repo": "user/lora",
                "revision": "main",
            },
        });
        let resp = r
            .oneshot(json_request("POST", "/v1/blazen/adapters/qwen/load", &body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn load_adapter_unknown_content_store_handle_404() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let body = serde_json::json!({
            "adapter_id": "lora-1",
            "scale": 0.5,
            "source": { "type": "content_store", "handle": "00000000-0000-0000-0000-000000000000" },
        });
        let resp = r
            .oneshot(json_request("POST", "/v1/blazen/adapters/qwen/load", &body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn load_adapter_bad_content_store_handle_400() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let body = serde_json::json!({
            "adapter_id": "lora-1",
            "scale": 0.5,
            "source": { "type": "content_store", "handle": "not-a-uuid" },
        });
        let resp = r
            .oneshot(json_request("POST", "/v1/blazen/adapters/qwen/load", &body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn unload_adapter_returns_no_content() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let req = Request::builder()
            .method("DELETE")
            .uri("/v1/blazen/adapters/qwen/lora-1")
            .body(Body::empty())
            .unwrap();
        let resp = r.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn list_adapters_empty_ok() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let req = Request::builder()
            .method("GET")
            .uri("/v1/blazen/adapters/qwen")
            .body(Body::empty())
            .unwrap();
        let resp = r.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert!(v["adapters"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn load_from_hf_returns_backend() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let body = serde_json::json!({
            "model_id": "qwen-7b",
            "repo": "Qwen/Qwen3-7B",
        });
        let resp = r
            .oneshot(json_request(
                "POST",
                "/v1/blazen/models/load_from_hf",
                &body,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["chosen_backend"], "mistralrs");
    }

    #[tokio::test]
    async fn model_status_returns_404_for_unknown() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let req = Request::builder()
            .method("GET")
            .uri("/v1/blazen/models/nope/status")
            .body(Body::empty())
            .unwrap();
        let resp = r.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn content_store_blob_materialises_to_tmp() {
        let _g = env_guard();
        let (r, state) = router_with_mock();
        // Stage a tiny blob in the store.
        let id = state.content_store.put(super::super::uploads::StoredBlob {
            filename: Some("adapter.bin".into()),
            content_type: "application/octet-stream".into(),
            data: Arc::new(b"hello".to_vec()),
        });
        let body = serde_json::json!({
            "adapter_id": "lora-1",
            "scale": 0.5,
            "source": { "type": "content_store", "handle": id.to_string() },
        });
        let resp = r
            .oneshot(json_request("POST", "/v1/blazen/adapters/qwen/load", &body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // The temp dir + file should now exist.
        let dir = std::env::temp_dir().join(format!("blazen-adapter-{id}"));
        let path = dir.join("adapter.bin");
        assert!(path.exists(), "expected {} to exist", path.display());
        // Cleanup.
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------
    // Authentication
    // -----------------------------------------------------------------

    /// Every mutating admin route must reject a request that carries no
    /// credential once a token is configured.
    #[tokio::test]
    async fn unauthenticated_mutations_are_rejected() {
        let _t = TokenGuard::new();
        let base = tempfile::tempdir().unwrap();
        std::fs::create_dir(base.path().join("lora-1")).unwrap();
        let (r, _) = router_with_base(Some(base.path().to_path_buf()));

        // Adapter load.
        let resp = r
            .clone()
            .oneshot(json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("lora-1"),
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNAUTHORIZED,
            "adapter load must require a bearer token"
        );

        // Adapter unload.
        let req = Request::builder()
            .method("DELETE")
            .uri("/v1/blazen/adapters/qwen/lora-1")
            .body(Body::empty())
            .unwrap();
        let resp = r.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Register-and-load from Hugging Face.
        let hf = serde_json::json!({ "model_id": "qwen-7b", "repo": "Qwen/Qwen3-7B" });
        let resp = r
            .clone()
            .oneshot(json_request("POST", "/v1/blazen/models/load_from_hf", &hf))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Introspection reads are guarded too: `source_dir` and the status
        // snapshot disclose server-side paths and GPU placement.
        for uri in ["/v1/blazen/adapters/qwen", "/v1/blazen/models/qwen/status"] {
            let req = Request::builder()
                .method("GET")
                .uri(uri)
                .body(Body::empty())
                .unwrap();
            let resp = r.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{uri} must be authenticated"
            );
        }
    }

    /// The same mutation succeeds when it presents the configured token.
    #[tokio::test]
    async fn authenticated_mutation_succeeds() {
        let _t = TokenGuard::new();
        let base = tempfile::tempdir().unwrap();
        std::fs::create_dir(base.path().join("lora-1")).unwrap();
        let (r, _) = router_with_base(Some(base.path().to_path_buf()));

        let resp = r
            .clone()
            .oneshot(authed_json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("lora-1"),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["adapter_id"], "lora-1");

        // And an authenticated read.
        let req = Request::builder()
            .method("GET")
            .uri("/v1/blazen/adapters/qwen")
            .header(header::AUTHORIZATION, TokenGuard::header())
            .body(Body::empty())
            .unwrap();
        let resp = r.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn wrong_token_and_wrong_scheme_are_rejected() {
        let _t = TokenGuard::new();
        let (r, _) = router_with_mock();

        for header_value in ["Bearer not-the-token", "Token s3cret-admin-token"] {
            let req = Request::builder()
                .method("GET")
                .uri("/v1/blazen/adapters/qwen")
                .header(header::AUTHORIZATION, header_value)
                .body(Body::empty())
                .unwrap();
            let resp = r.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{header_value} must not authenticate"
            );
        }
    }

    /// Probe endpoints stay reachable without a credential even when a
    /// token is configured — infrastructure scrapes them before it has one.
    #[tokio::test]
    async fn health_and_metrics_stay_open_when_token_configured() {
        let _t = TokenGuard::new();
        let (r, _) = router_with_mock();

        for uri in ["/v1/blazen/health", "/v1/blazen/metrics"] {
            let req = Request::builder()
                .method("GET")
                .uri(uri)
                .body(Body::empty())
                .unwrap();
            let resp = r.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri} must stay open");
        }
    }

    // -----------------------------------------------------------------
    // `local_fs` path confinement
    // -----------------------------------------------------------------

    /// With no base directory nominated, a network-supplied server path is
    /// refused outright rather than handed to the model backend.
    #[tokio::test]
    async fn local_fs_refused_when_no_base_dir_configured() {
        let _g = env_guard();
        let (r, _) = router_with_mock();
        let resp = r
            .oneshot(json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("/etc"),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    /// `..` segments cannot walk out of the configured base.
    #[tokio::test]
    async fn local_fs_parent_traversal_is_refused() {
        let _g = env_guard();
        let root = tempfile::tempdir().unwrap();
        let base = root.path().join("adapters");
        std::fs::create_dir(&base).unwrap();
        let secret = root.path().join("secret");
        std::fs::create_dir(&secret).unwrap();
        let (r, _) = router_with_base(Some(base.clone()));

        for attempt in ["../secret", "lora/../../secret", "../../etc"] {
            let resp = r
                .clone()
                .oneshot(json_request(
                    "POST",
                    "/v1/blazen/adapters/qwen/load",
                    &load_body(attempt),
                ))
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "traversal {attempt} must be refused"
            );
        }
    }

    /// A symlink planted inside the base that points outside it is refused:
    /// `canonicalize` resolves it to its real target, which fails the
    /// containment check.
    #[cfg(unix)]
    #[tokio::test]
    async fn local_fs_symlink_escape_is_refused() {
        let _g = env_guard();
        let root = tempfile::tempdir().unwrap();
        let base = root.path().join("adapters");
        std::fs::create_dir(&base).unwrap();
        let outside = root.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, base.join("escape")).unwrap();
        let (r, _) = router_with_base(Some(base.clone()));

        let resp = r
            .oneshot(json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("escape"),
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "a symlink out of the base must not be followed"
        );
    }

    /// An absolute path outside the base is refused, and is refused
    /// *without* the server stat-ing it — so the endpoint cannot be used to
    /// probe which paths exist on the host. Both an existing and a
    /// non-existing target must produce the identical response.
    #[tokio::test]
    async fn local_fs_absolute_path_outside_base_is_refused_uniformly() {
        let _g = env_guard();
        let base = tempfile::tempdir().unwrap();
        let (r, _) = router_with_base(Some(base.path().to_path_buf()));

        let mut seen = Vec::new();
        for attempt in ["/etc", "/definitely/not/a/real/path/xyzzy"] {
            let resp = r
                .clone()
                .oneshot(json_request(
                    "POST",
                    "/v1/blazen/adapters/qwen/load",
                    &load_body(attempt),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{attempt}");
            seen.push(body_json(resp).await["error"]["message"].clone());
        }
        assert_eq!(
            seen[0], seen[1],
            "existing and non-existing outside paths must be indistinguishable"
        );
    }

    /// A path inside the base that is a regular file, not a directory, is a
    /// bad request; one that does not exist is a 404.
    #[tokio::test]
    async fn local_fs_non_directory_and_missing_paths_are_rejected() {
        let _g = env_guard();
        let base = tempfile::tempdir().unwrap();
        std::fs::write(base.path().join("a-file"), b"x").unwrap();
        let (r, _) = router_with_base(Some(base.path().to_path_buf()));

        let resp = r
            .clone()
            .oneshot(json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("a-file"),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let resp = r
            .oneshot(json_request(
                "POST",
                "/v1/blazen/adapters/qwen/load",
                &load_body("no-such-adapter"),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    /// Direct coverage of the confinement helper, including the case where
    /// the base itself is reached through a symlink (`/tmp` ->
    /// `/private/tmp` on macOS) — the containment check must compare
    /// canonical forms, not the operator's literal spelling.
    #[test]
    fn confine_helper_truth_table() {
        let root = tempfile::tempdir().unwrap();
        let base = root.path().join("adapters");
        std::fs::create_dir(&base).unwrap();
        let good = base.join("lora-1");
        std::fs::create_dir(&good).unwrap();
        let outside = root.path().join("outside");
        std::fs::create_dir(&outside).unwrap();

        // Unconfigured => always refused.
        assert!(matches!(
            confine_local_adapter_dir(None, "lora-1"),
            Err(HttpError::Forbidden(_))
        ));
        // Relative inside the base => canonical path back.
        let ok = confine_local_adapter_dir(Some(&base), "lora-1").unwrap();
        assert_eq!(
            std::path::Path::new(&ok),
            std::fs::canonicalize(&good).unwrap()
        );
        // Traversal and outside-absolute => refused.
        for bad in ["../outside", "lora-1/../../outside"] {
            assert!(
                matches!(
                    confine_local_adapter_dir(Some(&base), bad),
                    Err(HttpError::Forbidden(_))
                ),
                "{bad} should be forbidden"
            );
        }
        assert!(matches!(
            confine_local_adapter_dir(Some(&base), &outside.to_string_lossy()),
            Err(HttpError::Forbidden(_))
        ));
        // A sibling directory whose name merely shares the base's prefix is
        // NOT inside it — the check is component-wise, not string-prefix.
        let sibling = root.path().join("adapters-evil");
        std::fs::create_dir(&sibling).unwrap();
        assert!(
            matches!(
                confine_local_adapter_dir(Some(&base), &sibling.to_string_lossy()),
                Err(HttpError::Forbidden(_))
            ),
            "adapters-evil must not count as inside adapters"
        );
    }

    // -----------------------------------------------------------------
    // Content-store blob materialisation
    // -----------------------------------------------------------------

    /// A caller-declared multipart filename cannot steer the blob write out
    /// of the per-upload temp directory: only the final path component is
    /// honoured.
    #[tokio::test]
    async fn content_store_filename_traversal_is_sanitised() {
        let _g = env_guard();
        let (r, state) = router_with_mock();
        let victim = std::env::temp_dir().join("blazen-traversal-victim.bin");
        let _ = std::fs::remove_file(&victim);

        let id = state.content_store.put(super::super::uploads::StoredBlob {
            filename: Some("../blazen-traversal-victim.bin".into()),
            content_type: "application/octet-stream".into(),
            data: Arc::new(b"pwned".to_vec()),
        });
        let body = serde_json::json!({
            "adapter_id": "lora-1",
            "scale": 0.5,
            "source": { "type": "content_store", "handle": id.to_string() },
        });
        let resp = r
            .oneshot(json_request("POST", "/v1/blazen/adapters/qwen/load", &body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let dir = std::env::temp_dir().join(format!("blazen-adapter-{id}"));
        assert!(
            !victim.exists(),
            "blob escaped its temp dir to {}",
            victim.display()
        );
        assert!(
            dir.join("blazen-traversal-victim.bin").exists(),
            "blob should land on the basename inside the per-upload dir"
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&victim);
    }
}
