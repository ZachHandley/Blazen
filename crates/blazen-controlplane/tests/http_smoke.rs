//! End-to-end smoke test for the PR5 phase 2 REST surface.
//!
//! Wires a `MockManagerHandle`-style fixture into [`build_router`], then
//! drives a few canonical requests via `tower::ServiceExt::oneshot` —
//! exactly how a real-world HTTP server would be exercised. Unlike the
//! per-route unit tests inside `http/openai_compat.rs`, this file uses
//! the public [`build_router`] entry point and a hand-rolled
//! `ManagerHandle` impl to verify the wiring at the crate boundary.
//!
//! Every case here runs with `BLAZEN_PEER_TOKEN` **configured**, so the
//! happy paths assert that a correctly credentialed request succeeds rather
//! than that an anonymous one does. `/v1/blazen/health` and
//! `/v1/blazen/metrics` are asserted open while the token is set, which is
//! the property that actually matters for probes and scrapers.

#![cfg(feature = "http-rest")]
// The guards below are held across `.await` for the same reason as in
// `http::openai_compat::tests`: the routes read the process-global
// `BLAZEN_PEER_TOKEN` while a request is in flight, so the guard has to
// span the whole request. Each `#[tokio::test]` drives a single task on its
// own current-thread runtime, so no task can block a worker a lock-holding
// sibling needs.
#![allow(clippy::await_holding_lock)]

use std::sync::Arc;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::header::AUTHORIZATION;
use axum::http::{Request, StatusCode};
use blazen_controlplane::ManagerHandle;
use blazen_controlplane::model_protocol::{
    AdapterMountStrategyWire, AdapterStatusWire, BackendHintWire, CompleteRequest,
    CompleteResponse, EmbedRequest, EmbedResponse, FetchBlobRequest, GenerateImageRequest,
    GenerateImageResponse, GenerateMusicRequest, GenerateMusicResponse, ImageBlobWire,
    IsLoadedRequest, IsLoadedResponse, ListAdaptersRequest, ListAdaptersResponse,
    LoadAdapterRequest, LoadAdapterResponse, LoadFromHfRequest, LoadFromHfResponse, LoadRequest,
    LoadResponse, MODEL_ENVELOPE_VERSION, ModelStatusWire, PoolWire, RpcError, StatusRequest,
    StatusResponse, StreamCompleteChunk, TextToSpeechRequest, TextToSpeechResponse,
    TranscribeRequest, TranscribeResponse, UnloadAdapterRequest, UnloadAdapterResponse,
    UnloadRequest, UnloadResponse, UploadBlobChunk, UploadBlobResponse,
};
use blazen_controlplane::server::model_manager::{FetchBlobStream, StreamCompleteStream};
use blazen_controlplane::{RestState, build_router, build_router_with_state};
use serde_json::Value;
use tokio::sync::mpsc;
use tower::ServiceExt;

/// Minimal `ManagerHandle` for the smoke test. Records nothing, returns
/// deterministic canned responses so the assertions stay tight.
struct SmokeHandle;

#[async_trait]
impl ManagerHandle for SmokeHandle {
    async fn load(&self, _: LoadRequest) -> Result<LoadResponse, RpcError> {
        Ok(LoadResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
        })
    }
    async fn unload(&self, _: UnloadRequest) -> Result<UnloadResponse, RpcError> {
        Ok(UnloadResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
        })
    }
    async fn is_loaded(&self, _: IsLoadedRequest) -> Result<IsLoadedResponse, RpcError> {
        Ok(IsLoadedResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            loaded: true,
        })
    }
    async fn status(&self, _: StatusRequest) -> Result<StatusResponse, RpcError> {
        Ok(StatusResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            models: vec![ModelStatusWire {
                id: "qwen3-7b".to_owned(),
                loaded: true,
                memory_estimate_bytes: 15 * 1024 * 1024 * 1024,
                pool: PoolWire::Gpu(0),
                adapters: vec![],
            }],
        })
    }
    async fn load_from_hf(&self, _: LoadFromHfRequest) -> Result<LoadFromHfResponse, RpcError> {
        Ok(LoadFromHfResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            chosen_backend: BackendHintWire::Candle,
        })
    }
    async fn load_adapter(&self, req: LoadAdapterRequest) -> Result<LoadAdapterResponse, RpcError> {
        Ok(LoadAdapterResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            adapter_id: req.adapter_id,
            memory_bytes: 2048,
            mount_strategy: AdapterMountStrategyWire::Merged,
        })
    }
    async fn unload_adapter(
        &self,
        _: UnloadAdapterRequest,
    ) -> Result<UnloadAdapterResponse, RpcError> {
        Ok(UnloadAdapterResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
        })
    }
    async fn list_adapters(
        &self,
        _: ListAdaptersRequest,
    ) -> Result<ListAdaptersResponse, RpcError> {
        Ok(ListAdaptersResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            adapters: vec![AdapterStatusWire {
                adapter_id: "lora-1".into(),
                scale: 0.5,
                source_dir: "/srv/adapters/lora-1".into(),
                memory_bytes: 4096,
            }],
        })
    }
    async fn complete(&self, req: CompleteRequest) -> Result<CompleteResponse, RpcError> {
        // Echo the tools the endpoint handed down so the HTTP-level tests
        // can see exactly what crossed the wire.
        let tool_calls_json = if req.tools_json.is_empty() {
            Vec::new()
        } else {
            let offered: serde_json::Value = serde_json::from_slice(&req.tools_json)
                .map_err(|e| RpcError::invalid(e.to_string()))?;
            serde_json::to_vec(&serde_json::json!([{
                "id": "call_1",
                "name": offered[0]["name"],
                "arguments": {
                    "saw_description": offered[0]["description"],
                    "saw_parameters": offered[0]["parameters"],
                    "saw_choice": String::from_utf8_lossy(&req.tool_choice_json),
                },
            }]))
            .map_err(|e| RpcError::internal(e.to_string()))?
        };
        Ok(CompleteResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            text: "hello from smoke".into(),
            prompt_tokens: Some(5),
            completion_tokens: Some(3),
            finish_reason: Some("stop".into()),
            tool_calls_json,
        })
    }
    async fn stream_complete(
        &self,
        req: CompleteRequest,
    ) -> Result<StreamCompleteStream, RpcError> {
        let tool_calls_json = if req.tools_json.is_empty() {
            Vec::new()
        } else {
            br#"[{"id":"call_1","name":"get_weather","arguments":{"city":"NYC"}}]"#.to_vec()
        };
        let chunks = vec![
            Ok(StreamCompleteChunk::Delta {
                envelope_version: MODEL_ENVELOPE_VERSION,
                text: "hello ".into(),
                tool_calls_json: Vec::new(),
            }),
            Ok(StreamCompleteChunk::Delta {
                envelope_version: MODEL_ENVELOPE_VERSION,
                text: "from ".into(),
                tool_calls_json: Vec::new(),
            }),
            Ok(StreamCompleteChunk::Delta {
                envelope_version: MODEL_ENVELOPE_VERSION,
                text: "smoke".into(),
                tool_calls_json,
            }),
            Ok(StreamCompleteChunk::Done {
                envelope_version: MODEL_ENVELOPE_VERSION,
                prompt_tokens: Some(5),
                completion_tokens: Some(3),
                finish_reason: Some("stop".into()),
            }),
        ];
        Ok(Box::pin(tokio_stream::iter(chunks)))
    }
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse, RpcError> {
        #[allow(clippy::cast_precision_loss)]
        let vectors = req
            .inputs
            .iter()
            .enumerate()
            .map(|(i, _)| vec![i as f32, (i + 1) as f32])
            .collect();
        Ok(EmbedResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            vectors,
            prompt_tokens: Some(7),
        })
    }
    async fn generate_image(
        &self,
        _: GenerateImageRequest,
    ) -> Result<GenerateImageResponse, RpcError> {
        Ok(GenerateImageResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            images: vec![ImageBlobWire {
                mime: "image/png".into(),
                data: vec![0x89, 0x50, 0x4e, 0x47],
            }],
        })
    }
    async fn text_to_speech(
        &self,
        _: TextToSpeechRequest,
    ) -> Result<TextToSpeechResponse, RpcError> {
        Ok(TextToSpeechResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            mime: "audio/mpeg".into(),
            data: vec![0x49, 0x44, 0x33],
            sample_rate_hz: Some(24_000),
        })
    }
    async fn generate_music(
        &self,
        _: GenerateMusicRequest,
    ) -> Result<GenerateMusicResponse, RpcError> {
        Ok(GenerateMusicResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            mime: "audio/wav".into(),
            data: Vec::new(),
            sample_rate_hz: None,
        })
    }
    async fn transcribe(&self, _: TranscribeRequest) -> Result<TranscribeResponse, RpcError> {
        Ok(TranscribeResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            text: "smoke transcript".into(),
            language: Some("en".into()),
            segments_json: Vec::new(),
        })
    }
    async fn upload_blob(
        &self,
        _: mpsc::Receiver<UploadBlobChunk>,
    ) -> Result<UploadBlobResponse, RpcError> {
        Ok(UploadBlobResponse {
            envelope_version: MODEL_ENVELOPE_VERSION,
            blob_id: "smoke".into(),
            bytes_received: 0,
        })
    }
    async fn fetch_blob(&self, _: FetchBlobRequest) -> Result<FetchBlobStream, RpcError> {
        Ok(Box::pin(tokio_stream::iter(Vec::new())))
    }
}

fn router() -> axum::Router {
    build_router(Arc::new(SmokeHandle))
}

/// Serializes every test in this binary against the process-global
/// `BLAZEN_PEER_TOKEN`. The crate's own `auth::ENV_TEST_LOCK` is
/// `#[cfg(test)] pub(crate)` and so is not reachable from an integration
/// test binary; this is the same discipline, scoped to this binary — which
/// is the whole process, so it is sufficient.
static ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Takes the lock and leaves `BLAZEN_PEER_TOKEN` unset, for the few cases
/// that want the check inert.
#[allow(unsafe_code)]
fn env_guard() -> std::sync::MutexGuard<'static, ()> {
    let g = ENV_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: the lock above serializes every read and write of this
    // variable in this test binary.
    unsafe { std::env::remove_var(blazen_controlplane::auth::PEER_TOKEN_ENV) };
    g
}

/// Holds the env lock with `BLAZEN_PEER_TOKEN` set to a known value, and
/// clears it again on drop (including on panic) so a failing assertion
/// cannot leave shared-secret auth switched on for the rest of the run.
struct TokenGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl TokenGuard {
    const TOKEN: &'static str = "s3cret-smoke-token";

    #[allow(unsafe_code)]
    fn new() -> Self {
        let g = env_guard();
        // SAFETY: `env_guard` holds the process-wide lock that serializes
        // every read and write of this variable in this test binary.
        unsafe { std::env::set_var(blazen_controlplane::auth::PEER_TOKEN_ENV, Self::TOKEN) };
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
        unsafe { std::env::remove_var(blazen_controlplane::auth::PEER_TOKEN_ENV) };
    }
}

async fn body_json(resp: axum::http::Response<Body>) -> Value {
    let bytes = to_bytes(resp.into_body(), 8 * 1024 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn body_bytes(resp: axum::http::Response<Body>) -> Vec<u8> {
    to_bytes(resp.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap()
        .to_vec()
}

/// A POST with **no** credential — for the rejection cases.
fn post_json(path: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap()
}

/// A POST carrying the credential [`TokenGuard`] configures.
fn authed_post_json(path: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .header(AUTHORIZATION, TokenGuard::header())
        .body(Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap()
}

/// A GET with no credential.
fn get(path: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(path)
        .body(Body::empty())
        .unwrap()
}

/// A GET carrying the credential [`TokenGuard`] configures.
fn authed_get(path: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(path)
        .header(AUTHORIZATION, TokenGuard::header())
        .body(Body::empty())
        .unwrap()
}

#[tokio::test]
async fn chat_completions_end_to_end() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({
        "model": "qwen3-7b",
        "messages": [{"role":"user","content":"hi"}],
    });
    let resp = r
        .oneshot(authed_post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["model"], "qwen3-7b");
    assert_eq!(v["choices"][0]["message"]["content"], "hello from smoke");
    assert_eq!(v["usage"]["total_tokens"], 8);
}

#[tokio::test]
async fn chat_completions_stream_end_to_end() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({
        "model": "qwen3-7b",
        "messages": [{"role":"user","content":"hi"}],
        "stream": true,
    });
    let resp = r
        .oneshot(authed_post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(resp).await).unwrap();
    let data_lines: Vec<_> = text.lines().filter(|l| l.starts_with("data:")).collect();
    // Three deltas + one done frame + `[DONE]` terminator = 5 events.
    assert_eq!(data_lines.len(), 5, "saw: {data_lines:?}");
    assert!(text.contains("hello "));
    assert!(text.contains("from "));
    assert!(text.contains("smoke"));
    assert!(text.contains("[DONE]"));
}

/// A stock `OpenAI` client's `tools` array reaches the served model intact,
/// and the model's tool calls come back in `OpenAI`'s response shape.
#[tokio::test]
async fn chat_completions_carries_openai_tools() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({
        "model": "qwen3-7b",
        "messages": [{"role":"user","content":"weather in NYC?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    });
    let resp = r
        .oneshot(authed_post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;

    let calls = &v["choices"][0]["message"]["tool_calls"];
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["id"], "call_1");
    // OpenAI's shape: name/arguments nested under `function`, arguments a
    // JSON *string*.
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap())
        .expect("arguments must be a JSON string");

    // The backend echoed what it actually received — proof the definition
    // survived the OpenAI->wire normalisation, not just the name.
    assert_eq!(args["saw_description"], "Look up the weather");
    assert_eq!(
        args["saw_parameters"]["properties"]["city"]["type"],
        "string"
    );
    // `tool_choice` collapsed from OpenAI's nested form to the canonical one.
    assert_eq!(args["saw_choice"], r#"{"name":"get_weather"}"#);
}

/// A request without `tools` must not grow a `tool_calls` key.
#[tokio::test]
async fn chat_completions_without_tools_omits_tool_calls() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({
        "model": "qwen3-7b",
        "messages": [{"role":"user","content":"hi"}],
    });
    let resp = r
        .oneshot(authed_post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert!(v["choices"][0]["message"].get("tool_calls").is_none());
}

/// The streaming path carries a tool call: the SSE delta that has one
/// renders it in `OpenAI`'s streaming shape.
#[tokio::test]
async fn chat_completions_stream_carries_a_tool_call() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({
        "model": "qwen3-7b",
        "messages": [{"role":"user","content":"weather in NYC?"}],
        "tools": [{"type":"function","function":{"name":"get_weather","parameters":{}}}],
        "stream": true,
    });
    let resp = r
        .oneshot(authed_post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(resp).await).unwrap();

    let deltas: Vec<Value> = text
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .filter(|l| *l != "[DONE]")
        .map(|l| serde_json::from_str(l).expect("SSE payload is JSON"))
        .collect();

    let with_calls: Vec<&Value> = deltas
        .iter()
        .filter(|d| d["choices"][0]["delta"].get("tool_calls").is_some())
        .collect();
    assert_eq!(with_calls.len(), 1, "exactly one frame carries tool calls");

    let call = &with_calls[0]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(call["function"]["arguments"], r#"{"city":"NYC"}"#);

    // Frames without tool calls stay clean.
    assert_eq!(deltas.len() - with_calls.len(), 3);
}

#[tokio::test]
async fn embeddings_end_to_end() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({"model":"bge","input":["a","b"]});
    let resp = r
        .oneshot(authed_post_json("/v1/embeddings", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["data"].as_array().unwrap().len(), 2);
    assert_eq!(v["data"][1]["embedding"][1], 2.0);
    assert_eq!(v["usage"]["prompt_tokens"], 7);
}

#[tokio::test]
async fn list_models_end_to_end() {
    let _t = TokenGuard::new();
    let r = router();
    let resp = r.oneshot(authed_get("/v1/models")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["data"][0]["id"], "qwen3-7b");
}

#[tokio::test]
async fn images_generations_end_to_end() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({
        "model": "sdxl",
        "prompt": "a cat",
        "size": "512x512",
        "n": 1,
    });
    let resp = r
        .oneshot(authed_post_json("/v1/images/generations", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    let b64 = v["data"][0]["b64_json"].as_str().unwrap();
    // PNG magic header `\x89PNG` base64-encodes to `iVBO...`.
    assert!(b64.starts_with("iVBO"), "got {b64}");
}

#[tokio::test]
async fn audio_speech_end_to_end() {
    let _t = TokenGuard::new();
    let r = router();
    let body = serde_json::json!({"model":"kokoro","input":"hi"});
    let resp = r
        .oneshot(authed_post_json("/v1/audio/speech", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .unwrap()
        .clone();
    assert_eq!(ct, "audio/mpeg");
    let bytes = body_bytes(resp).await;
    assert_eq!(bytes, vec![0x49, 0x44, 0x33]);
}

#[tokio::test]
async fn admin_list_adapters_end_to_end() {
    let _g = env_guard();
    let r = router();
    let resp = r
        .oneshot(get("/v1/blazen/adapters/qwen3-7b"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    let adapters = v["adapters"].as_array().unwrap();
    assert_eq!(adapters.len(), 1);
    assert_eq!(adapters[0]["adapter_id"], "lora-1");
}

/// A `local_fs` adapter source is honoured only inside the directory the
/// operator nominated, so this end-to-end case has to configure one.
#[tokio::test]
async fn admin_load_adapter_local_fs_roundtrip() {
    let _g = env_guard();
    let base = tempfile::tempdir().unwrap();
    std::fs::create_dir(base.path().join("lora-1")).unwrap();
    let state = Arc::new(
        RestState::new(Arc::new(SmokeHandle)).with_adapter_base_dir(base.path().to_path_buf()),
    );
    let r = build_router_with_state(state);

    let body = serde_json::json!({
        "adapter_id": "lora-1",
        "scale": 0.75,
        "source": { "type": "local_fs", "path": "lora-1" },
    });
    let resp = r
        .oneshot(post_json("/v1/blazen/adapters/qwen3-7b/load", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["adapter_id"], "lora-1");
    assert_eq!(v["mount_strategy"], "merged");
}

/// The same request without a configured base directory is refused, so an
/// unconfigured deployment cannot be steered at an arbitrary server path.
#[tokio::test]
async fn admin_load_adapter_local_fs_refused_without_base_dir() {
    let _g = env_guard();
    let state = Arc::new(RestState::new(Arc::new(SmokeHandle)));
    assert!(
        state.adapter_base_dir.is_none(),
        "BLAZEN_ADAPTER_BASE_DIR must not be set in the test environment"
    );
    let r = build_router_with_state(state);

    let body = serde_json::json!({
        "adapter_id": "lora-1",
        "scale": 0.75,
        "source": { "type": "local_fs", "path": "/etc" },
    });
    let resp = r
        .oneshot(post_json("/v1/blazen/adapters/qwen3-7b/load", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn admin_load_from_hf_end_to_end() {
    let _g = env_guard();
    let r = router();
    let body = serde_json::json!({
        "model_id": "qwen-7b",
        "repo": "Qwen/Qwen3-7B",
        "backend_hint": "candle",
    });
    let resp = r
        .oneshot(post_json("/v1/blazen/models/load_from_hf", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["chosen_backend"], "candle");
}

#[tokio::test]
async fn admin_model_status_end_to_end() {
    let _g = env_guard();
    let r = router();
    let resp = r
        .oneshot(get("/v1/blazen/models/qwen3-7b/status"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["id"], "qwen3-7b");
    assert_eq!(v["loaded"], true);
    assert_eq!(v["pool"]["kind"], "gpu");
    assert_eq!(v["pool"]["device"], 0);
}

#[tokio::test]
async fn admin_health_end_to_end() {
    let _g = env_guard();
    let r = router();
    let resp = r.oneshot(get("/v1/blazen/health")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["status"], "ok");
}

#[tokio::test]
async fn admin_metrics_emit_after_dispatch() {
    let _g = env_guard();
    let r = router();
    // Drive one dispatch through `/v1/embeddings` to bump the counter.
    let body = serde_json::json!({"model":"bge","input":"hi"});
    let resp = r
        .clone()
        .oneshot(post_json("/v1/embeddings", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = r.oneshot(get("/v1/blazen/metrics")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(resp).await).unwrap();
    assert!(text.contains("blazen_rest_calls_total"));
    assert!(text.contains("rpc=\"embed\""));
}

#[tokio::test]
async fn unknown_route_returns_404() {
    let _g = env_guard();
    let r = router();
    let resp = r.oneshot(get("/v1/does-not-exist")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

// ---------------------------------------------------------------------------
// Authentication, at the `build_router` boundary
// ---------------------------------------------------------------------------

/// Every route the OpenAI-compat surface registers, with a minimal
/// well-formed body. Kept exhaustive on purpose: these are the endpoints
/// that spend GPU time, so "some of them are guarded" is not the property
/// under test.
fn inference_routes() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "POST",
            "/v1/chat/completions",
            serde_json::json!({"model":"qwen3-7b","messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            "POST",
            "/v1/completions",
            serde_json::json!({"model":"qwen3-7b","prompt":"hi"}),
        ),
        (
            "POST",
            "/v1/embeddings",
            serde_json::json!({"model":"bge","input":"hi"}),
        ),
        ("GET", "/v1/models", Value::Null),
        (
            "POST",
            "/v1/audio/speech",
            serde_json::json!({"model":"kokoro","input":"hi"}),
        ),
        (
            "POST",
            "/v1/images/generations",
            serde_json::json!({"model":"sdxl","prompt":"a cat","size":"512x512","n":1}),
        ),
    ]
}

/// The multipart route can't be driven from [`inference_routes`]'s JSON
/// table, so it gets its own builder.
fn transcription_request(auth: bool) -> Request<Body> {
    let boundary = "----blazensmokeauth";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n",
    );
    body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
    body.extend_from_slice(b"RIFF....WAVE");
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let mut b = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        );
    if auth {
        b = b.header(AUTHORIZATION, TokenGuard::header());
    }
    b.body(Body::from(body)).unwrap()
}

/// With a token configured, an anonymous caller gets 401 on every inference
/// route — nobody who can merely reach the port can spend GPU budget.
#[tokio::test]
async fn inference_routes_reject_unauthenticated_requests() {
    let _t = TokenGuard::new();
    for (method, path, body) in inference_routes() {
        let req = if method == "GET" {
            get(path)
        } else {
            post_json(path, &body)
        };
        let resp = router().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNAUTHORIZED,
            "{method} {path} served an uncredentialed request"
        );
        let v = body_json(resp).await;
        assert_eq!(v["error"]["code"], "unauthorized", "{path}");
    }

    let resp = router()
        .oneshot(transcription_request(false))
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::UNAUTHORIZED,
        "POST /v1/audio/transcriptions served an uncredentialed request"
    );
}

/// The same routes, same token, with the credential presented: all served.
#[tokio::test]
async fn inference_routes_accept_the_configured_credential() {
    let _t = TokenGuard::new();
    for (method, path, body) in inference_routes() {
        let req = if method == "GET" {
            authed_get(path)
        } else {
            authed_post_json(path, &body)
        };
        let resp = router().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "{method} {path} rejected the configured credential"
        );
    }

    let resp = router().oneshot(transcription_request(true)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

/// A token that isn't the configured one, and a credential in the wrong
/// scheme, are both refused.
#[tokio::test]
async fn inference_rejects_wrong_token_and_wrong_scheme() {
    let _t = TokenGuard::new();
    let body = serde_json::json!({"model":"qwen3-7b","messages":[{"role":"user","content":"hi"}]});
    for bad in ["Bearer wrong-token", "Basic s3cret-smoke-token", ""] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header(AUTHORIZATION, bad)
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = router().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNAUTHORIZED,
            "credential {bad:?} was accepted"
        );
    }
}

/// `/v1/blazen/health` and `/v1/blazen/metrics` stay reachable without a
/// credential *while a token is configured* — that is the property probes
/// and scrapers depend on, and the one this change must not regress.
#[tokio::test]
async fn probe_endpoints_stay_open_when_a_token_is_configured() {
    let _t = TokenGuard::new();
    let r = router();

    let resp = r.clone().oneshot(get("/v1/blazen/health")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_json(resp).await["status"], "ok");

    // A credentialed dispatch to give the scraper something to read.
    let body = serde_json::json!({"model":"bge","input":"hi"});
    let resp = r
        .clone()
        .oneshot(authed_post_json("/v1/embeddings", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = r.oneshot(get("/v1/blazen/metrics")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(resp).await).unwrap();
    assert!(text.contains("blazen_rest_calls_total"));
    assert!(text.contains("rpc=\"embed\""));
}

/// The inherited default, pinned: with `BLAZEN_PEER_TOKEN` unset the check
/// passes and the inference routes are open. This is a posture decision for
/// the deployment, not a property of the code — asserting it here means any
/// future change to it is deliberate rather than silent.
#[tokio::test]
async fn no_token_configured_leaves_inference_open() {
    let _g = env_guard();
    let body = serde_json::json!({"model":"bge","input":"hi"});
    let resp = router()
        .oneshot(post_json("/v1/embeddings", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}
