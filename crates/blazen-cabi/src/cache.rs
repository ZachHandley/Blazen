//! Prompt/context caching surface over the C ABI.
//!
//! Wraps the always-on caching types from `blazen_uniffi`:
//!
//! - [`BlazenCachePolicy`] — a heap handle around
//!   [`blazen_uniffi::llm::CachePolicy`]. Built via the `blazen_cache_policy_*`
//!   constructors and wired onto a request through
//!   [`crate::llm_records::blazen_model_request_set_cache`].
//! - [`BlazenCacheManager`] — opaque wrapper around
//!   [`blazen_uniffi::cache::CacheManager`], the lifecycle manager for
//!   provider-managed (explicit) prompt caches.
//! - [`BlazenCacheCreateRequest`] — builder for the create-cache input.
//! - [`BlazenCacheHandle`] — output handle describing a managed cache.
//!
//! Each async `CacheManager` verb exposes both a `_blocking` C entry point
//! (drives the cabi tokio runtime to completion) and a future-returning
//! variant (yields a `BlazenFuture*` the host waits on, then pops the typed
//! result via the matching `blazen_future_take_*`).
//!
//! ## Ownership conventions
//!
//! - Every `blazen_cache_*_new` / constructor returns a caller-owned handle
//!   the caller frees with the matching `_free`.
//! - `blazen_cache_manager_create` CONSUMES the `BlazenCacheCreateRequest`
//!   (moved into the async task) — callers must NOT free it afterwards.
//! - `blazen_cache_create_request_messages_push` CONSUMES the pushed
//!   `BlazenChatMessage`.

// `into_ptr` helpers are consumed across the future-take path; the flat
// extern fns are linker-preserved regardless, but the `pub(crate)` helpers
// fire dead-code without this.
#![allow(dead_code)]
// `blazen_uniffi::BlazenError` is large (every variant inlined). Boxing it
// would force allocations on every `?`; the sibling cabi modules accept the
// same lint locally. Follow the same convention here.
#![allow(clippy::result_large_err)]

use std::ffi::c_char;
use std::sync::Arc;

use blazen_uniffi::cache::{
    CacheCreateRequest as InnerCacheCreateRequest, CacheHandle as InnerCacheHandle,
    CacheManager as InnerCacheManager,
};
use blazen_uniffi::errors::BlazenError as InnerError;
use blazen_uniffi::llm::CachePolicy as InnerCachePolicy;

use crate::error::BlazenError;
use crate::future::BlazenFuture;
use crate::llm_provider::BlazenLlmProvider;
use crate::llm_records::BlazenChatMessage;
use crate::runtime::runtime;
use crate::string::{alloc_cstring, cstr_to_opt_string, cstr_to_str};

// ---------------------------------------------------------------------------
// Shared error-out helpers (module-private; mirror workflow.rs / agent.rs)
// ---------------------------------------------------------------------------

/// Writes `e` to the out-param if non-null and returns `-1`.
///
/// # Safety
///
/// `out_err` must be null OR a valid destination for a single
/// `*mut BlazenError` write.
unsafe fn write_error(out_err: *mut *mut BlazenError, e: InnerError) -> i32 {
    if !out_err.is_null() {
        // SAFETY: per the function-level contract `out_err` is either null
        // (handled above) or a valid destination for one pointer-sized write.
        unsafe {
            *out_err = BlazenError::from(e).into_ptr();
        }
    }
    -1
}

/// Writes a synthesised `Internal` error to the out-param and returns `-1`.
///
/// # Safety
///
/// Same contract as [`write_error`].
unsafe fn write_internal_error(out_err: *mut *mut BlazenError, msg: &str) -> i32 {
    // SAFETY: forwarded to `write_error`; caller upholds the same contract.
    unsafe {
        write_error(
            out_err,
            InnerError::Internal {
                message: msg.into(),
            },
        )
    }
}

// ===========================================================================
// BlazenCachePolicy
// ===========================================================================

/// Opaque heap handle around [`blazen_uniffi::llm::CachePolicy`].
///
/// Construct via [`blazen_cache_policy_auto`] / [`blazen_cache_policy_off`] /
/// [`blazen_cache_policy_explicit`] / [`blazen_cache_policy_handle`]. Wire it
/// onto a request with
/// [`crate::llm_records::blazen_model_request_set_cache`] (which clones the
/// inner policy), then free this handle with [`blazen_cache_policy_free`].
pub struct BlazenCachePolicy(pub(crate) InnerCachePolicy);

impl BlazenCachePolicy {
    pub(crate) fn into_ptr(self) -> *mut BlazenCachePolicy {
        Box::into_raw(Box::new(self))
    }
}

/// Returns a [`CachePolicy::Auto`] handle — the default-on behavior where each
/// provider caches its stable prefix natively. Caller owns the handle.
#[unsafe(no_mangle)]
pub extern "C" fn blazen_cache_policy_auto() -> *mut BlazenCachePolicy {
    BlazenCachePolicy(InnerCachePolicy::Auto).into_ptr()
}

/// Returns a [`CachePolicy::Off`] handle — disables caching where the provider
/// allows. Caller owns the handle.
#[unsafe(no_mangle)]
pub extern "C" fn blazen_cache_policy_off() -> *mut BlazenCachePolicy {
    BlazenCachePolicy(InnerCachePolicy::Off).into_ptr()
}

/// Returns a [`CachePolicy::Explicit`] handle pinning `breakpoints` cache
/// breakpoints. Caller owns the handle.
#[unsafe(no_mangle)]
pub extern "C" fn blazen_cache_policy_explicit(breakpoints: u8) -> *mut BlazenCachePolicy {
    BlazenCachePolicy(InnerCachePolicy::Explicit { breakpoints }).into_ptr()
}

/// Returns a [`CachePolicy::Handle`] handle referencing a provider-managed
/// cache by `id` (e.g. a [`BlazenCacheHandle`]'s id). Returns null if `id` is
/// null or non-UTF-8. Caller owns the handle.
///
/// # Safety
///
/// `id` must be null OR a valid NUL-terminated UTF-8 buffer valid for the
/// duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_policy_handle(id: *const c_char) -> *mut BlazenCachePolicy {
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract.
    let Some(id) = (unsafe { cstr_to_str(id) }) else {
        return std::ptr::null_mut();
    };
    BlazenCachePolicy(InnerCachePolicy::Handle { id: id.to_owned() }).into_ptr()
}

/// Frees a [`BlazenCachePolicy`] handle. No-op on a null pointer.
///
/// # Safety
///
/// `handle` must be null OR a pointer previously produced by one of the
/// `blazen_cache_policy_*` constructors. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_policy_free(handle: *mut BlazenCachePolicy) {
    if handle.is_null() {
        return;
    }
    // SAFETY: per the contract, `handle` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(handle) });
}

// ===========================================================================
// BlazenCacheHandle (output)
// ===========================================================================

/// Opaque output handle describing a provider-managed cache. Produced by
/// [`blazen_cache_manager_create`] / `_get` (and the matching future-take
/// wrappers). Reference its [`blazen_cache_handle_id`] on later requests via
/// [`blazen_cache_policy_handle`].
pub struct BlazenCacheHandle(pub(crate) InnerCacheHandle);

impl BlazenCacheHandle {
    pub(crate) fn into_ptr(self) -> *mut BlazenCacheHandle {
        Box::into_raw(Box::new(self))
    }
}

impl From<InnerCacheHandle> for BlazenCacheHandle {
    fn from(inner: InnerCacheHandle) -> Self {
        Self(inner)
    }
}

/// Returns the cache `id` (e.g. `"cachedContents/abc123"`) as a caller-owned
/// C string. Free with [`crate::string::blazen_string_free`].
///
/// # Safety
///
/// `handle` must be null OR a live `BlazenCacheHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_id(handle: *const BlazenCacheHandle) -> *mut c_char {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handle` is a live `BlazenCacheHandle`.
    let h = unsafe { &*handle };
    alloc_cstring(&h.0.id)
}

/// Returns the model the cache is bound to as a caller-owned C string.
///
/// # Safety
///
/// `handle` must be null OR a live `BlazenCacheHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_model(
    handle: *const BlazenCacheHandle,
) -> *mut c_char {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handle` is a live `BlazenCacheHandle`.
    let h = unsafe { &*handle };
    alloc_cstring(&h.0.model)
}

/// Returns the cached token count, or `-1` if the provider didn't report one
/// (or `handle` is null). Token counts are non-negative `u32`s on the wire,
/// so `-1` is an unambiguous "absent" sentinel.
///
/// # Safety
///
/// `handle` must be null OR a live `BlazenCacheHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_token_count(handle: *const BlazenCacheHandle) -> i64 {
    if handle.is_null() {
        return -1;
    }
    // SAFETY: caller has guaranteed `handle` is a live `BlazenCacheHandle`.
    let h = unsafe { &*handle };
    h.0.token_count.map_or(-1, i64::from)
}

/// Returns the RFC3339 expiry timestamp as a caller-owned C string, or null if
/// the provider didn't report one (or `handle` is null).
///
/// # Safety
///
/// `handle` must be null OR a live `BlazenCacheHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_expire_time(
    handle: *const BlazenCacheHandle,
) -> *mut c_char {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handle` is a live `BlazenCacheHandle`.
    let h = unsafe { &*handle };
    match &h.0.expire_time {
        Some(s) => alloc_cstring(s),
        None => std::ptr::null_mut(),
    }
}

/// Frees a [`BlazenCacheHandle`]. No-op on a null pointer.
///
/// # Safety
///
/// `handle` must be null OR a pointer previously produced by the cabi cache
/// surface. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_free(handle: *mut BlazenCacheHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY: per the contract, `handle` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(handle) });
}

// ---------------------------------------------------------------------------
// BlazenCacheHandleList (output — for `list`)
// ---------------------------------------------------------------------------

/// Opaque owned list of [`BlazenCacheHandle`]s. Produced by
/// [`blazen_cache_manager_list`]'s future-take wrapper. Iterate with
/// `_count` / `_get`, then free with [`blazen_cache_handle_list_free`].
pub struct BlazenCacheHandleList(pub(crate) Vec<InnerCacheHandle>);

impl From<Vec<InnerCacheHandle>> for BlazenCacheHandleList {
    fn from(items: Vec<InnerCacheHandle>) -> Self {
        Self(items)
    }
}

/// Returns the number of handles in the list. Returns `0` on a null pointer.
///
/// # Safety
///
/// `list` must be null OR a live `BlazenCacheHandleList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_list_count(
    list: *const BlazenCacheHandleList,
) -> usize {
    if list.is_null() {
        return 0;
    }
    // SAFETY: caller has guaranteed `list` is a live `BlazenCacheHandleList`.
    let l = unsafe { &*list };
    l.0.len()
}

/// Clones the `idx`-th handle into a fresh caller-owned [`BlazenCacheHandle`]
/// (free with [`blazen_cache_handle_free`]). Returns null on a null list or an
/// out-of-range index.
///
/// # Safety
///
/// `list` must be null OR a live `BlazenCacheHandleList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_list_get(
    list: *const BlazenCacheHandleList,
    idx: usize,
) -> *mut BlazenCacheHandle {
    if list.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `list` is a live `BlazenCacheHandleList`.
    let l = unsafe { &*list };
    l.0.get(idx).map_or(std::ptr::null_mut(), |h| {
        BlazenCacheHandle(h.clone()).into_ptr()
    })
}

/// Frees a [`BlazenCacheHandleList`]. No-op on a null pointer.
///
/// # Safety
///
/// `list` must be null OR a pointer previously produced by the cabi cache
/// surface. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_handle_list_free(list: *mut BlazenCacheHandleList) {
    if list.is_null() {
        return;
    }
    // SAFETY: per the contract, `list` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(list) });
}

// ===========================================================================
// BlazenCacheCreateRequest (input builder)
// ===========================================================================

/// Opaque builder around [`blazen_uniffi::cache::CacheCreateRequest`].
///
/// Construct with [`blazen_cache_create_request_new`] (required `model`), push
/// messages with [`blazen_cache_create_request_messages_push`], and set the
/// optional `system` / `ttl_seconds` / `display_name`. Hand it to
/// [`blazen_cache_manager_create`] (which CONSUMES it) or free it with
/// [`blazen_cache_create_request_free`].
pub struct BlazenCacheCreateRequest(pub(crate) InnerCacheCreateRequest);

impl BlazenCacheCreateRequest {
    pub(crate) fn into_ptr(self) -> *mut BlazenCacheCreateRequest {
        Box::into_raw(Box::new(self))
    }
}

/// Constructs a new create-cache request bound to `model`. Returns null if
/// `model` is null or non-UTF-8. Caller owns the handle.
///
/// # Safety
///
/// `model` must be null OR a valid NUL-terminated UTF-8 buffer valid for the
/// duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_create_request_new(
    model: *const c_char,
) -> *mut BlazenCacheCreateRequest {
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract.
    let Some(model) = (unsafe { cstr_to_str(model) }) else {
        return std::ptr::null_mut();
    };
    BlazenCacheCreateRequest(InnerCacheCreateRequest {
        model: model.to_owned(),
        messages: Vec::new(),
        system: None,
        ttl_seconds: None,
        display_name: None,
    })
    .into_ptr()
}

/// Pushes a [`BlazenChatMessage`] onto the request's `messages` vec. CONSUMES
/// the `message` handle (the caller must NOT free it afterwards). No-op if
/// either pointer is null (the `message` allocation is still freed in that
/// case to avoid a leak when only the request handle is null).
///
/// # Safety
///
/// `request` must be null OR a live `BlazenCacheCreateRequest`. `message` must
/// be null OR a live `BlazenChatMessage` produced by the cabi surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_create_request_messages_push(
    request: *mut BlazenCacheCreateRequest,
    message: *mut BlazenChatMessage,
) {
    if message.is_null() {
        return;
    }
    // SAFETY: per the contract, `message` came from `Box::into_raw`.
    let msg_box = unsafe { Box::from_raw(message) };
    if request.is_null() {
        drop(msg_box);
        return;
    }
    // SAFETY: caller has guaranteed `request` is a live `BlazenCacheCreateRequest`.
    let r = unsafe { &mut *request };
    r.0.messages.push(msg_box.0);
}

/// Sets the optional `system` instruction. Null `value` clears it.
///
/// # Safety
///
/// `request` must be null OR a live `BlazenCacheCreateRequest`. `value` must be
/// null OR a valid NUL-terminated UTF-8 buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_create_request_set_system(
    request: *mut BlazenCacheCreateRequest,
    value: *const c_char,
) {
    if request.is_null() {
        return;
    }
    // SAFETY: caller has guaranteed `request` is a live `BlazenCacheCreateRequest`.
    let r = unsafe { &mut *request };
    // SAFETY: caller upholds the NUL-terminated UTF-8 contract.
    r.0.system = unsafe { cstr_to_opt_string(value) };
}

/// Sets the TTL in seconds. (`u64`; the provider default is used when this is
/// never set.)
///
/// # Safety
///
/// `request` must be null OR a live `BlazenCacheCreateRequest`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_create_request_set_ttl_seconds(
    request: *mut BlazenCacheCreateRequest,
    value: u64,
) {
    if request.is_null() {
        return;
    }
    // SAFETY: caller has guaranteed `request` is a live `BlazenCacheCreateRequest`.
    let r = unsafe { &mut *request };
    r.0.ttl_seconds = Some(value);
}

/// Sets the optional human-friendly `display_name`. Null `value` clears it.
///
/// # Safety
///
/// `request` must be null OR a live `BlazenCacheCreateRequest`. `value` must be
/// null OR a valid NUL-terminated UTF-8 buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_create_request_set_display_name(
    request: *mut BlazenCacheCreateRequest,
    value: *const c_char,
) {
    if request.is_null() {
        return;
    }
    // SAFETY: caller has guaranteed `request` is a live `BlazenCacheCreateRequest`.
    let r = unsafe { &mut *request };
    // SAFETY: caller upholds the NUL-terminated UTF-8 contract.
    r.0.display_name = unsafe { cstr_to_opt_string(value) };
}

/// Frees a [`BlazenCacheCreateRequest`]. No-op on a null pointer. Do NOT call
/// this after handing the request to [`blazen_cache_manager_create`], which
/// consumes it.
///
/// # Safety
///
/// `request` must be null OR a pointer previously produced by
/// [`blazen_cache_create_request_new`]. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_create_request_free(request: *mut BlazenCacheCreateRequest) {
    if request.is_null() {
        return;
    }
    // SAFETY: per the contract, `request` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(request) });
}

// ===========================================================================
// BlazenCacheManager
// ===========================================================================

/// Opaque wrapper around [`blazen_uniffi::cache::CacheManager`] — the lifecycle
/// manager for provider-managed (explicit) prompt caches.
///
/// Construct with [`blazen_cache_manager_new`] over any per-engine LLM
/// provider (handed in as a `BlazenLlmProvider`, produced by a per-engine
/// `blazen_<engine>_provider_as_llm_provider`). Call
/// [`blazen_cache_manager_supports`] first to check whether the wrapped
/// provider exposes explicit caches; providers that don't surface an
/// "unsupported" error from create / get / delete and an empty list from list.
pub struct BlazenCacheManager(pub(crate) Arc<InnerCacheManager>);

impl BlazenCacheManager {
    pub(crate) fn into_ptr(self) -> *mut BlazenCacheManager {
        Box::into_raw(Box::new(self))
    }
}

/// Builds a [`BlazenCacheManager`] over the LLM provider behind `provider`.
///
/// The provider handle is BORROWED — its inner `Arc<dyn LlmProvider>` is cloned
/// into the manager, so the caller retains and must still free its
/// `BlazenLlmProvider`. Returns null if `provider` is null.
///
/// # Safety
///
/// `provider` must be null OR a live `BlazenLlmProvider` produced by a
/// per-engine `blazen_<engine>_provider_as_llm_provider` conversion fn.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_new(
    provider: *const BlazenLlmProvider,
) -> *mut BlazenCacheManager {
    if provider.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `provider` is a live `BlazenLlmProvider`.
    let provider_handle = unsafe { &*provider };
    let provider_arc = Arc::clone(&provider_handle.provider);
    let manager = InnerCacheManager::new(provider_arc);
    BlazenCacheManager(manager).into_ptr()
}

/// Returns whether the wrapped provider supports explicit managed caches.
/// Returns `false` on a null manager.
///
/// # Safety
///
/// `manager` must be null OR a live `BlazenCacheManager`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_supports(manager: *const BlazenCacheManager) -> bool {
    if manager.is_null() {
        return false;
    }
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let m = unsafe { &*manager };
    m.0.supports()
}

/// Synchronously creates a provider-managed cache from `request`. CONSUMES
/// `request`. Writes a caller-owned `*mut BlazenCacheHandle` into `out_handle`
/// on success (return `0`) or a `*mut BlazenError` into `out_err` on failure
/// (return `-1`).
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `request` must be a live
/// `BlazenCacheCreateRequest`; ownership transfers to this function.
/// `out_handle` / `out_err` are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_create_blocking(
    manager: *const BlazenCacheManager,
    request: *mut BlazenCacheCreateRequest,
    out_handle: *mut *mut BlazenCacheHandle,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if manager.is_null() || request.is_null() {
        if !request.is_null() {
            // SAFETY: caller transferred ownership; reclaim and drop.
            drop(unsafe { Box::from_raw(request) });
        }
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_cache_manager_create: null argument")
        };
    }
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    // SAFETY: caller transferred ownership of `request`.
    let req = unsafe { Box::from_raw(request) }.0;
    match runtime().block_on(async move { manager_arc.create(req).await }) {
        Ok(handle) => {
            if !out_handle.is_null() {
                // SAFETY: `out_handle` upholds the function-level contract.
                unsafe {
                    *out_handle = BlazenCacheHandle::from(handle).into_ptr();
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_cache_manager_create_blocking`]. CONSUMES
/// `request`. Returns a `*mut BlazenFuture` (or null on a null argument, after
/// freeing `request`). Pop the result with
/// [`blazen_future_take_cache_handle`].
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `request` must be a live
/// `BlazenCacheCreateRequest`; ownership transfers to this function regardless
/// of whether the call returns null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_create(
    manager: *const BlazenCacheManager,
    request: *mut BlazenCacheCreateRequest,
) -> *mut BlazenFuture {
    if manager.is_null() || request.is_null() {
        if !request.is_null() {
            // SAFETY: caller transferred ownership; reclaim and drop.
            drop(unsafe { Box::from_raw(request) });
        }
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    // SAFETY: caller transferred ownership of `request`.
    let req = unsafe { Box::from_raw(request) }.0;
    BlazenFuture::spawn::<InnerCacheHandle, _>(async move { manager_arc.create(req).await })
}

/// Synchronously fetches a managed cache by `id`. Writes a caller-owned
/// `*mut BlazenCacheHandle` into `out_handle` on success (return `0`); writes a
/// NULL pointer into `out_handle` (still return `0`) when no cache with that id
/// exists; or writes a `*mut BlazenError` into `out_err` on failure
/// (return `-1`).
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `id` must be a valid
/// NUL-terminated UTF-8 buffer. `out_handle` / `out_err` are each null OR a
/// writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_get_blocking(
    manager: *const BlazenCacheManager,
    id: *const c_char,
    out_handle: *mut *mut BlazenCacheHandle,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if manager.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_cache_manager_get: null manager") };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `id`.
    let Some(id) = (unsafe { cstr_to_str(id) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_cache_manager_get: id not valid UTF-8")
        };
    };
    let id = id.to_owned();
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    match runtime().block_on(async move { manager_arc.get(id).await }) {
        Ok(maybe_handle) => {
            if !out_handle.is_null() {
                // SAFETY: `out_handle` upholds the function-level contract.
                unsafe {
                    *out_handle = maybe_handle.map_or(std::ptr::null_mut(), |h| {
                        BlazenCacheHandle::from(h).into_ptr()
                    });
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_cache_manager_get_blocking`]. Returns a
/// `*mut BlazenFuture`. Pop the result with
/// [`blazen_future_take_cache_handle_option`].
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `id` must be a valid
/// NUL-terminated UTF-8 buffer (copied before this returns).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_get(
    manager: *const BlazenCacheManager,
    id: *const c_char,
) -> *mut BlazenFuture {
    if manager.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `id`.
    let Some(id) = (unsafe { cstr_to_str(id) }) else {
        return std::ptr::null_mut();
    };
    let id = id.to_owned();
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    BlazenFuture::spawn::<Option<InnerCacheHandle>, _>(async move { manager_arc.get(id).await })
}

/// Synchronously deletes a managed cache by `id`. Returns `0` on success or
/// `-1` on failure (writing `out_err`).
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `id` must be a valid
/// NUL-terminated UTF-8 buffer. `out_err` is null OR a writable
/// single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_delete_blocking(
    manager: *const BlazenCacheManager,
    id: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if manager.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_cache_manager_delete: null manager")
        };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `id`.
    let Some(id) = (unsafe { cstr_to_str(id) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_cache_manager_delete: id not valid UTF-8")
        };
    };
    let id = id.to_owned();
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    match runtime().block_on(async move { manager_arc.delete(id).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_cache_manager_delete_blocking`]. Returns a
/// `*mut BlazenFuture`. Pop the result with [`blazen_future_take_unit`].
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `id` must be a valid
/// NUL-terminated UTF-8 buffer (copied before this returns).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_delete(
    manager: *const BlazenCacheManager,
    id: *const c_char,
) -> *mut BlazenFuture {
    if manager.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `id`.
    let Some(id) = (unsafe { cstr_to_str(id) }) else {
        return std::ptr::null_mut();
    };
    let id = id.to_owned();
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    BlazenFuture::spawn::<(), _>(async move { manager_arc.delete(id).await })
}

/// Synchronously lists the managed caches the provider currently holds. Writes
/// a caller-owned `*mut BlazenCacheHandleList` into `out_list` on success
/// (return `0`) or a `*mut BlazenError` into `out_err` on failure (return
/// `-1`). Providers without explicit-cache support return an empty list, not
/// an error.
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`. `out_list` / `out_err` are
/// each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_list_blocking(
    manager: *const BlazenCacheManager,
    out_list: *mut *mut BlazenCacheHandleList,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if manager.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_cache_manager_list: null manager") };
    }
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    match runtime().block_on(async move { manager_arc.list().await }) {
        Ok(items) => {
            if !out_list.is_null() {
                // SAFETY: `out_list` upholds the function-level contract.
                unsafe {
                    *out_list = Box::into_raw(Box::new(BlazenCacheHandleList::from(items)));
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_cache_manager_list_blocking`]. Returns a
/// `*mut BlazenFuture`. Pop the result with
/// [`blazen_future_take_cache_handle_list`].
///
/// # Safety
///
/// `manager` must be a live `BlazenCacheManager`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_list(
    manager: *const BlazenCacheManager,
) -> *mut BlazenFuture {
    if manager.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `manager` is a live `BlazenCacheManager`.
    let manager_arc = Arc::clone(&unsafe { &*manager }.0);
    BlazenFuture::spawn::<Vec<InnerCacheHandle>, _>(async move { manager_arc.list().await })
}

/// Frees a [`BlazenCacheManager`]. No-op on a null pointer.
///
/// # Safety
///
/// `manager` must be null OR a pointer previously produced by
/// [`blazen_cache_manager_new`]. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_cache_manager_free(manager: *mut BlazenCacheManager) {
    if manager.is_null() {
        return;
    }
    // SAFETY: per the contract, `manager` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(manager) });
}

// ===========================================================================
// Typed future-take wrappers
// ===========================================================================

/// Pops a `Result<CacheHandle, _>` future, writing a caller-owned
/// `*mut BlazenCacheHandle` into `*out` on success. Returns `0` on success or
/// `-1` on failure (writes `*err`).
///
/// # Safety
///
/// `fut` is null OR a live future produced by [`blazen_cache_manager_create`].
/// `out` and `err` are each null OR a single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_cache_handle(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenCacheHandle,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<InnerCacheHandle>(fut) } {
        Ok(handle) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = BlazenCacheHandle::from(handle).into_ptr();
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}

/// Pops a `Result<Option<CacheHandle>, _>` future. On success writes a
/// caller-owned `*mut BlazenCacheHandle` into `*out` (or NULL when the cache
/// was not found) and returns `0`; on failure writes `*err` and returns `-1`.
///
/// # Safety
///
/// `fut` is null OR a live future produced by [`blazen_cache_manager_get`].
/// `out` and `err` are each null OR a single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_cache_handle_option(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenCacheHandle,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<Option<InnerCacheHandle>>(fut) } {
        Ok(maybe_handle) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = maybe_handle.map_or(std::ptr::null_mut(), |h| {
                        BlazenCacheHandle::from(h).into_ptr()
                    });
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}

/// Pops a `Result<Vec<CacheHandle>, _>` future, writing a caller-owned
/// `*mut BlazenCacheHandleList` into `*out` on success. Returns `0` on success
/// or `-1` on failure (writes `*err`).
///
/// # Safety
///
/// `fut` is null OR a live future produced by [`blazen_cache_manager_list`].
/// `out` and `err` are each null OR a single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_cache_handle_list(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenCacheHandleList,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<Vec<InnerCacheHandle>>(fut) } {
        Ok(items) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = Box::into_raw(Box::new(BlazenCacheHandleList::from(items)));
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}
