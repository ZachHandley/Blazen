//! Outbound IPv4/IPv6 egress-preference detection for Blazen HTTP/gRPC clients.
//!
//! # Why this exists
//!
//! Rust's std `getaddrinfo` (used by `hyper-util`'s `GaiResolver`, and thus by
//! `reqwest` and `tonic`) does **not** pass `AI_ADDRCONFIG`, whereas `curl`
//! does. `AI_ADDRCONFIG` suppresses `AAAA` (IPv6) results when the host has no
//! usable global IPv6 source address. On a host with no working IPv6 route
//! (e.g. a docker bridge without IPv6), Rust still resolves a dual-stack name
//! like a Cloudflare-fronted endpoint to its `AAAA`, and `hyper-util`'s
//! happy-eyeballs only races IPv4 when **both** families are returned — so the
//! connection strands on the unroutable IPv6 while `curl` quietly uses IPv4.
//!
//! [`ipv4_only_local_address`] reproduces curl's effective behaviour: it
//! returns `Some(0.0.0.0)` when the host has no usable IPv6 route, which callers
//! pass to `reqwest`'s `local_address` / `hyper_util`'s `set_local_address` to
//! pin the connector to IPv4 (the connector then filters resolved addresses to
//! IPv4-only). On dual-stack / working-IPv6 hosts it returns `None` so behaviour
//! is unchanged.
//!
//! The result is probed once and cached for the process. Overrides:
//! `BLAZEN_NET_IPV4_ONLY=1` forces IPv4 pinning; `BLAZEN_NET_IPV6_OK=1` forces
//! the no-op (trust IPv6) path. Truthy = `1` / `true` / `yes` (case-insensitive).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, UdpSocket};
use std::sync::OnceLock;

/// The local address to bind outbound client sockets to, or `None` to leave the
/// client at its default dual-stack behaviour.
///
/// Returns `Some(IpAddr::V4(0.0.0.0))` when the host has no usable IPv6 route
/// (pinning outbound connections to IPv4, matching `curl` + `AI_ADDRCONFIG`),
/// and `None` when IPv6 is usable. The decision is computed once and cached for
/// the lifetime of the process.
#[must_use]
pub fn ipv4_only_local_address() -> Option<IpAddr> {
    static CACHE: OnceLock<Option<IpAddr>> = OnceLock::new();
    *CACHE.get_or_init(|| {
        decide(
            env_flag("BLAZEN_NET_IPV6_OK"),
            env_flag("BLAZEN_NET_IPV4_ONLY"),
            has_usable_ipv6(),
        )
    })
}

/// Pure decision function (testable without touching the environment or network).
fn decide(force_ipv6_ok: bool, force_ipv4_only: bool, has_usable_ipv6: bool) -> Option<IpAddr> {
    if force_ipv6_ok {
        return None;
    }
    if force_ipv4_only || !has_usable_ipv6 {
        return Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    }
    None
}

/// Read a boolean-ish environment flag (truthy on `1` / `true` / `yes`,
/// case-insensitive, surrounding whitespace ignored; absent = false).
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| is_truthy(&v))
}

/// Pure truthiness parser for env flags (testable without touching the env).
fn is_truthy(value: &str) -> bool {
    let v = value.trim();
    v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
}

/// Probe whether the host has a usable IPv6 route.
///
/// Binds an unspecified IPv6 UDP socket and `connect`s it toward a global IPv6
/// address (Cloudflare DNS, `2606:4700:4700::1111`). A UDP `connect` sends no
/// packets — it only resolves a route in the kernel — so this is cheap and has
/// no network side effects. If the IPv6 socket can't be created or there is no
/// route (`ENETUNREACH` / `EADDRNOTAVAIL`), the host has no usable IPv6.
fn has_usable_ipv6() -> bool {
    let Ok(sock) = UdpSocket::bind((Ipv6Addr::UNSPECIFIED, 0)) else {
        return false;
    };
    let global_v6 = Ipv6Addr::new(0x2606, 0x4700, 0x4700, 0, 0, 0, 0, 0x1111);
    sock.connect((global_v6, 53)).is_ok()
}

/// Whether the host's CUDA **driver** shared library can be dynamically loaded.
///
/// Use this to guard `candle_core::Device::new_cuda(...)` (and any other cudarc
/// entry point). cudarc's dynamic-loading path *panics* (`panic_no_lib_found`)
/// the first time it is used on a host with no CUDA driver, which defeats
/// candle's `Result`-returning `new_cuda` contract and aborts the process under
/// `panic = "abort"`. Probing here first lets callers fall back to Metal/CPU
/// (or return a clean error) instead of crashing on a non-CUDA host (e.g. the
/// macOS `--all-features` lane, or any Mac/CI box without CUDA).
///
/// The probe is performed once and cached for the process.
#[must_use]
pub fn cuda_driver_available() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(probe_cuda_driver)
}

/// Dynamic-loader-backed CUDA-driver probe for the platforms that have one
/// (`unix` / `windows`). `libloading::Library` is only defined on those targets.
#[cfg(any(unix, windows))]
fn probe_cuda_driver() -> bool {
    const CANDIDATES: &[&str] = if cfg!(windows) {
        &["nvcuda.dll"]
    } else if cfg!(target_os = "macos") {
        &["libcuda.dylib"]
    } else {
        &["libcuda.so", "libcuda.so.1"]
    };
    // Explicit override: force "no CUDA" (e.g. to keep a CUDA-equipped box
    // on the CPU/Metal path, or to reproduce the non-CUDA host behaviour).
    if env_flag("BLAZEN_NET_NO_CUDA") {
        return false;
    }
    CANDIDATES.iter().any(|name| {
        // SAFETY: loading the CUDA driver library only runs its
        // vendor-provided initializer; we never call into it here, and a
        // load failure is the expected negative result on non-CUDA hosts.
        #[allow(unsafe_code)]
        let loaded = unsafe { libloading::Library::new(*name) }.is_ok();
        loaded
    })
}

/// Fallback for targets without a dynamic loader (e.g.
/// `wasm32-unknown-unknown`, where this crate is pulled into the browser WASM
/// SDK). There is no CUDA driver to probe in a browser/sandboxed runtime, and
/// `libloading::Library` is `#[cfg]`-gated out on these targets, so always
/// report CUDA as unavailable.
#[cfg(not(any(unix, windows)))]
fn probe_cuda_driver() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decide_pins_ipv4_when_no_usable_ipv6() {
        assert_eq!(
            decide(false, false, false),
            Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        );
    }

    #[test]
    fn decide_noop_when_ipv6_usable() {
        assert_eq!(decide(false, false, true), None);
    }

    #[test]
    fn decide_force_ipv4_only_wins_over_usable_ipv6() {
        assert_eq!(
            decide(false, true, true),
            Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        );
    }

    #[test]
    fn decide_force_ipv6_ok_wins_over_everything() {
        // force_ipv6_ok takes precedence even if ipv4-only is also set / no v6 route.
        assert_eq!(decide(true, true, false), None);
    }

    #[test]
    fn truthiness_parsing() {
        for truthy in ["1", "true", "TRUE", "Yes", " yes "] {
            assert!(is_truthy(truthy), "expected truthy for {truthy:?}");
        }
        for falsy in ["0", "false", "no", "", "off", "2"] {
            assert!(!is_truthy(falsy), "expected falsy for {falsy:?}");
        }
    }
}
