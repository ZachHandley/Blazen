//! Injectable open-core seams for per-job key delivery and registration
//! trust-label policy.
//!
//! This crate is the PUBLIC control-plane substrate. It defines the wire
//! envelope (an opaque sealed byte blob on the [`JobKey`
//! frame](crate::protocol::ServerToWorker::JobKey), plus the opaque
//! agreement-key material a worker advertises on
//! [`WorkerHello`](crate::protocol::WorkerHello)) and the trait SEAMS below,
//! but holds NO confidentiality logic itself: no key agreement, no key
//! derivation, no authenticated encryption, no trust-label enforcement
//! policy. A deployment
//! that needs per-job content-key delivery or worker-self-advertised-label
//! sanitization installs its own implementation at startup — exactly the
//! set-once injection pattern the crate already uses for
//! [`PlaceAuthenticator`](crate::auth::PlaceAuthenticator) and
//! [`AssignmentStore`](crate::server::AssignmentStore).
//!
//! ## The three seams
//!
//! - [`JobKeySealer`] — mint + seal a per-job content key to a node's opaque
//!   advertised agreement material, producing the opaque sealed blob the
//!   server puts on the wire. Installed via [`install_job_key_sealer`]. The
//!   default [`NoJobKeySealer`] fails closed (a token-less / substrate-only
//!   deployment cannot deliver per-job keys — it never silently ships an
//!   unsealed one).
//! - [`AgreementVerifier`] — decide whether a node's advertised agreement
//!   material is bound to its identity, i.e. whether the server may seal to
//!   it. Installed via [`install_agreement_verifier`]. The default
//!   [`RejectAgreementVerifier`] rejects (fail closed): with no verifier
//!   installed, the control plane simply never adopts an agreement key and
//!   serves the worker without confidential per-job delivery.
//! - [`TrustLabelSanitizer`] — the registration-time policy that decides
//!   which worker-self-advertised scheduling labels/tags are UNTRUSTED and
//!   must be stripped (and which server-authoritative ones to inject).
//!   Installed via [`install_trust_sanitizer`]. The default
//!   [`NoTrustSanitizer`] is a no-op (strips nothing, injects nothing) — a
//!   deployment that cares about trust/attestation-label spoofing installs
//!   its own enforcement policy.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use crate::auth::PeerIdentity;

/// An opaque handle to the cleartext per-job content key a [`JobKeySealer`]
/// minted, returned to the control-plane caller alongside the sealed wire
/// blob. The public crate NEVER inspects the bytes — it hands the handle
/// back to the injected implementor (e.g. to encrypt the run's weight
/// shards). The bytes are exposed only through [`Self::into_bytes`] /
/// [`Self::as_bytes`], to be consumed by the private implementor.
///
/// Deliberately has **no `Debug`** so the key can never reach a log line.
pub struct JobKeyHandle(Vec<u8>);

impl JobKeyHandle {
    /// Wrap raw cleartext key bytes as an opaque handle (called by the
    /// installed [`JobKeySealer`]).
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    /// Borrow the raw key bytes. NEVER log, format, or persist them.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Consume the handle, yielding the raw key bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

// ---------------------------------------------------------------------------
// JobKeySealer — mint + seal (server side)
// ---------------------------------------------------------------------------

/// Mints a per-job content key and seals it to a node's advertised
/// key-agreement material, producing the opaque sealed blob carried on the
/// [`JobKey` frame](crate::protocol::JobKeyDelivery). The confidentiality
/// construction (key agreement, key derivation, authenticated encryption)
/// lives entirely inside the installed implementor — this crate only moves
/// the resulting bytes.
pub trait JobKeySealer: Send + Sync {
    /// Mint a fresh per-job content key and seal it to
    /// `recipient_agreement_pubkey` (the opaque 32-byte material the node
    /// advertised and the installed [`AgreementVerifier`] accepted), binding
    /// the seal to `run_id`.
    ///
    /// Returns `(sealed, handle)`: `sealed` is the opaque blob to put on the
    /// wire; `handle` is the opaque cleartext key returned to the caller.
    ///
    /// # Errors
    ///
    /// Returns an error string when no sealer capable of delivering a per-job
    /// key is installed, or when the seal fails.
    fn seal(
        &self,
        recipient_agreement_pubkey: &[u8; 32],
        run_id: &[u8],
    ) -> Result<(Vec<u8>, JobKeyHandle), String>;
}

/// The fail-closed default: no sealer installed ⇒ the control plane cannot
/// deliver a per-job content key (it never ships an unsealed one). A
/// deployment that needs confidential per-job delivery installs its own
/// [`JobKeySealer`].
#[derive(Debug, Default, Clone, Copy)]
pub struct NoJobKeySealer;

impl JobKeySealer for NoJobKeySealer {
    fn seal(&self, _pubkey: &[u8; 32], _run_id: &[u8]) -> Result<(Vec<u8>, JobKeyHandle), String> {
        Err("no job-key sealer installed".to_string())
    }
}

static JOB_KEY_SEALER: OnceLock<Arc<dyn JobKeySealer>> = OnceLock::new();

/// Install a [`JobKeySealer`]. Set-once (first call wins); a deployment
/// wires its sealer once at startup. Returns `true` if this call installed
/// it, `false` if one was already installed.
pub fn install_job_key_sealer(sealer: Arc<dyn JobKeySealer>) -> bool {
    JOB_KEY_SEALER.set(sealer).is_ok()
}

/// The installed [`JobKeySealer`], or the fail-closed [`NoJobKeySealer`].
#[must_use]
pub fn job_key_sealer() -> Arc<dyn JobKeySealer> {
    JOB_KEY_SEALER
        .get()
        .cloned()
        .unwrap_or_else(|| Arc::new(NoJobKeySealer))
}

// ---------------------------------------------------------------------------
// AgreementVerifier — accept/reject a node's advertised agreement material
// ---------------------------------------------------------------------------

/// Decides whether a worker's advertised key-agreement material is bound to
/// its identity — i.e. whether the control plane may seal a per-job key to
/// it. The binding check lives inside the installed implementor; this crate
/// only carries the opaque bytes between the worker's hello and the verifier.
pub trait AgreementVerifier: Send + Sync {
    /// `true` if `agreement_pubkey` is bound to `identity_pubkey` by `sig`
    /// (all opaque fixed-size byte material from the worker's hello).
    fn verify(
        &self,
        identity_pubkey: &[u8; 32],
        agreement_pubkey: &[u8; 32],
        sig: &[u8; 64],
    ) -> bool;
}

/// The fail-closed default: with no verifier installed, no advertised
/// agreement key is ever accepted, so the control plane never seals a
/// per-job key (it serves the worker without confidential delivery).
#[derive(Debug, Default, Clone, Copy)]
pub struct RejectAgreementVerifier;

impl AgreementVerifier for RejectAgreementVerifier {
    fn verify(&self, _identity: &[u8; 32], _agreement: &[u8; 32], _sig: &[u8; 64]) -> bool {
        false
    }
}

static AGREEMENT_VERIFIER: OnceLock<Arc<dyn AgreementVerifier>> = OnceLock::new();

/// Install an [`AgreementVerifier`]. Set-once (first call wins). Returns
/// `true` if this call installed it, `false` if one was already installed.
pub fn install_agreement_verifier(verifier: Arc<dyn AgreementVerifier>) -> bool {
    AGREEMENT_VERIFIER.set(verifier).is_ok()
}

/// The installed [`AgreementVerifier`], or the fail-closed
/// [`RejectAgreementVerifier`].
#[must_use]
pub fn agreement_verifier() -> Arc<dyn AgreementVerifier> {
    AGREEMENT_VERIFIER
        .get()
        .cloned()
        .unwrap_or_else(|| Arc::new(RejectAgreementVerifier))
}

// ---------------------------------------------------------------------------
// TrustLabelSanitizer — registration-time label policy
// ---------------------------------------------------------------------------

/// The registration-time policy that decides which worker-self-advertised
/// scheduling `labels`/`tags` are UNTRUSTED (and must be stripped) and which
/// server-authoritative ones to inject from the authenticated identity. The
/// concrete enforcement policy lives in the installed implementor; this
/// crate only calls it before a worker's maps enter the registry.
pub trait TrustLabelSanitizer: Send + Sync {
    /// Sanitize `labels` and `tags` in place, given the (optional)
    /// server-authenticated `identity`. Returns whether anything was stripped
    /// (for a one-line audit log at the call site — the stripped VALUES are
    /// never surfaced).
    fn sanitize(
        &self,
        identity: Option<&PeerIdentity>,
        labels: &mut BTreeMap<String, String>,
        tags: &mut BTreeMap<String, String>,
    ) -> bool;
}

/// The default: a no-op sanitizer that strips nothing and injects nothing.
/// Preserves the pre-confidentiality behaviour — a deployment that does not
/// care about trust/attestation-label spoofing keeps its workers' maps as
/// advertised. A deployment that DOES installs its own enforcement policy.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoTrustSanitizer;

impl TrustLabelSanitizer for NoTrustSanitizer {
    fn sanitize(
        &self,
        _identity: Option<&PeerIdentity>,
        _labels: &mut BTreeMap<String, String>,
        _tags: &mut BTreeMap<String, String>,
    ) -> bool {
        false
    }
}

static TRUST_SANITIZER: OnceLock<Arc<dyn TrustLabelSanitizer>> = OnceLock::new();

/// Install a [`TrustLabelSanitizer`]. Set-once (first call wins). Returns
/// `true` if this call installed it, `false` if one was already installed.
pub fn install_trust_sanitizer(sanitizer: Arc<dyn TrustLabelSanitizer>) -> bool {
    TRUST_SANITIZER.set(sanitizer).is_ok()
}

/// The installed [`TrustLabelSanitizer`], or the no-op [`NoTrustSanitizer`].
#[must_use]
pub fn trust_sanitizer() -> Arc<dyn TrustLabelSanitizer> {
    TRUST_SANITIZER
        .get()
        .cloned()
        .unwrap_or_else(|| Arc::new(NoTrustSanitizer))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::PeerKind;

    #[test]
    fn default_sealer_fails_closed() {
        let sealer = NoJobKeySealer;
        assert!(sealer.seal(&[0u8; 32], b"run").is_err());
    }

    #[test]
    fn default_verifier_rejects() {
        let verifier = RejectAgreementVerifier;
        assert!(!verifier.verify(&[0u8; 32], &[0u8; 32], &[0u8; 64]));
    }

    #[test]
    fn default_sanitizer_is_a_no_op() {
        let sanitizer = NoTrustSanitizer;
        let mut labels = BTreeMap::from([("tee".to_string(), "confidential".to_string())]);
        let mut tags = BTreeMap::new();
        let id = PeerIdentity {
            place: "__default__".to_string(),
            kind: PeerKind::Worker,
            owner: Some("7".to_string()),
        };
        let stripped = sanitizer.sanitize(Some(&id), &mut labels, &mut tags);
        assert!(!stripped, "the no-op sanitizer strips nothing");
        assert!(
            labels.contains_key("tee"),
            "the no-op sanitizer injects/removes nothing"
        );
    }

    #[test]
    fn job_key_handle_roundtrips_bytes() {
        let h = JobKeyHandle::new(vec![1, 2, 3, 4]);
        assert_eq!(h.as_bytes(), &[1, 2, 3, 4]);
        assert_eq!(h.into_bytes(), vec![1, 2, 3, 4]);
    }
}
