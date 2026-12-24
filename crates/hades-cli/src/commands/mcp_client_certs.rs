//! The client certificates the MCP endpoint knows (g9).
//!
//! A certificate is trusted because a clients file entry lists its
//! fingerprint, not because anyone signed it, so the fingerprint is all that
//! is kept. Nothing here reads a field inside a certificate: the end date is
//! the one the operator states in the clients file.
//!
//! A certificate is public, so a listed fingerprint alone proves nothing. The
//! client also signs the handshake, and rustls verifies that signature with
//! the public key in the certificate it sent. [`ListedClientCerts`] only hands
//! the signature over and never judges it.

use std::fmt;

use anyhow::Result;
use chrono::NaiveDate;
use rustls::client::danger::HandshakeSignatureValid;
use rustls::crypto::WebPkiSupportedAlgorithms;
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, SignatureScheme};
use rustls_pki_types::{CertificateDer, UnixTime};
use sha2::{Digest, Sha256};

use super::mcp_clients::{ClientSet, parse_hash};

/// The SHA-256 of a whole certificate in DER form (g9).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CertFingerprint([u8; 32]);

impl CertFingerprint {
    /// 64 lowercase hex characters, or None. The rule `token_sha256` has.
    pub fn parse(hex: &str) -> Option<Self> {
        parse_hash(hex).map(Self)
    }

    /// The fingerprint of these bytes, read as a whole certificate.
    pub fn of_der(der: &[u8]) -> Self {
        Self(Sha256::digest(der).into())
    }
}

impl fmt::Display for CertFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

/// The same hex as `Display`, so a fingerprint in any log line can be compared
/// with the clients file as it stands.
impl fmt::Debug for CertFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The certificate a connection proved in its handshake, if any (g9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCertificate(pub Option<CertFingerprint>);

/// A client certificate with 30 days or fewer of its stated lifetime left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifetimeWarning {
    pub client: String,
    pub fingerprint: CertFingerprint,
    pub not_after: NaiveDate,
    /// Below zero once the date is past.
    pub days_left: i64,
}

/// How many days before its stated end date a certificate is reported.
pub const CERT_WARN_DAYS: i64 = 30;

/// The certificates near or past their stated end date, in file order. An
/// entry that states no date is never reported.
pub fn lifetime_warnings(clients: &ClientSet, today: NaiveDate) -> Vec<LifetimeWarning> {
    clients
        .clients()
        .iter()
        .filter_map(|client| {
            let (fingerprint, not_after) = (client.cert?, client.cert_not_after?);
            let days_left = (not_after - today).num_days();
            (days_left <= CERT_WARN_DAYS).then(|| LifetimeWarning {
                client: client.name.clone(),
                fingerprint,
                not_after,
                days_left,
            })
        })
        .collect()
}

/// What the handshake asks of a client (g9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientCertPolicy {
    /// No entry lists a certificate. The handshake asks for none, as before g9.
    NotAsked,
    /// Asked for. A client with none goes on to the token check.
    Optional(Vec<CertFingerprint>),
    /// `--mcp-require-client-certs`. A client with none fails the handshake.
    Required(Vec<CertFingerprint>),
}

impl ClientCertPolicy {
    /// The policy these entries call for. With `require`, an entry that lists
    /// no certificate is an error: its client could never connect.
    pub fn for_clients(clients: &ClientSet, require: bool) -> Result<Self> {
        if require && let Some(client) = clients.clients().iter().find(|c| c.cert.is_none()) {
            anyhow::bail!(
                "MCP client '{}' has no cert_sha256, and --mcp-require-client-certs \
                 requires one for every client",
                client.name
            );
        }
        let listed: Vec<_> = clients.clients().iter().filter_map(|c| c.cert).collect();
        Ok(if require {
            Self::Required(listed)
        } else if listed.is_empty() {
            Self::NotAsked
        } else {
            Self::Optional(listed)
        })
    }
}

impl fmt::Display for ClientCertPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAsked => f.write_str("not asked for"),
            Self::Optional(listed) => write!(f, "optional, {} listed", listed.len()),
            Self::Required(listed) => write!(f, "required, {} listed", listed.len()),
        }
    }
}

/// The endpoint's own check of a client certificate (g9 design, 5.3).
///
/// rustls's standard verifier wants an authority that signed the certificate,
/// and there is none here. This one asks only whether the clients file lists
/// the certificate, and leaves the proof that the client holds its key to rustls.
#[derive(Debug)]
pub(crate) struct ListedClientCerts {
    listed: Vec<CertFingerprint>,
    mandatory: bool,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ListedClientCerts {
    pub(crate) fn new(
        listed: Vec<CertFingerprint>,
        mandatory: bool,
        algorithms: WebPkiSupportedAlgorithms,
    ) -> Self {
        Self {
            listed,
            mandatory,
            algorithms,
        }
    }
}

impl ClientCertVerifier for ListedClientCerts {
    fn client_auth_mandatory(&self) -> bool {
        self.mandatory
    }

    /// Empty: there is no authority to name.
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    /// Whether the clients file lists this certificate, and nothing more. The
    /// other certificates and the time are not read: no authority signs a
    /// client certificate, and its end date is the operator's to act on.
    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        let fingerprint = CertFingerprint::of_der(end_entity);
        // A plain scan: fingerprints are not secret, so timing tells nothing.
        if self.listed.contains(&fingerprint) {
            return Ok(ClientCertVerified::assertion());
        }
        // Debug, not warn: any stranger can send a certificate, and that must
        // not fill the journal.
        tracing::debug!(%fingerprint, "MCP client certificate is on no clients file entry");
        Err(rustls::Error::InvalidCertificate(
            CertificateError::ApplicationVerificationFailure,
        ))
    }

    /// Always an error. The endpoint serves only TLS 1.3 (s11), so rustls never
    /// calls this, and it must not pass anything if that ever changes.
    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.2 is not served".into()))
    }

    /// The proof that the client holds the certificate's key. The answer is
    /// rustls's own: a copy of a listed certificate fails here.
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::mcp_clients::ClientTier;
    use crate::commands::mcp_tls::server_provider;
    use crate::commands::mcp_tls::testing::client_cert;
    use chrono::Days;
    use std::time::Duration;

    const CERT: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn a_fingerprint_prints_as_its_hex() {
        let fp = CertFingerprint::parse(CERT).unwrap();
        assert_eq!(format!("{fp}"), CERT);
        assert_eq!(format!("{fp:?}"), CERT);
    }

    #[test]
    fn the_last_thirty_days_and_the_days_after_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mcp-clients.yaml");
        let entry = |name: &str, digit: &str| {
            format!(
                "  - name: {name}\n    tier: read\n    token_sha256: {}\n",
                digit.repeat(64)
            )
        };
        std::fs::write(
            &path,
            format!(
                "clients:\n{}    cert_sha256: {CERT}\n    cert_not_after: 2029-03-28\n{}{}",
                entry("laptop", "a"),
                entry("undated", "b"),
                entry("reader", "c"),
            ),
        )
        .unwrap();
        // `undated` lists a certificate and no date, `reader` no certificate.
        let clients = ClientSet::load(&path)
            .unwrap()
            .with_cert("undated", CertFingerprint::parse(&"d".repeat(64)).unwrap());
        assert!(clients.clients()[1].cert.is_some());

        let not_after = NaiveDate::from_ymd_opt(2029, 3, 28).unwrap();
        let warning = |days_left| LifetimeWarning {
            client: "laptop".into(),
            fingerprint: CertFingerprint::parse(CERT).unwrap(),
            not_after,
            days_left,
        };
        for (today, want) in [
            (not_after - Days::new(31), vec![]),
            (not_after - Days::new(30), vec![warning(30)]),
            (not_after, vec![warning(0)]),
            (not_after + Days::new(1), vec![warning(-1)]),
        ] {
            assert_eq!(lifetime_warnings(&clients, today), want, "{today}");
        }
    }

    #[test]
    fn the_fingerprint_is_the_sha256_of_every_byte() {
        assert_eq!(
            CertFingerprint::of_der(b"abc").to_string(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    fn check(listed: Vec<CertFingerprint>) -> ListedClientCerts {
        ListedClientCerts::new(
            listed,
            false,
            server_provider().signature_verification_algorithms,
        )
    }

    #[test]
    fn only_a_listed_certificate_passes_the_check() {
        let (alice, bob) = (client_cert("alice"), client_cert("bob"));
        let check = check(vec![alice.fingerprint]);
        let verify = |der: &CertificateDer<'_>| {
            check
                .verify_client_cert(der, &[], UnixTime::now())
                .map(|_| ())
        };
        let refused = Err(rustls::Error::InvalidCertificate(
            CertificateError::ApplicationVerificationFailure,
        ));
        assert_eq!(verify(&alice.der), Ok(()));
        assert_eq!(verify(&bob.der), refused, "another certificate");
        let mut changed = alice.der.to_vec();
        *changed.last_mut().unwrap() ^= 1;
        assert_eq!(verify(&changed.into()), refused, "its last byte changed");
    }

    #[test]
    fn the_extra_certificates_and_the_time_are_not_read() {
        let alice = client_cert("alice");
        let garbage = [
            CertificateDer::from(vec![0u8; 8]),
            CertificateDer::from(vec![0xffu8; 8]),
        ];
        let epoch = UnixTime::since_unix_epoch(Duration::ZERO);
        assert!(
            check(vec![alice.fingerprint])
                .verify_client_cert(&alice.der, &garbage, epoch)
                .is_ok()
        );
    }

    #[test]
    fn the_policy_follows_the_entries_and_the_flag() {
        let one = CertFingerprint::parse(&"1".repeat(64)).unwrap();
        let two = CertFingerprint::parse(&"2".repeat(64)).unwrap();
        let none = ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "alpha-token".into()),
            ("beta".into(), ClientTier::Read, "beta-token".into()),
        ]);
        let alpha_only = none.clone().with_cert("alpha", two);
        let both = alpha_only.clone().with_cert("beta", one);

        let policy = |clients, require| ClientCertPolicy::for_clients(clients, require);
        assert_eq!(policy(&none, false).unwrap(), ClientCertPolicy::NotAsked);
        assert_eq!(
            policy(&alpha_only, false).unwrap(),
            ClientCertPolicy::Optional(vec![two])
        );
        assert_eq!(
            policy(&both, true).unwrap(),
            ClientCertPolicy::Required(vec![two, one])
        );
        let m = policy(&alpha_only, true).unwrap_err().to_string();
        assert!(m.contains("'beta'"), "{m}");
        assert!(m.contains("--mcp-require-client-certs"), "{m}");
    }

    #[test]
    fn the_policy_prints_its_mode_and_count() {
        let fp = CertFingerprint::parse(CERT).unwrap();
        for (policy, want) in [
            (ClientCertPolicy::NotAsked, "not asked for"),
            (ClientCertPolicy::Optional(vec![fp]), "optional, 1 listed"),
            (
                ClientCertPolicy::Required(vec![fp, fp]),
                "required, 2 listed",
            ),
        ] {
            assert_eq!(policy.to_string(), want);
        }
    }
}
