//! The client certificates the MCP endpoint knows (g9).
//!
//! A certificate is trusted because a clients file entry lists its
//! fingerprint, not because anyone signed it, so the fingerprint is all that
//! is kept. Nothing here reads a field inside a certificate: the end date is
//! the one the operator states in the clients file.

use std::fmt;

use chrono::NaiveDate;

use super::mcp_clients::{ClientSet, parse_hash};

/// The SHA-256 of a whole certificate in DER form (g9).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CertFingerprint([u8; 32]);

impl CertFingerprint {
    /// 64 lowercase hex characters, or None. The rule `token_sha256` has.
    pub fn parse(hex: &str) -> Option<Self> {
        parse_hash(hex).map(Self)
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

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Days;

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
}
