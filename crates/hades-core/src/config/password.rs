//! The ArangoDB password as its own type (s34).

use std::fmt;

/// An ArangoDB password that never shows itself in diagnostics.
///
/// s34 has the daemon hold one password per MCP account, so a stray `{:?}` on
/// a config would leak many of them. There is deliberately no `Display`,
/// `Serialize` or `Deserialize`: reading the value takes an explicit
/// [`expose`](Self::expose), which is easy to find and review.
#[derive(Clone, PartialEq, Eq)]
pub struct Password(String);

impl Password {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The secret itself, for building credentials. Never log the result.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Password {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<hidden>")
    }
}

impl From<String> for Password {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for Password {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

#[cfg(test)]
mod tests {
    use super::Password;

    #[test]
    fn a_password_prints_as_hidden() {
        let password = Password::new("s3cret-value");
        assert_eq!(format!("{password:?}"), "<hidden>");
        assert_eq!(password.expose(), "s3cret-value");
    }

    #[test]
    fn a_config_never_prints_its_password() {
        let mut config = crate::config::HadesConfig::default();
        config.database.password = Some("s3cret-value".into());
        let shown = format!("{config:?}");
        assert!(!shown.contains("s3cret-value"), "{shown}");
        assert!(shown.contains("<hidden>"), "{shown}");
    }
}
