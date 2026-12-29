//! Allocation limits applied during serialization, before response buffering.
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::io::{self, Write};

const MAX_RESPONSE: usize = 16 * 1024 * 1024;
pub struct BoundedJson<T>(pub T);
impl<T: Serialize> IntoResponse for BoundedJson<T> {
    fn into_response(self) -> Response {
        match encode(&self.0, MAX_RESPONSE) {
            Ok(bytes) => ([(header::CONTENT_TYPE, "application/json")], bytes).into_response(),
            Err(_) => (
                StatusCode::BAD_GATEWAY,
                "viewer response exceeds serialization limits",
            )
                .into_response(),
        }
    }
}
fn encode(value: &impl Serialize, cap: usize) -> serde_json::Result<Vec<u8>> {
    struct Limited {
        bytes: Vec<u8>,
        cap: usize,
    }
    impl Write for Limited {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if data.len() > self.cap.saturating_sub(self.bytes.len()) {
                return Err(io::Error::other("response byte limit"));
            }
            self.bytes.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut output = Limited {
        bytes: Vec::new(),
        cap,
    };
    serde_json::to_writer(&mut output, value)?;
    Ok(output.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serialization_enforces_its_exact_boundary() {
        assert_eq!(encode(&"abc", 5).unwrap(), b"\"abc\"");
        assert!(encode(&"abc", 4).is_err());
    }
}
