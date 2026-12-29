//! Whose fault it is that a file could not be read (g13 step 3).
//!
//! A file that fails with the same bytes each time must not wait for ever: it would
//! keep its whole project waiting and take the place of others. A file that failed
//! because a service was away must be tried again. So each failure says which it is.

use serde::{Deserialize, Serialize};
use tonic::Code;

use crate::db::ArangoError;
use crate::persephone::embedding::EmbeddingError;
use crate::persephone::extraction::ExtractionError;
use crate::pipeline::PipelineError;

/// "resource limit exceeded": the statement needed more memory than it may use.
const TOO_MUCH_MEMORY: u32 = 32;

/// Whose fault a failure is, which says when the same bytes are tried again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fault {
    /// A service was away, or the time ran out. The next read tries it again.
    Outside,
    /// Most likely the file's, and nothing proves it. It is tried again after a day.
    Doubt,
    /// The same bytes fail again. Only a request for them tries them again.
    File,
}

impl From<&ArangoError> for Fault {
    /// A database that refuses what is stored refuses it again tomorrow, but another
    /// version of HADES can send something else.
    fn from(error: &ArangoError) -> Self {
        match error {
            ArangoError::Api {
                error_num: TOO_MUCH_MEMORY,
                ..
            }
            | ArangoError::Api {
                status: 400 | 413 | 422,
                ..
            }
            | ArangoError::Http {
                status: 400 | 413 | 422,
                ..
            } => Self::Doubt,
            _ => Self::Outside,
        }
    }
}

impl From<&EmbeddingError> for Fault {
    fn from(error: &EmbeddingError) -> Self {
        match error {
            _ if error.refuses_this_input() => Self::File,
            // A wrong address or a refused login says it of each file, and so can a
            // backend that gives no code.
            _ if error.is_input_refusal() => Self::Doubt,
            _ => Self::Outside,
        }
    }
}

impl From<&ExtractionError> for Fault {
    fn from(error: &ExtractionError) -> Self {
        match error {
            ExtractionError::NoContent => Self::File,
            // An extractor without a model says the same of each file.
            ExtractionError::InvalidResponse(_) => Self::Doubt,
            ExtractionError::Status(status) => match status.code() {
                Code::InvalidArgument
                | Code::FailedPrecondition
                | Code::OutOfRange
                | Code::Unimplemented => Self::File,
                Code::Internal => Self::Doubt,
                _ => Self::Outside,
            },
            _ => Self::Outside,
        }
    }
}

impl From<&PipelineError> for Fault {
    fn from(error: &PipelineError) -> Self {
        match error {
            PipelineError::Extraction(error) => error.into(),
            PipelineError::Embedding(error) => error.into(),
            PipelineError::Database(error) => error.into(),
            PipelineError::EmptyChunks | PipelineError::Figure { .. } => Self::File,
            PipelineError::ImageRead { .. } => Self::Outside,
            PipelineError::Other(_) => Self::Doubt,
        }
    }
}

impl Fault {
    /// The fault of an error whose cause is somewhere in its chain. One that names no
    /// service is in doubt.
    pub fn of(error: &anyhow::Error) -> Self {
        error
            .chain()
            .find_map(|cause| {
                let database = cause.downcast_ref::<ArangoError>().map(Self::from);
                let embedding = || cause.downcast_ref::<EmbeddingError>().map(Self::from);
                // The copy could not be read from the disk.
                let disk = || cause.is::<std::io::Error>().then_some(Self::Outside);
                database.or_else(embedding).or_else(disk)
            })
            .unwrap_or(Self::Doubt)
    }
}

/// What a report says of a database error. The database's own text can hold the key of a
/// row, and the key of a code row or a symbol holds a part of a name.
pub fn database_text(error: &ArangoError) -> String {
    match error {
        ArangoError::Api {
            status, error_num, ..
        } => format!("the database refused it (HTTP {status}, error {error_num})"),
        ArangoError::Http { status, .. } => format!("the database refused it (HTTP {status})"),
        _ => "the database did not answer".into(),
    }
}

/// What a report says of an error whose text can name anything: which service it came
/// from, in fixed words and numbers.
pub fn fixed_text(error: &anyhow::Error) -> String {
    error
        .chain()
        .find_map(|cause| {
            if let Some(error) = cause.downcast_ref::<ArangoError>() {
                Some(database_text(error))
            } else if cause.is::<EmbeddingError>() {
                Some("the embedding service is away, or did not answer as expected".into())
            } else if cause.is::<ExtractionError>() {
                Some("the extraction service is away, or did not answer as expected".into())
            } else {
                let error = cause.downcast_ref::<std::io::Error>()?;
                Some(format!("the disk of the backend failed: {}", error.kind()))
            }
        })
        .unwrap_or_else(|| "it ended on an error of the backend".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonic::Status;

    #[test]
    fn a_service_that_is_away_is_not_the_fault_of_a_file() {
        let extraction =
            |status: Status| Fault::from(&PipelineError::from(ExtractionError::from(status)));
        for (status, fault) in [
            (Status::invalid_argument("not a PDF"), Fault::File),
            (Status::failed_precondition("too many pages"), Fault::File),
            (Status::internal("a model is missing"), Fault::Doubt),
            (Status::unavailable("closing"), Fault::Outside),
            (Status::resource_exhausted("busy"), Fault::Outside),
            (Status::deadline_exceeded("slow"), Fault::Outside),
            (Status::unknown("?"), Fault::Outside),
        ] {
            let code = status.code();
            assert_eq!(extraction(status), fault, "{code:?}");
        }
        let http = |status, code: &str| EmbeddingError::Http {
            status,
            message: format!("{{\"error\": {{\"code\": \"{code}\"}}}}"),
        };
        let bare = |status| EmbeddingError::Http {
            status,
            message: "Not Found".into(),
        };
        for (error, fault) in [
            (bare(413), Fault::File),
            // A wrong address, a refused login: it says nothing of the file.
            (bare(400), Fault::Doubt),
            (bare(401), Fault::Doubt),
            (bare(403), Fault::Doubt),
            (bare(404), Fault::Doubt),
            (http(400, "PE_INVALID_IMAGE"), Fault::File),
            (http(413, "PE_INPUT_TOO_LARGE"), Fault::File),
            (http(400, "PE_INVALID_TASK"), Fault::Outside),
            (http(503, "PE_BUSY"), Fault::Outside),
            (EmbeddingError::Timeout(30), Fault::Outside),
        ] {
            assert_eq!(Fault::from(&error), fault, "{error}");
            // Also through what the code phase says around it.
            assert_eq!(Fault::of(&anyhow::Error::new(error).context("a")), fault);
        }
    }

    #[test]
    fn a_text_for_a_report_has_no_word_of_the_error() {
        let database = ArangoError::Api {
            status: 409,
            error_num: 1210,
            message: "conflicting key: f2_salary_py__ab".into(),
            body: serde_json::Value::Null,
        };
        let disk = std::io::Error::other("salary.py");
        for (error, text) in [
            (
                anyhow::Error::new(database),
                "the database refused it (HTTP 409, error 1210)",
            ),
            (
                anyhow::Error::new(EmbeddingError::Connection("salary.py".into())),
                "the embedding service is away, or did not answer as expected",
            ),
            (
                anyhow::Error::new(ExtractionError::InvalidResponse("salary.py".into())),
                "the extraction service is away, or did not answer as expected",
            ),
            (
                anyhow::Error::new(disk),
                "the disk of the backend failed: other error",
            ),
            (
                anyhow::anyhow!("salary.py"),
                "it ended on an error of the backend",
            ),
        ] {
            assert_eq!(fixed_text(&error.context("reading salary.py")), text);
        }
    }

    #[test]
    fn a_database_that_is_away_is_not_the_fault_of_a_file() {
        let api = |status, error_num| ArangoError::Api {
            status,
            error_num,
            message: String::new(),
            body: serde_json::Value::Null,
        };
        for (error, fault) in [
            (api(400, 1505), Fault::Doubt),
            (api(500, TOO_MUCH_MEMORY), Fault::Doubt),
            (api(409, 1200), Fault::Outside),
            (api(503, 0), Fault::Outside),
            (
                ArangoError::Request("request timed out".into()),
                Fault::Outside,
            ),
        ] {
            assert_eq!(Fault::from(&error), fault, "{error}");
        }
        assert_eq!(Fault::of(&anyhow::anyhow!("no cause")), Fault::Doubt);
    }
}
