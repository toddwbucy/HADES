//! Storing one part of a conversation (g16).

use serde_json::Value;

use super::model::{PutParams, check};
use crate::config::HadesConfig;
use crate::db::ArangoPool;
use crate::dispatch::HandlerError;

pub async fn put(
    _pool: &ArangoPool,
    _config: &HadesConfig,
    params: PutParams,
) -> Result<Value, HandlerError> {
    check(&params)?;
    Err(HandlerError::ServiceError("not there yet".into()))
}
