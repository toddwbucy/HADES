//! Removing a conversation, or parts of one (g16).

use serde_json::Value;

use super::model::{ForgetParams, check_forget};
use crate::db::ArangoPool;
use crate::dispatch::HandlerError;

pub async fn forget(_pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
    check_forget(&params)?;
    Err(HandlerError::ServiceError("not there yet".into()))
}
