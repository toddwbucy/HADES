//! The reader of Claude Code conversations (g16): a mode of the front end that sends
//! the talk of the user's sessions to the user's own database.
//!
//! The order is fixed: private paths out, then secrets out, then cut into parts, then
//! hash, then send. No text of a conversation is in an error or in the summary.

mod clean;
mod parts;
mod record;
