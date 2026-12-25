//! `hades-viewer hook`, the program that Claude Code runs on its events (g9
//! step 3). So far this holds only the command line that Claude Code is given.

// Used from Task 7 on (g9 step 3).
#![allow(dead_code)]

/// The command in every hook of the pairing, for the shell that Claude Code
/// starts.
///
/// It has this form because a hook must never get in the person's way. A
/// program that is not there exits with 127, and Claude Code shows a notice on
/// each prompt. An older program that does not know `hook` exits with 2, and
/// Claude Code then blocks the prompt. So the errors go nowhere and the exit
/// code is always 0.
pub const HOOK_COMMAND: &str = "hades-viewer hook 2>/dev/null || true";
