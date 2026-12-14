//! Placeholder entry point; the real server replaces it in a later task.

use hades_extractor::config::Config;

fn main() {
    if let Err(e) = Config::from_lookup(|k| std::env::var(k).ok()) {
        eprintln!("hades-extractor: {e}");
        std::process::exit(2);
    }
}
