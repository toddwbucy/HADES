/// The real `hades-viewer conversations` against the real endpoint, with logins on
/// (g16, the check of step s64).
mod conversation_outcomes {
    use super::home_read_outcomes::all_of;
    use super::*;
    use hades_core::schema_apply::{self, ApplyOptions};
    use std::os::unix::fs::PermissionsExt;

    const SESSION: &str = "11111111-1111-4111-8111-111111111111";

    /// The front end's program. It is in a crate that shares nothing with this one, so
    /// cargo does not build it for this test by itself.
    fn viewer() -> PathBuf {
        let built = Path::new(env!("CARGO_BIN_EXE_hades"));
        let target = built.parent().unwrap().parent().unwrap();
        let made = std::process::Command::new(env!("CARGO"))
            .args(["build", "--locked", "--offline", "-p", "hades-frontend"])
            .args(["--bin", "hades-viewer", "--target-dir"])
            .arg(target)
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
            .output()
            .unwrap();
        let told = String::from_utf8_lossy(&made.stderr);
        assert!(made.status.success(), "{told}");
        target.join("debug/hades-viewer")
    }

    /// A made-up home folder with the identity of alpha.
    struct Laptop {
        dir: tempfile::TempDir,
        viewer: PathBuf,
        url: String,
        /// What the program said, on both outputs.
        said: std::sync::Mutex<String>,
    }

    impl Laptop {
        fn new(address: std::net::SocketAddr) -> Self {
            let laptop = Self {
                dir: tempfile::tempdir().unwrap(),
                viewer: viewer(),
                url: format!("https://{address}/mcp"),
                said: Default::default(),
            };
            laptop.write("id/client.token", &format!("{ALPHA_TOKEN}\n"));
            laptop.write("id/endpoint.crt", &fixture_tls().cert.pem());
            for folder in ["id", "home"] {
                std::fs::create_dir_all(laptop.at(folder)).unwrap();
                let mode = std::fs::Permissions::from_mode(0o700);
                std::fs::set_permissions(laptop.at(folder), mode).unwrap();
            }
            laptop
        }

        fn at(&self, name: &str) -> PathBuf {
            self.dir.path().join(name)
        }

        /// Only its owner can read or write it, or a folder made for it.
        fn write(&self, name: &str, text: &str) {
            let path = self.at(name);
            let folder = path.parent().unwrap();
            std::fs::create_dir_all(folder).unwrap();
            std::fs::set_permissions(folder, std::fs::Permissions::from_mode(0o700)).unwrap();
            std::fs::write(&path, text).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        /// Run the program to its end and give what it wrote to stdout.
        async fn run(&self, args: &[&str]) -> Value {
            let ran = Command::new(&self.viewer)
                .args(args)
                .args(["--mcp-endpoint", &self.url, "--identity-dir"])
                .arg(self.at("id"))
                .env_clear()
                .env("HOME", self.at("home"))
                .stdin(std::process::Stdio::null())
                .kill_on_drop(true)
                .output();
            let ran = tokio::time::timeout(std::time::Duration::from_secs(120), ran)
                .await
                .expect("hades-viewer did not end")
                .unwrap();
            let (out, err) = (
                String::from_utf8_lossy(&ran.stdout),
                String::from_utf8_lossy(&ran.stderr),
            );
            assert!(ran.status.success(), "{args:?}\n{out}\n{err}");
            self.said
                .lock()
                .unwrap()
                .push_str(&format!("{out}\n{err}\n"));
            serde_json::from_str(&out).unwrap_or_else(|_| panic!("{args:?}\n{out}\n{err}"))
        }

        /// Write the session file with these messages: who, the text and a changed file.
        fn session(&self, messages: &[(&str, &str, Option<&str>)]) {
            let cwd = self.at("home/demo");
            let mut lines = String::new();
            for (n, (who, text, file)) in messages.iter().enumerate() {
                let mut content = vec![json!({"type": "text", "text": text})];
                if let Some(file) = file {
                    content.push(json!({"type": "tool_use", "name": "Edit",
                        "input": {"file_path": cwd.join(file)}}));
                }
                let mut line = json!({"type": who, "uuid": format!("message-{n}"), "cwd": cwd,
                    "timestamp": format!("2026-12-24T10:0{n}:00.000Z"), "gitBranch": "main",
                    "message": {"role": who, "content": content}});
                if *who == "user" {
                    line["origin"] = json!({"kind": "human"});
                }
                lines.push_str(&format!("{line}\n"));
            }
            self.write(
                &format!("home/.claude/projects/demo/{SESSION}.jsonl"),
                &lines,
            );
        }
    }

    /// The parts of the conversation, each with its revision.
    fn revisions(rows: &Value) -> std::collections::BTreeMap<String, String> {
        let documents = rows["documents"].as_array().unwrap().iter();
        let text = |value: &Value| value.as_str().unwrap().to_owned();
        documents
            .filter(|row| row["kind"] == "conversation")
            .map(|row| (text(&row["part"]), text(&row["_rev"])))
            .collect()
    }

    #[tokio::test]
    async fn account_wall_conversations() {
        with_temp_accounts("talks", |fx| async move {
            // Written in pieces, so that no scanner of this repository takes them for real.
            let password = ["planted", "pass", "4711"].join("-");
            let token = ["ghp", &"FakeToken0".repeat(4)[..36]].join("_");
            let named = ["planted", "words", "of", "a", "file"].join(" ");
            let embedder = Embedder::for_task("pictures").await;
            let tree = tempfile::tempdir().unwrap();
            let copies = tempfile::tempdir().unwrap();
            let mode = std::fs::Permissions::from_mode(0o700);
            std::fs::set_permissions(copies.path(), mode).unwrap();
            let schema = include_str!("../../../../config/schemas/home.yaml");
            let schema = schema_apply::parse(schema).unwrap();
            let mut pools = Vec::new();
            for account in [&fx.a, &fx.b] {
                let client = || fx.client(account, &account.database);
                let pool = ArangoPool::new(client(), client());
                schema_apply::apply(&pool, &schema, ApplyOptions::default())
                    .await
                    .unwrap();
                pools.push(pool);
            }
            let folder = copies.path().join(&fx.a.database);
            let extra = [
                "--mcp-user-files-dir",
                copies.path().to_str().unwrap(),
                "--mcp-user-files-reserve-mib",
                "0",
            ];
            let wall = start_wall_daemon(&fx, "provision", &embedder, tree.path(), &extra).await;
            let mut seen = Vec::new();

            // 1. A home with a project, a private folder and a file that holds a secret.
            let laptop = Laptop::new(wall.address);
            laptop.write("home/demo/before.rs", "fn quartz() {}\n");
            laptop.write("home/Diary/monday.md", "Nothing.\n");
            laptop.write("home/keys/app.txt", &format!("{named}\n"));
            laptop.write(
                "home/.config/hades/map.yaml",
                "private: [Diary]\nsecrets: [keys/app.txt]\n",
            );
            laptop.run(&["map"]).await;

            // 2. A talk of two exchanges, the first long enough to be a part of its own.
            let first = format!(
                "The password: {password} and {token} and {named}, as ~/Diary/monday.md says.\n{}",
                "We chose quartz. ".repeat(600)
            );
            let mut talk = vec![
                ("user", first.as_str(), None),
                ("assistant", "The file is changed.", Some("before.rs")),
                ("user", "And what of sapphire?", None),
                ("assistant", "We keep sapphire, because it is hard.", None),
            ];
            laptop.session(&talk);
            let sent = laptop.run(&["conversations"]).await;
            assert_eq!(sent["sent"]["conversations"], 1, "{sent}");
            assert_eq!(sent["sent"]["parts"], 2, "{sent}");
            let took = &sent["taken_out"];
            for kind in ["named_secrets", "known_shapes", "private_paths"] {
                assert!(took[kind].as_u64().unwrap() >= 1, "{kind}: {sent}");
            }

            // 3. The planted values are nowhere, and the rest of the text is there.
            let (rows, files) = all_of(&pools[0], &folder).await;
            let stored = rows.to_string();
            assert!(stored.contains("We chose quartz.") && stored.contains("[secret removed]"));
            let asked = embedder.texts.lock().unwrap().join("\n");
            let log = std::fs::read_to_string(&wall.log).unwrap();
            assert!(log.contains("mcp tool call"), "the log was not captured");
            let said = laptop.said.lock().unwrap().clone();
            for (value, kind) in [
                (&password, "password"),
                (&token, "token"),
                (&named, "named secret"),
            ] {
                assert!(!stored.contains(value.as_str()), "{kind} in the database");
                assert!(!asked.contains(value.as_str()), "{kind} at the embedder");
                assert!(!log.contains(value.as_str()), "{kind} in the log");
                assert!(!said.contains(value.as_str()), "{kind} on the screen");
                assert!(
                    !files.join("\n").contains(value.as_str()),
                    "{kind} as a name"
                );
            }
            assert!(!stored.contains("Diary") && !log.contains("Diary"));
            assert!(!log.contains("We chose quartz."), "the log holds the talk");
            // The reader keeps no copy of a file.
            assert!(
                !files.iter().any(|file| file.contains("jsonl")),
                "{files:?}"
            );

            // 4. A second run sends nothing and changes nothing.
            let texts = embedder.texts.lock().unwrap().len();
            let again = laptop.run(&["conversations"]).await;
            assert_eq!(again["sent"]["parts"], 0, "{again}");
            assert_eq!(again["unchanged_parts"], 2, "{again}");
            assert_eq!(embedder.texts.lock().unwrap().len(), texts);
            assert!(all_of(&pools[0], &folder).await.0 == rows);

            // 5. One more exchange changes the last part and no other.
            let before = revisions(&rows);
            talk.push(("user", "Thank you.", None));
            laptop.session(&talk);
            let grown = laptop.run(&["conversations"]).await;
            assert_eq!(grown["sent"]["parts"], 1, "{grown}");
            let (rows, _) = all_of(&pools[0], &folder).await;
            let after = revisions(&rows);
            assert_eq!(after.len(), 2);
            assert_eq!(after["t0001"], before["t0001"]);
            assert_ne!(after["t0002"], before["t0002"]);

            // 6. The part leads to the file that it changed, also under a new name.
            let leads_to = |rows: &Value| {
                let edges = rows["conversation_file_edges"].as_array().unwrap();
                assert_eq!(edges.len(), 1, "{edges:?}");
                let files = rows["home_files"].as_array().unwrap();
                let file = files.iter().find(|file| file["_id"] == edges[0]["_to"]);
                file.expect("the link ends at no file")["name"].clone()
            };
            assert_eq!(leads_to(&rows), "before.rs");
            let demo = laptop.at("home/demo");
            std::fs::rename(demo.join("before.rs"), demo.join("after.rs")).unwrap();
            laptop.run(&["map"]).await;
            let quiet = laptop.run(&["conversations"]).await;
            assert_eq!(quiet["sent"]["parts"], 0, "{quiet}");
            let (rows, _) = all_of(&pools[0], &folder).await;
            assert_eq!(leads_to(&rows), "after.rs");

            // 7. A search in the project finds the passage with its date.
            let alpha = PrivateMcp::connect_as(wall.address, ALPHA_TOKEN).await;
            let beta = PrivateMcp::connect_as(wall.address, BETA_TOKEN).await;
            let agent = PrivateMcp::connect_as(wall.address, AGENT_TOKEN).await;
            let ask = |project: &str| {
                json!({"text": "sapphire", "collection": "default", "limit": 1,
                    "filter": {"project": project}})
            };
            for mcp in [&alpha, &agent] {
                let found = call_seen(mcp, &mut seen, "db_query", ask("demo")).await;
                let found = tool_envelope(&found);
                let hit = &found["data"]["results"][0];
                assert!(
                    hit["text"].as_str().unwrap().contains("sapphire"),
                    "{found}"
                );
                assert_eq!(hit["project"], "demo", "{found}");
                let at = hit["started_at"].as_str().unwrap();
                assert!(at.starts_with("2026-12-24T10:02"), "{found}");
            }
            for (mcp, project) in [(&alpha, "other"), (&beta, "demo")] {
                let none = call_seen(mcp, &mut seen, "db_query", ask(project)).await;
                let none = tool_envelope(&none);
                assert_eq!(none["success"], true, "{none}");
                assert_eq!(none["data"]["results"], json!([]), "{none}");
            }

            // 8. The agent stores nothing and removes nothing, a dry run neither.
            let conversation = rows["conversations"][0]["_key"].as_str().unwrap();
            for (tool, args) in [
                (
                    "conversation_put",
                    json!({"conversation": conversation, "part": "t0001",
                        "sha256": "0".repeat(64)}),
                ),
                (
                    "conversation_forget",
                    json!({"conversation": conversation, "dry_run": true}),
                ),
                (
                    "conversation_forget",
                    json!({"conversation": conversation, "dry_run": false}),
                ),
            ] {
                let refused = tool_envelope(&call_seen(&agent, &mut seen, tool, args).await);
                assert_eq!(refused["error_code"], "ACCESS_DENIED", "{tool}: {refused}");
            }
            assert!(all_of(&pools[0], &folder).await.0 == rows);

            // 9. Forgetting looks first, and then leaves nothing. It stays away.
            let look = laptop.run(&["conversations", "forget", SESSION]).await;
            assert_eq!(look["removed"], false, "{look}");
            assert!(all_of(&pools[0], &folder).await.0 == rows);
            let took = laptop
                .run(&["conversations", "forget", SESSION, "--yes"])
                .await;
            assert_eq!(took["removed"], true, "{took}");
            let away = laptop.run(&["conversations"]).await;
            assert_eq!(away["forgotten"], 1, "{away}");
            let (rows, _) = all_of(&pools[0], &folder).await;
            for name in [
                "documents",
                "chunks",
                "embeddings",
                "conversations",
                "pull_requests",
                "conversation_part_edges",
                "conversation_file_edges",
                "conversation_pull_edges",
            ] {
                assert_eq!(rows[name], json!([]), "{name}");
            }
            // One row is left, which holds the id and nothing else.
            let held = rows["conversation_forgotten"].as_array().unwrap();
            assert_eq!(held.len(), 1, "{held:?}");
            assert_eq!(held[0]["_key"], conversation);
            assert_eq!(held[0].as_object().unwrap().len(), 3, "{held:?}");

            // 10. Without the record on the computer the run learns the mark and sends
            // nothing. `--again` lifts it and sends.
            std::fs::remove_file(laptop.at("id/conversations.json")).unwrap();
            let lost = laptop.run(&["conversations"]).await;
            assert_eq!(lost["forgotten"], 1, "{lost}");
            assert_eq!(lost["sent"]["parts"], 0, "{lost}");
            assert!(all_of(&pools[0], &folder).await.0 == rows);
            let back = laptop.run(&["conversations", "--again", SESSION]).await;
            assert_eq!(back["sent"]["parts"], 2, "{back}");
            let (rows, _) = all_of(&pools[0], &folder).await;
            assert_eq!(rows["conversation_forgotten"], json!([]));

            assert_wall_kept_its_secrets(&fx, &wall.log, &seen);
        })
        .await;
    }
}
