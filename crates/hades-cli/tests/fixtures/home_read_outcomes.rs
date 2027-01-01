/// The child that reads the chosen files of a home map, started as the daemon starts
/// it: with a sealed snapshot and no path (g13 step 3).
mod home_read_outcomes {
    use super::*;
    use base64::Engine as _;
    use hades_core::HadesConfig;
    use hades_core::config::snapshot::Snapshot;
    use hades_core::db::query::{self, ExecutionTarget};
    use hades_core::home::{
        self, HomeRead,
        choice::{Choice, Rule},
        files::{FileLimits, UserFiles},
        model::{ApplyParams, ChooseParams, PutParams, Unchoose},
        reading::{code_id, document_id, Which},
    };
    use hades_core::schema_apply::{self, ApplyOptions};
    use hades_proto::extraction::{
        CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo, RenderRegionRequest,
        RenderRegionResponse,
        extraction_service_server::{ExtractionService, ExtractionServiceServer},
    };
    use sha2::Digest;
    use std::collections::HashMap;
    use std::time::Duration;
    use tonic::{Request, Response, Status};

    const WAIT: Duration = Duration::from_secs(60);

    /// It repeats the path that it was given, as the real one does, and refuses a text
    /// with the word `unreadable` in it with an error that holds the path.
    struct Extractor;
    #[tonic::async_trait]
    impl ExtractionService for Extractor {
        async fn extract(
            &self,
            request: Request<ExtractRequest>,
        ) -> Result<Response<ExtractResponse>, Status> {
            let request = request.into_inner();
            let path = request.file_path;
            let bytes = match request.content.is_empty() {
                true => std::fs::read(&path).map_err(|e| Status::not_found(format!("{path}: {e}")))?,
                false => request.content,
            };
            let text = String::from_utf8(bytes).unwrap_or_else(|_| "A picture of quartz.".into());
            if text.contains("unreadable") {
                return Err(Status::invalid_argument(format!("cannot convert {path}")));
            }
            Ok(Response::new(ExtractResponse {
                full_text: text,
                metadata: [("source".into(), path)].into(),
                ..Default::default()
            }))
        }
        async fn render_region(
            &self,
            _: Request<RenderRegionRequest>,
        ) -> Result<Response<RenderRegionResponse>, Status> {
            Err(Status::unimplemented("render_region"))
        }
        async fn capabilities(
            &self,
            _: Request<CapabilitiesRequest>,
        ) -> Result<Response<ExtractorInfo>, Status> {
            Ok(Response::new(ExtractorInfo::default()))
        }
    }

    /// The extractor at the place that `start_wall_daemon` tells its daemon.
    pub fn stand_in_extractor(embedder: &Embedder) -> JoinHandle<()> {
        let socket = embedder._directory.path().join("absent-extractor.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let incoming = futures::stream::unfold(listener, |listener| async {
            Some((listener.accept().await.map(|(peer, _)| peer), listener))
        });
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(ExtractionServiceServer::new(Extractor))
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        })
    }

    fn key(n: u32) -> String {
        format!("{n:032x}")
    }

    fn sha(bytes: &[u8]) -> String {
        let hash = sha2::Sha256::digest(bytes);
        hash.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn folder(n: u32, parent: &str, name: &str, repo: bool) -> Value {
        json!({"op": "add", "key": key(n), "parent": parent, "name": name, "node": {
            "kind": "folder", "dev": "1", "ino": n.to_string(), "repo": repo,
        }})
    }

    fn file_node(n: u32, bytes: &[u8], second: u32) -> Value {
        json!({
            "kind": "file", "dev": "1", "ino": n.to_string(), "size": bytes.len(),
            "mtime": format!("2026-12-24T10:11:{second:02}.000000000Z"), "link": false,
        })
    }

    fn moved(n: u32, parent: &str, name: &str) -> Value {
        json!({"op": "move", "key": key(n), "parent": parent, "name": name})
    }

    /// One user's map with its folder of copies, and the services that a read needs.
    struct Home {
        pool: ArangoPool,
        config: HadesConfig,
        embedder: Embedder,
        extractor: JoinHandle<()>,
        files: UserFiles,
        /// A folder that is the whole `PATH` of the child.
        path: Option<PathBuf>,
        dir: tempfile::TempDir,
    }

    impl Drop for Home {
        fn drop(&mut self) {
            self.extractor.abort();
        }
    }

    impl Home {
        async fn new(pool: ArangoPool) -> Self {
            let schema = include_str!("../../../../config/schemas/home.yaml");
            let schema = schema_apply::parse(schema).unwrap();
            schema_apply::apply(&pool, &schema, ApplyOptions::default())
                .await
                .unwrap();
            let dir = tempfile::tempdir().unwrap();
            let users = dir.path().join("users");
            std::fs::create_dir(&users).unwrap();
            std::fs::set_permissions(&users, std::os::unix::fs::PermissionsExt::from_mode(0o700))
                .unwrap();
            let limits = FileLimits {
                max_file: 4 << 20,
                max_user: 64 << 20,
                reserve: 0,
            };
            let files = UserFiles::for_database(&users, pool.database(), limits).unwrap();

            let socket = dir.path().join("extractor.sock");
            let listener = tokio::net::UnixListener::bind(&socket).unwrap();
            let incoming = futures::stream::unfold(listener, |listener| async {
                Some((listener.accept().await.map(|(peer, _)| peer), listener))
            });
            let extractor = tokio::spawn(async move {
                tonic::transport::Server::builder()
                    .add_service(ExtractionServiceServer::new(Extractor))
                    .serve_with_incoming(incoming)
                    .await
                    .unwrap();
            });
            let embedder = Embedder::for_task("pictures").await;

            let mut config = HadesConfig::default();
            let server = std::env::var("ARANGO_SOCKET").unwrap();
            config.database.name = Some(pool.database().into());
            config.database.username =
                std::env::var("HADES_TEST_USER").unwrap_or_else(|_| "root".into());
            config.database.password = Some(std::env::var("ARANGO_PASSWORD").unwrap().into());
            config.database.sockets.readonly = Some(server.clone());
            config.database.sockets.readwrite = Some(server);
            config.embedding.service.socket = embedder.socket.to_str().unwrap().into();
            config.extraction.service.socket = socket.to_str().unwrap().into();
            config.gpu.enabled = false;
            Self {
                pool,
                config,
                embedder,
                extractor,
                files,
                path: None,
                dir,
            }
        }

        async fn map(&self, ops: Vec<Value>) -> Value {
            let revision = home::revision(&self.pool).await.unwrap();
            let mut params: ApplyParams =
                serde_json::from_value(json!({"revision": revision, "ops": ops})).unwrap();
            params.files = Some(self.files.clone());
            let reply = home::apply(&self.pool, params).await.unwrap();
            assert_eq!(reply["unchanged"], 0, "{reply}");
            reply
        }

        async fn choose(&self, nodes: &[&str], remove: &[&str]) {
            let set = nodes.iter().map(|node| Choice {
                node: node.to_string(),
                rule: Rule::Include,
                patterns: vec![],
            });
            let remove = remove.iter().map(|node| Unchoose {
                node: node.to_string(),
                rule: None,
            });
            let params = ChooseParams {
                set: set.collect(),
                remove: remove.collect(),
                ..ChooseParams::default()
            };
            home::choose(&self.pool, params).await.unwrap();
        }

        /// Send a chosen file, as `hades-viewer map upload` does.
        async fn put(&self, n: u32, bytes: &[u8]) {
            let row = self.row("home_files", &key(n)).await;
            let params = PutParams {
                key: key(n),
                sha256: sha(bytes),
                size: bytes.len() as u64,
                mtime: row["mtime"].as_str().unwrap().into(),
                offset: None,
                data: Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
                files: Some(self.files.clone()),
            };
            home::put(&self.pool, params).await.unwrap();
        }

        /// Map files into a folder that a choice covers, and send them.
        async fn add(&self, files: &[(u32, &str, &str, &[u8])]) {
            let op = |(n, parent, name, bytes): &(u32, &str, &str, &[u8])| {
                json!({"op": "add", "key": key(*n), "parent": parent, "name": name,
                    "node": file_node(*n, bytes, 1)})
            };
            self.map(files.iter().map(op).collect()).await;
            for (n, _, _, bytes) in files {
                self.put(*n, bytes).await;
            }
        }

        async fn edit(&self, n: u32, bytes: &[u8]) {
            let node = file_node(n, bytes, 2);
            self.map(vec![json!({"op": "change", "key": key(n), "node": node})])
                .await;
        }

        fn child(&self, only: Option<&[u32]>) -> tokio::process::Child {
            static JOBS: AtomicUsize = AtomicUsize::new(1);
            let mut config = self.config.clone();
            config.home_read = Some(HomeRead {
                files: self.files.clone(),
                job: format!("{:032x}", JOBS.fetch_add(1, Ordering::SeqCst)),
                which: Which {
                    only: only.map(|only| only.iter().map(|n| key(*n)).collect()),
                    older_than: None,
                },
            });
            let mut command = Command::new(env!("CARGO_BIN_EXE_hades"));
            let snapshot = Snapshot::new(&config).unwrap();
            let fd = snapshot.inherit(&mut command);
            if let Some(path) = &self.path {
                command.env("PATH", path);
            }
            command
                .arg("--resolved-config-fd")
                .arg(fd.to_string())
                .arg("ingest")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .unwrap()
        }

        async fn end(&self, child: tokio::process::Child, outcome: &str) -> Value {
            let output = tokio::time::timeout(WAIT, child.wait_with_output())
                .await
                .expect("the read did not end")
                .unwrap();
            let told = || {
                format!(
                    "stdout={}\nstderr={}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                )
            };
            let report: Value =
                serde_json::from_slice(&output.stdout).unwrap_or_else(|_| panic!("{}", told()));
            assert_eq!(report["data"]["outcome"], outcome, "{}", told());
            assert_eq!(report["success"], outcome == "completed", "{}", told());
            assert_eq!(output.status.success(), outcome == "completed", "{}", told());
            report["data"].clone()
        }

        async fn read(&self) -> Value {
            self.end(self.child(None), "completed").await
        }

        async fn read_only(&self, only: &[u32]) -> Value {
            self.end(self.child(Some(only)), "completed").await
        }

        async fn rows(&self, aql: &str, bind: Value) -> Vec<Value> {
            let writer = ExecutionTarget::Writer;
            query::query(&self.pool, aql, Some(&bind), Some(10_000), false, writer)
                .await
                .unwrap()
                .results
        }

        async fn row(&self, collection: &str, key: &str) -> Value {
            let aql = "FOR d IN @@c FILTER d._key == @key RETURN d";
            let mut rows = self.rows(aql, json!({"@c": collection, "key": key})).await;
            rows.pop().unwrap_or_default()
        }

        async fn get(&self, id: &str) -> Value {
            let (collection, key) = id.split_once('/').unwrap();
            self.row(collection, key).await
        }

        async fn state(&self, n: u32) -> String {
            let row = self.row("home_files", &key(n)).await;
            row["state"].as_str().unwrap_or("no row").into()
        }

        async fn states(&self, files: impl IntoIterator<Item = u32>, expected: &str) {
            for n in files {
                assert_eq!(self.state(n).await, expected, "file {n}");
            }
        }

        /// The rows of `collection` with this parent.
        async fn parts(&self, collection: &str, field: &str, of: &str) -> Vec<Value> {
            let aql = "FOR d IN @@c FILTER d[@field] == @of SORT d._key RETURN d";
            self.rows(aql, json!({"@c": collection, "field": field, "of": of}))
                .await
        }

        async fn edge(&self, n: u32) -> Value {
            self.row("home_reading_edges", &key(n)).await
        }

        /// How many import edges lead from one code file to another or into it.
        async fn imports(&self, from: &str, to: &str) -> usize {
            let aql = "FOR e IN codebase_imports_edges FILTER e._from == @from \
                         FILTER e._to == @to OR DOCUMENT(e._to).file_key == @key RETURN 1";
            let key = to.split_once('/').unwrap().1;
            self.rows(aql, json!({"from": from, "to": to, "key": key}))
                .await
                .len()
        }

        async fn dump(&self) -> HashMap<String, Vec<Value>> {
            let names = "FOR c IN COLLECTIONS() FILTER !STARTS_WITH(c.name, \"_\") RETURN c.name";
            let mut dump = HashMap::new();
            for name in self.rows(names, json!({})).await {
                let name = name.as_str().unwrap().to_owned();
                let aql = "FOR d IN @@c SORT d._key RETURN d";
                let rows = self.rows(aql, json!({"@c": name})).await;
                dump.insert(name, rows);
            }
            dump
        }

        /// How many texts with this word were embedded.
        fn embedded(&self, word: &str) -> usize {
            let texts = self.embedder.texts.lock().unwrap();
            texts.iter().filter(|text| text.contains(word)).count()
        }

        fn hold_on(&self, word: Option<&str>) {
            *self.embedder.hold_on.lock().unwrap() = word.map(String::from);
        }

        async fn held(&self) {
            tokio::time::timeout(WAIT, self.embedder.entered.notified())
                .await
                .expect("the read never came to the text that is held");
        }

        fn has_copy(&self, n: u32) -> bool {
            self.files.home().join(key(n)).exists()
        }
    }

    async fn with_home<F, Fut>(tag: &str, test: F)
    where
        F: FnOnce(Home) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        with_temp_db(tag, Fixtures::Empty, |pool| async move {
            test(Home::new(pool).await).await;
        })
        .await;
    }

    fn code(root: u32, place: &str) -> String {
        let names: Vec<String> = place.split('/').map(String::from).collect();
        code_id(&key(root), &names)
    }

    /// A picture of 3 by 2 pixels.
    fn picture() -> Vec<u8> {
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGPgEomCIAY4CwAaVALRmygVXwAAAABJRU5ErkJggg==";
        base64::engine::general_purpose::STANDARD.decode(png).unwrap()
    }

    const A: &[u8] = b"def quartz_a():\n    return 'quartz'\n";
    const B: &[u8] = b"from a import quartz_a\nfrom c import opal_c\n\n\ndef use():\n    return quartz_a() + opal_c()\n";
    const C: &[u8] = b"def opal_c():\n    return 'opal'\n";

    /// A project `app` (1) and a folder `Papers` (3), both chosen.
    async fn project_and_papers(home: &Home) {
        home.map(vec![
            folder(1, "root", "app", true),
            folder(3, "root", "Papers", false),
        ])
        .await;
        home.choose(&[&key(1), &key(3)], &[]).await;
    }

    #[tokio::test]
    async fn both_halves_link_back_to_the_map() {
        with_home("read_halves", |home| async move {
            project_and_papers(&home).await;
            let (app, papers) = (key(1), key(3));
            home.add(&[
                (10, &app, "a.py", A),
                (11, &app, "b.py", B),
                (12, &app, "Makefile", b"all:\n"),
                (20, &papers, "notes.md", b"A note about sapphire."),
                (21, &papers, "scan.png", &picture()),
            ])
            .await;
            let told = home.read().await;
            assert_eq!(told["documents"]["read"], 2, "{told}");
            assert_eq!(told["code"]["read"], 2, "{told}");
            home.states([10, 11, 20, 21], "current").await;
            assert_eq!(home.edge(12).await, Value::Null);

            let ends = [
                (10, code(1, "a.py")),
                (11, code(1, "b.py")),
                (20, document_id(&key(20))),
                (21, document_id(&key(21))),
            ];
            let aql = "FOR v IN 1..10 OUTBOUND 'home_folders/root' GRAPH 'home_map' RETURN v._id";
            let reached = home.rows(aql, json!({})).await;
            for (n, id) in &ends {
                let edge = home.edge(*n).await;
                assert_eq!(edge["_from"], format!("home_files/{}", key(*n)));
                assert_eq!(edge["_to"], *id);
                assert_ne!(home.get(id).await, Value::Null, "{id}");
                assert!(reached.contains(&json!(id)), "{id} in {reached:?}");
            }
            assert!(home.imports(&code(1, "b.py"), &code(1, "a.py")).await > 0);
            for row in home.parts("codebase_files", "ingest_root", &key(1)).await {
                assert!(row["home_file"].is_string(), "{row}");
            }
            assert_eq!(
                home.parts("codebase_files", "ingest_root", &key(1)).await.len(),
                2
            );
            // The tree of the read is gone or stays for the daemon, and holds no copy
            // of the bytes. A second read has nothing to do.
            let again = home.read().await;
            for half in ["documents", "code"] {
                assert_eq!(again[half]["read"], 0, "{again}");
            }
        })
        .await;
    }

    #[tokio::test]
    async fn a_moved_document_is_not_embedded_again() {
        with_home("read_moved_document", |home| async move {
            project_and_papers(&home).await;
            home.add(&[(20, &key(3), "a.md", b"A note about sapphire.")])
                .await;
            home.read().await;
            let sent = home.embedder.texts.lock().unwrap().len();
            assert!(sent > 0);
            home.map(vec![
                folder(4, "root", "Archive", false),
                moved(3, &key(4), "Old papers"),
                moved(20, &key(3), "renamed.md"),
            ])
            .await;
            home.read().await;
            assert_eq!(home.embedder.texts.lock().unwrap().len(), sent);
            home.states([20], "current").await;
            assert_eq!(home.edge(20).await["_to"], document_id(&key(20)));
        })
        .await;
    }

    #[tokio::test]
    async fn an_edited_file_is_drifted_and_then_current() {
        with_home("read_edited", |home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (10, &key(1), "a.py", A),
                (20, &key(3), "a.md", b"A note about quartz."),
            ])
            .await;
            home.read().await;
            let (text, source): (&[u8], &[u8]) =
                (b"A note about sapphire, now.", b"def opal():\n    return 'sapphire'\n");
            home.edit(20, text).await;
            home.edit(10, source).await;
            home.states([10, 20], "drifted").await;
            home.put(20, text).await;
            home.put(10, source).await;
            home.read().await;
            home.states([10, 20], "current").await;

            let code_key = code(1, "a.py").split_once('/').unwrap().1.to_owned();
            for (chunks, vectors, field, of) in [
                ("chunks", "embeddings", "parent_key", key(20)),
                ("codebase_chunks", "codebase_embeddings", "file_key", code_key),
            ] {
                let rows = home.parts(chunks, field, &of).await;
                assert!(!rows.is_empty(), "{chunks}");
                assert!(!json!(rows).to_string().contains("quartz"), "{rows:?}");
                assert_eq!(home.parts(vectors, field, &of).await.len(), rows.len());
            }
            let dump = home.dump().await;
            assert_eq!(dump["documents"].len(), 1);
            assert_eq!(dump["codebase_files"].len(), 1);
            assert_eq!(home.edge(20).await["hash"], sha(text));
        })
        .await;
    }

    #[tokio::test]
    async fn a_file_no_longer_chosen_keeps_its_reading() {
        with_home("read_unchosen", |home| async move {
            home.map(vec![folder(3, "root", "Papers", false)]).await;
            home.choose(&[&key(3)], &[]).await;
            home.add(&[(20, &key(3), "a.md", b"A note about sapphire.")])
                .await;
            home.read().await;
            let (document, edge) = (home.get(&document_id(&key(20))).await, home.edge(20).await);
            home.choose(&[], &[&key(3)]).await;
            assert!(home.has_copy(20));
            let told = home.read().await;
            assert_eq!(told["copies_removed"], 1, "{told}");
            assert!(!home.has_copy(20));
            home.states([20], "current").await;
            assert_eq!(home.get(&document_id(&key(20))).await, document);
            assert_eq!(home.edge(20).await, edge);
        })
        .await;
    }

    #[tokio::test]
    async fn a_killed_read_is_finished_by_the_next_one() {
        with_home("read_killed", |home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (20, &key(3), "a.md", b"A note about quartz."),
                (21, &key(3), "b.md", b"A note about sapphire."),
            ])
            .await;
            home.hold_on(Some("sapphire"));
            let mut child = home.child(None);
            home.held().await;
            tokio::time::timeout(WAIT, async {
                while home.state(20).await != "current" {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            })
            .await
            .expect("the first document was never recorded");
            child.kill().await.unwrap();
            home.states([21], "mapped").await;
            let edge = home.edge(21).await;
            assert_eq!(edge["hash"], Value::Null);
            assert_eq!(edge["trying"]["hash"], sha(b"A note about sapphire."));
            // As a daemon does that finds the job of one that was stopped.
            let job = edge["trying"]["job"].as_str().unwrap();
            hades_core::home::reading::ended_from_outside(&home.pool, job)
                .await
                .unwrap();

            home.hold_on(None);
            home.embedder.release.notify_one();
            let told = home.read().await;
            assert_eq!(told["documents"]["read"], 1, "{told}");
            home.states([20, 21], "current").await;
            assert_eq!(home.embedded("quartz"), 1);
        })
        .await;
    }

    /// The child died by itself while it was at one file. The next read names that file
    /// and goes on, and each one after it does the same until the file is asked for.
    #[tokio::test]
    async fn a_file_that_ends_a_read_is_named_and_the_others_are_read() {
        with_home("read_died_at", |home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (10, &key(1), "a.py", A),
                (11, &key(1), "b.py", b"def sapphire():\n    return 1\n"),
                (12, &key(1), "c.py", C),
                (20, &key(3), "a.md", b"A note about quartz."),
            ])
            .await;
            home.hold_on(Some("sapphire"));
            let mut child = home.child(None);
            home.held().await;
            child.kill().await.unwrap();
            home.hold_on(None);
            home.embedder.release.notify_one();
            for (outcome, read) in [("partial", 3), ("failed", 0)] {
                let told = home.end(home.child(None), outcome).await;
                let sum = |field: &str| {
                    let half = |half: &str| told[half][field].as_u64().unwrap();
                    half("documents") + half("code")
                };
                // `a.py` was stored before the read died, and only its record is new.
                assert_eq!(sum("read") + sum("unchanged"), read, "{told}");
                assert_eq!((sum("failed"), &told["left"]), (1, &json!(0)), "{told}");
                assert_eq!(told["failed"][0]["key"], key(11), "{told}");
                assert_eq!(told["failed"][0]["reason"], "stopped", "{told}");
                home.states([10, 12, 20], "current").await;
                home.states([11], "mapped").await;
            }
            let told = home.read_only(&[11]).await;
            assert_eq!(told["code"]["read"], 1, "{told}");
            home.states([11], "current").await;
            home.read().await;
        })
        .await;
    }

    /// A parser that runs over its stack ends the process, and with it each later read.
    #[tokio::test]
    async fn a_deeply_nested_file_is_stored_as_text() {
        with_home("read_nested", |home| async move {
            project_and_papers(&home).await;
            let deep = format!("fn f() {{ {}1{}; }}\n", "(".repeat(3_000), ")".repeat(3_000));
            home.add(&[(10, &key(1), "a.rs", deep.as_bytes()), (11, &key(1), "b.py", A)])
                .await;
            home.read().await;
            home.states([10, 11], "current").await;
            assert_eq!(home.get(&code(1, "a.rs")).await["analysis_tier"], "text");
        })
        .await;
    }

    #[tokio::test]
    async fn a_new_upload_during_a_read_leaves_the_file_drifted() {
        with_home("read_overtaken", |home| async move {
            project_and_papers(&home).await;
            let (old, new): (&[u8], &[u8]) = (b"A note about quartz.", b"All about sapphire.");
            home.add(&[(20, &key(3), "a.md", old)]).await;
            home.hold_on(Some("quartz"));
            let child = home.child(None);
            home.held().await;
            home.edit(20, new).await;
            home.put(20, new).await;
            home.hold_on(None);
            home.embedder.release.notify_one();
            let told = home.end(child, "completed").await;
            assert_eq!(told["drifted"], 1, "{told}");
            home.states([20], "drifted").await;
            assert_eq!(home.edge(20).await["hash"], sha(old));
            home.read().await;
            home.states([20], "current").await;
            assert_eq!(home.edge(20).await["hash"], sha(new));
        })
        .await;
    }

    #[tokio::test]
    async fn one_bad_file_leaves_the_rest_read_and_nothing_names_the_users_folder() {
        with_home("read_partial", |home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (10, &key(1), "a.py", A),
                (11, &key(1), "torn.py", b"x = '\xff\xfe'\n"),
                (20, &key(3), "a.md", b"A note about sapphire."),
                (21, &key(3), "damaged.md", b"This is unreadable."),
            ])
            .await;
            let told = home.end(home.child(None), "partial").await;
            home.states([10, 20], "current").await;
            home.states([11, 21], "mapped").await;
            assert_eq!(told["failed_total"], 2, "{told}");
            let mut failed: Vec<_> = told["failed"].as_array().unwrap().iter().collect();
            failed.sort_by_key(|one| one["key"].as_str());
            assert_eq!(failed[0]["key"], key(11), "{told}");
            assert_eq!(failed[0]["reason"], "not_utf8", "{told}");
            assert_eq!(failed[1]["key"], key(21), "{told}");
            assert_eq!(failed[1]["reason"], "extract", "{told}");
            // The same bytes wait no more. They are named again, and nothing is tried.
            let sent = home.embedder.texts.lock().unwrap().len();
            let again = home.end(home.child(None), "failed").await;
            assert_eq!(again["failed"].as_array().unwrap().len(), 2, "{again}");
            assert_eq!((&again["left"], &again["code"]["roots"]), (&json!(0), &json!(0)));
            assert_eq!(home.embedder.texts.lock().unwrap().len(), sent);

            let place = home.dir.path().to_str().unwrap();
            let told = told.to_string();
            assert!(!told.contains(place) && !told.contains("damaged"), "{told}");
            for (name, rows) in home.dump().await {
                assert!(!json!(rows).to_string().contains(place), "{name}: {rows:?}");
            }
        })
        .await;
    }

    #[tokio::test]
    async fn a_read_of_named_files_reads_those_alone() {
        with_home("read_named_alone", |home| async move {
            project_and_papers(&home).await;
            let papers = key(3);
            let texts: Vec<String> = (20..25).map(|n| format!("A note number{n}.")).collect();
            let names: Vec<String> = (20..25).map(|n| format!("{n}.md")).collect();
            let files: Vec<(u32, &str, &str, &[u8])> = (0..5)
                .map(|i| (20 + i as u32, &*papers, &*names[i], texts[i].as_bytes()))
                .collect();
            home.add(&files).await;
            let told = home.read_only(&[21, 23]).await;
            assert_eq!((&told["left"], &told["not_read"]), (&json!(0), &json!([])));
            home.states([21, 23], "current").await;
            for n in [20, 22, 24] {
                home.states([n], "mapped").await;
                assert_eq!(home.edge(n).await, Value::Null);
                assert_eq!(home.get(&document_id(&key(n))).await, Value::Null);
                assert_eq!(home.embedded(&format!("number{n}")), 0);
            }
            assert_eq!(home.dump().await["documents"].len(), 2);
            let told = home.read().await;
            assert_eq!(told["documents"]["read"], 3, "{told}");
            home.states(20..25, "current").await;
            assert_eq!(home.embedded("number21"), 1);
        })
        .await;
    }

    #[tokio::test]
    async fn a_read_of_named_files_deletes_no_copy() {
        with_home("read_named_copy", |home| async move {
            home.map(vec![
                folder(3, "root", "Papers", false),
                folder(4, "root", "Other", false),
            ])
            .await;
            home.choose(&[&key(3), &key(4)], &[]).await;
            home.add(&[
                (20, &key(3), "a.md", b"A note about quartz."),
                (21, &key(4), "b.md", b"A note about sapphire."),
            ])
            .await;
            home.choose(&[], &[&key(4)]).await;
            home.read_only(&[20]).await;
            assert!(home.has_copy(21));
            home.read().await;
            assert!(!home.has_copy(21) && home.has_copy(20));
        })
        .await;
    }

    #[tokio::test]
    async fn a_named_code_file_reads_no_file_of_its_project() {
        with_home("read_named_code", |home| async move {
            project_and_papers(&home).await;
            let app = key(1);
            home.add(&[(10, &app, "a.py", A)]).await;
            home.read().await;
            home.add(&[(11, &app, "b.py", B), (12, &app, "c.py", C)]).await;
            let [a, b, c] = ["a.py", "b.py", "c.py"].map(|name| code(1, name));
            let of_a = a.split_once('/').unwrap().1.to_owned();
            let stored = async || {
                let mut rows = vec![home.get(&a).await];
                for part in ["codebase_symbols", "codebase_chunks", "codebase_embeddings"] {
                    rows.extend(home.parts(part, "file_key", &of_a).await);
                }
                rows
            };
            let before = stored().await;
            home.read_only(&[11]).await;
            assert_eq!(stored().await, before);
            assert_eq!(home.get(&c).await, Value::Null);
            home.states([12], "mapped").await;
            assert!(home.imports(&b, &a).await > 0);
            assert_eq!(home.imports(&b, &c).await, 0);
            home.read().await;
            assert!(home.imports(&b, &c).await > 0);
            assert_eq!(stored().await, before);
        })
        .await;
    }

    #[tokio::test]
    async fn a_read_without_an_embedder_changes_nothing() {
        with_home("read_no_embedder", |mut home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (10, &key(1), "a.py", A),
                (20, &key(3), "a.md", b"A note about quartz."),
            ])
            .await;
            let absent = home.dir.path().join("absent.sock");
            home.config.embedding.service.socket = absent.to_str().unwrap().into();
            let before = home.dump().await;
            let told = home.end(home.child(None), "failed").await;
            assert_eq!(
                told["error"],
                "the embedding service is away, or did not answer as expected"
            );
            assert_eq!(home.dump().await, before);
        })
        .await;
    }

    #[tokio::test]
    async fn a_code_file_moved_in_its_project_has_one_row() {
        with_home("read_moved_code", |home| async move {
            project_and_papers(&home).await;
            home.add(&[(10, &key(1), "a.py", A)]).await;
            home.read().await;
            let (old, new) = (code(1, "a.py"), code(1, "src/a.py"));
            assert_ne!(home.get(&old).await, Value::Null);
            home.map(vec![
                folder(2, &key(1), "src", false),
                moved(10, &key(2), "a.py"),
            ])
            .await;
            let told = home.read().await;
            assert_eq!(told["kept_for_links"], 0, "{told}");
            home.states([10], "current").await;
            assert_eq!(home.get(&old).await, Value::Null);
            assert_eq!(home.edge(10).await["_to"], new);
            let new_key = new.split_once('/').unwrap().1;
            let dump = home.dump().await;
            assert_eq!(dump["codebase_files"].len(), 1);
            for part in ["codebase_symbols", "codebase_chunks", "codebase_embeddings"] {
                assert!(!dump[part].is_empty(), "{part}");
                assert!(dump[part].iter().all(|row| row["file_key"] == new_key));
            }
        })
        .await;
    }

    #[tokio::test]
    async fn an_old_code_row_with_links_stays_after_a_move() {
        with_home("read_moved_linked", |home| async move {
            project_and_papers(&home).await;
            home.add(&[(10, &key(1), "a.py", A)]).await;
            home.read().await;
            let old = code(1, "a.py");
            hades_core::db::crud::create_collection(&home.pool, "cites", Some(3))
                .await
                .unwrap();
            let link = json!({"_from": "codebase_files/x", "_to": old});
            hades_core::db::crud::insert_document(&home.pool, "cites", &link)
                .await
                .unwrap();
            home.map(vec![
                folder(2, &key(1), "src", false),
                moved(10, &key(2), "a.py"),
            ])
            .await;
            let told = home.read().await;
            assert_eq!(told["kept_for_links"], 1, "{told}");
            assert_ne!(home.get(&old).await, Value::Null);
            let edge = home.edge(10).await;
            assert_eq!(edge["_to"], code(1, "src/a.py"));
            assert_eq!(edge["old"], json!([old]));
        })
        .await;
    }

    /// No build, no language server and no version control runs on what a user sent.
    #[tokio::test]
    async fn a_home_read_starts_no_program() {
        with_home("read_programs", |mut home| async move {
            let bin = home.dir.path().join("bin");
            let marker = home.dir.path().join("started");
            std::fs::create_dir(&bin).unwrap();
            for name in ["git", "cargo", "rust-analyzer", "rustc", "gopls", "go"] {
                let script = bin.join(name);
                std::fs::write(&script, format!("#!/bin/sh\n: > '{}'\n", marker.display())).unwrap();
                std::fs::set_permissions(
                    &script,
                    std::os::unix::fs::PermissionsExt::from_mode(0o700),
                )
                .unwrap();
            }
            // The scripts do what this test relies on.
            assert!(std::process::Command::new(bin.join("git")).status().unwrap().success());
            std::fs::remove_file(&marker).unwrap();
            home.path = Some(bin);

            project_and_papers(&home).await;
            let app = key(1);
            home.map(vec![
                folder(2, &app, "src", false),
                folder(5, &app, ".cargo", false),
            ])
            .await;
            home.add(&[
                (10, &app, "Cargo.toml", b"[package]\nname = \"app\"\nversion = \"0.1.0\"\n"),
                (11, &app, "build.rs", b"fn main() {}\n"),
                (12, &key(2), "lib.rs", b"pub fn quartz() -> u32 {\n    7\n}\n"),
                (13, &key(5), "config.toml", b"[build]\nrustc-wrapper = \"rustc\"\n"),
                (14, &app, "go.mod", b"module app\n"),
                (15, &app, "main.go", b"package main\n\nfunc main() {}\n"),
            ])
            .await;
            let told = home.read().await;
            assert_eq!(told["analyzers"], "in_process", "{told}");
            home.states([11, 12, 15], "current").await;
            assert!(!marker.exists());
        })
        .await;
    }

    #[tokio::test]
    async fn an_ignore_file_drops_no_chosen_file() {
        with_home("read_ignored", |home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (10, &key(1), "a.py", A),
                (11, &key(1), ".gitignore", b"*.py\n"),
                (12, &key(1), ".ignore", b"*\n"),
            ])
            .await;
            home.read().await;
            home.states([10], "current").await;
        })
        .await;
    }

    /// What the pipelines really store goes when the settings make it private.
    #[tokio::test]
    async fn what_a_read_stored_is_taken_back_whole() {
        with_home("read_taken_back", |home| async move {
            project_and_papers(&home).await;
            home.add(&[
                (10, &key(1), "a.py", A),
                (11, &key(1), "b.py", B),
                (20, &key(3), "a.md", b"A note about sapphire."),
            ])
            .await;
            home.read().await;
            let gone = |n| json!({"op": "gone", "key": key(n), "reason": "private"});
            let reply = home.map([10, 11, 1, 20, 3].map(gone).to_vec()).await;
            assert_eq!(
                reply["withheld"],
                json!({"rows": 5, "readings": 3, "links_cut": 0})
            );
            assert!(reply.get("readings_left").is_none(), "{reply}");
            assert!(reply.get("copies_left").is_none(), "{reply}");
            for n in [10, 11, 20] {
                assert!(!home.has_copy(n), "{n}");
            }
            for (name, rows) in home.dump().await {
                match name.as_str() {
                    // The mapped folder itself, and the schema.
                    "home_folders" => assert_eq!(rows.len(), 1, "{rows:?}"),
                    "home_choices" | "hades_schema" => {}
                    _ => assert!(rows.is_empty(), "{name}: {rows:?}"),
                }
            }
        })
        .await;
    }

    /// Every row of a user's database, and every file of the user's folder with its
    /// size.
    pub(super) async fn all_of(pool: &ArangoPool, folder: &Path) -> (Value, Vec<String>) {
        let ask = async |aql: &str, bind: Value| {
            query::query(pool, aql, Some(&bind), Some(10_000), false, ExecutionTarget::Reader)
                .await
                .unwrap()
                .results
        };
        let names = "FOR c IN COLLECTIONS() FILTER !STARTS_WITH(c.name, \"_\") \
                     SORT c.name RETURN c.name";
        let mut rows = serde_json::Map::new();
        for name in ask(names, json!({})).await {
            let all = ask("FOR d IN @@c SORT d._key RETURN d", json!({"@c": name})).await;
            rows.insert(name.as_str().unwrap().into(), json!(all));
        }
        let mut files = Vec::new();
        let mut folders = vec![folder.to_owned()];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).into_iter().flatten() {
                let entry = entry.unwrap();
                let meta = entry.metadata().unwrap();
                files.push(format!("{} {}", entry.path().display(), meta.len()));
                if meta.is_dir() {
                    folders.push(entry.path());
                }
            }
        }
        files.sort();
        (Value::Object(rows), files)
    }

    /// The check of g13 step 3, with logins on: a user has its chosen files read, a
    /// renamed folder costs nothing, and only that user's own login starts a read or a
    /// forget. Only `--accounts` runs it.
    #[tokio::test]
    async fn account_wall_home_read() {
        const WORK: u32 = 1;
        const APP: u32 = 2;
        let files: [(u32, u32, &str, Vec<u8>); 4] = [
            (10, APP, "a.py", A.to_vec()),
            (11, APP, "b.py", B.to_vec()),
            (20, WORK, "notes.md", b"A note about sapphire.".to_vec()),
            (21, WORK, "scan.png", picture()),
        ];
        with_temp_accounts("homeread", |fx| async move {
            let embedder = Embedder::for_task("pictures").await;
            let extractor = stand_in_extractor(&embedder);
            let tree = tempfile::tempdir().unwrap();
            let dir = tempfile::tempdir().unwrap();
            let mode = std::os::unix::fs::PermissionsExt::from_mode(0o700);
            std::fs::set_permissions(dir.path(), mode).unwrap();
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
            let folders = [&fx.a, &fx.b].map(|account| dir.path().join(&account.database));
            let extra = [
                "--mcp-user-files-dir",
                dir.path().to_str().unwrap(),
                "--mcp-user-files-reserve-mib",
                "0",
            ];
            let wall = start_wall_daemon(&fx, "provision", &embedder, tree.path(), &extra).await;
            let alpha = PrivateMcp::connect_as(wall.address, ALPHA_TOKEN).await;
            let beta = PrivateMcp::connect_as(wall.address, BETA_TOKEN).await;
            let agent = PrivateMcp::connect_as(wall.address, AGENT_TOKEN).await;
            let mut seen = Vec::new();
            async fn done(
                mcp: &PrivateMcp,
                seen: &mut Vec<String>,
                tool: &str,
                args: Value,
            ) -> Value {
                let answer = tool_envelope(&call_seen(mcp, seen, tool, args).await);
                assert_eq!(answer["success"], true, "{tool}: {answer}");
                answer["data"].clone()
            }
            /// The keys of the best hits, and the place of the first.
            async fn hits(
                mcp: &PrivateMcp,
                seen: &mut Vec<String>,
                word: &str,
                profile: &str,
            ) -> (Vec<String>, String) {
                let args = json!({"text": word, "collection": profile, "limit": 1});
                let found = done(mcp, seen, "db_query", args).await;
                let results = found["results"].as_array().unwrap();
                let keys = results.iter().map(|hit| hit["parent_key"].to_string());
                let place = &found["results"][0]["source_rel"];
                (keys.collect(), place.as_str().unwrap_or("none").into())
            }

            // 1. Alpha maps a project and two files, chooses and uploads them.
            let mut ops = vec![
                folder(WORK, "root", "Work", false),
                folder(APP, &key(WORK), "app", true),
            ];
            ops.extend(files.iter().map(|(n, parent, name, bytes)| {
                json!({"op": "add", "key": key(*n), "parent": key(*parent), "name": name,
                    "node": file_node(*n, bytes, 1)})
            }));
            let map = json!({"revision": 0, "ops": ops});
            done(&alpha, &mut seen, "home_apply", map.clone()).await;
            let choice = json!({"set": [{"node": key(WORK), "rule": "include"}]});
            done(&alpha, &mut seen, "home_choose", choice.clone()).await;
            for (n, _, _, bytes) in &files {
                let put = json!({"key": key(*n), "sha256": sha(bytes), "size": bytes.len(),
                    "mtime": file_node(*n, bytes, 1)["mtime"],
                    "data": base64::engine::general_purpose::STANDARD.encode(bytes)});
                let put = done(&alpha, &mut seen, "home_put", put).await;
                assert_eq!(put["held"], true, "{put}");
            }
            let counted = done(&alpha, &mut seen, "home_ingest", json!({"dry_run": true})).await;
            let counts = &counted["counts"];
            assert_eq!(counts["chosen"], 4, "{counted}");
            assert_eq!(counts["documents"], 2, "{counted}");
            assert_eq!(counts["code_files"], 2, "{counted}");

            // 2. It has them read, and each file leads to its reading.
            let started = done(&alpha, &mut seen, "home_ingest", json!({})).await;
            let ended = ended_job(&alpha, &mut seen, started["job_id"].as_str().unwrap()).await;
            assert_eq!(ended["data"]["status"], "completed", "{ended}");
            for (n, _, _, _) in &files {
                let edge = hades_core::db::crud::get_document(
                    &pools[0],
                    "home_reading_edges",
                    &key(*n),
                )
                .await
                .unwrap();
                let half = if *n < 20 { "codebase_files/" } else { "documents/" };
                assert!(edge["_to"].as_str().unwrap().starts_with(half), "{edge}");
            }
            let listed = done(&alpha, &mut seen, "home_list", json!({"kind": "file"})).await;
            let rows = listed["rows"].as_array().unwrap();
            assert_eq!(rows.len(), 4, "{listed}");
            assert!(rows.iter().all(|row| row["state"] == "current"), "{listed}");

            // 3. Both halves are found, and the picture opens.
            let figure = json!({"figure_key": format!("{}_fig_0", key(21))});
            let note = hits(&alpha, &mut seen, "sapphire", "default").await;
            assert_eq!(note, (vec![json!(key(20)).to_string()], "Work/notes.md".into()));
            let code = hits(&alpha, &mut seen, "quartz", "codebase").await;
            assert_eq!(code.0.len(), 1);
            assert!(code.1.starts_with("Work/app/"), "{code:?}");
            let picture = call_seen(&alpha, &mut seen, "db_figure", figure.clone()).await;
            assert_eq!(picture["content"][1]["type"], "image", "{picture}");

            // 4. A renamed folder changes the places and nothing else.
            let renamed = json!({"revision": 1, "ops": [moved(WORK, "root", "Archive")]});
            done(&alpha, &mut seen, "home_apply", renamed).await;
            let again = hits(&alpha, &mut seen, "sapphire", "default").await;
            assert_eq!(again, (note.0.clone(), "Archive/notes.md".into()));
            let again = hits(&alpha, &mut seen, "quartz", "codebase").await;
            assert_eq!(again, (code.0.clone(), code.1.replace("Work", "Archive")));
            let same = call_seen(&alpha, &mut seen, "db_figure", figure.clone()).await;
            assert_eq!(same["content"][1], picture["content"][1]);

            // 5. A second read has nothing to do.
            let sent = embedder.texts.lock().unwrap().len();
            let started = done(&alpha, &mut seen, "home_ingest", json!({})).await;
            let ended = ended_job(&alpha, &mut seen, started["job_id"].as_str().unwrap()).await;
            assert_eq!(ended["data"]["status"], "completed", "{ended}");
            assert_eq!(embedder.texts.lock().unwrap().len(), sent);
            assert!(ended.to_string().contains("\"read\":0"), "{ended}");

            // 6. Alpha's agent starts none of it, a dry run neither, and changes
            // nothing. It searches and sees as before.
            let before = all_of(&pools[0], &folders[0]).await;
            let bytes = &files[0].3;
            for (tool, args) in [
                ("home_ingest", json!({})),
                ("home_ingest", json!({"dry_run": true})),
                ("home_ingest", json!({"files": [key(10)]})),
                ("home_forget", json!({})),
                ("home_forget", json!({"dry_run": true})),
                ("home_choose", json!({"remove": [{"node": key(WORK)}]})),
                (
                    "home_put",
                    json!({"key": key(10), "sha256": sha(bytes), "size": bytes.len(),
                        "mtime": file_node(10, bytes, 1)["mtime"]}),
                ),
            ] {
                let answer = tool_envelope(&call_seen(&agent, &mut seen, tool, args).await);
                assert_eq!(answer["success"], false, "{tool}: {answer}");
                assert_eq!(answer["error_code"], "ACCESS_DENIED", "{tool}: {answer}");
                assert_eq!(
                    answer["error"],
                    "Agent session cannot invoke Provisioning-tier command on this endpoint"
                );
            }
            assert!(all_of(&pools[0], &folders[0]).await == before);
            let found = hits(&agent, &mut seen, "sapphire", "default").await;
            assert_eq!(found.0, note.0);
            let seen_too = call_seen(&agent, &mut seen, "db_figure", figure.clone()).await;
            assert_eq!(seen_too["content"][1], picture["content"][1]);

            // 7. A key of another user's map is not mapped, as one that nobody has.
            let before = (
                all_of(&pools[0], &folders[0]).await,
                all_of(&pools[1], &folders[1]).await,
            );
            for n in [10, 99] {
                let named = json!({"files": [key(n)]});
                let answer = done(&beta, &mut seen, "home_ingest", named).await;
                assert_eq!(answer["status"], "nothing_to_read", "{answer}");
                assert_eq!(answer["job_id"], Value::Null, "{answer}");
                assert_eq!(
                    answer["not_read"],
                    json!([{"key": key(n), "reason": "not_mapped"}])
                );
            }
            let none = done(&beta, &mut seen, "home_forget", json!({"dry_run": true})).await;
            assert_eq!(none["readings"], json!([]), "{none}");
            let none = tool_envelope(&call_seen(&beta, &mut seen, "db_figure", figure.clone()).await);
            assert_eq!(none["error_code"], "NOT_FOUND", "{none}");
            let after = (
                all_of(&pools[0], &folders[0]).await,
                all_of(&pools[1], &folders[1]).await,
            );
            assert!(after == before);

            // 8. A choice taken back takes the copies and leaves what was read.
            let back = json!({"remove": [{"node": key(WORK)}]});
            done(&alpha, &mut seen, "home_choose", back).await;
            let started = done(&alpha, &mut seen, "home_ingest", json!({})).await;
            let ended = ended_job(&alpha, &mut seen, started["job_id"].as_str().unwrap()).await;
            assert_eq!(ended["data"]["status"], "completed", "{ended}");
            let copies = std::fs::read_dir(folders[0].join("home")).unwrap().count();
            assert_eq!(copies, 0);
            assert_eq!(hits(&alpha, &mut seen, "sapphire", "default").await.0, note.0);
            assert_eq!(hits(&alpha, &mut seen, "quartz", "codebase").await.0, code.0);
            let gone = tool_envelope(&call_seen(&alpha, &mut seen, "db_figure", figure).await);
            assert_eq!(gone["error_code"], "FIGURE_REFUSED", "{gone}");
            let text = gone["error"].as_str().unwrap();
            assert!(text.contains("because no choice covers its file"), "{text}");

            // 9. Then alpha forgets it, looking first.
            let look = done(&alpha, &mut seen, "home_forget", json!({"dry_run": true})).await;
            assert_eq!(look["readings"].as_array().unwrap().len(), 4, "{look}");
            assert_eq!(look["removed"], 0, "{look}");
            let took = done(&alpha, &mut seen, "home_forget", json!({})).await;
            assert_eq!(took["removed"], 4, "{took}");
            for (word, profile) in [("sapphire", "default"), ("quartz", "codebase")] {
                let left = hits(&alpha, &mut seen, word, profile).await;
                assert!(left.0.is_empty(), "{left:?}");
            }

            // 10. No secret, and no place of the backend, got out.
            assert_wall_kept_its_secrets(&fx, &wall.log, &seen);
            let (rows, _) = all_of(&pools[0], &folders[0]).await;
            let log = std::fs::read_to_string(&wall.log).unwrap();
            for place in [dir.path().to_owned(), dir.path().canonicalize().unwrap()] {
                let place = place.to_str().unwrap();
                assert!(!seen.iter().any(|answer| answer.contains(place)));
                assert!(!rows.to_string().contains(place));
                // The start names the folder once, for the operator.
                let told = log.lines().filter(|line| line.contains(place));
                let told: Vec<&str> = told.filter(|line| line.contains("request{")).collect();
                assert!(told.is_empty(), "{told:?}");
            }
            for secret in [&fx.a.password, &fx.b.password] {
                assert!(!rows.to_string().contains(secret.as_str()));
            }
            extractor.abort();
        })
        .await;
    }
}
