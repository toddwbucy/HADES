mod document_key_outcomes {
    use super::*;
    use hades_core::db::crud;
    use hades_core::db::query::{ExecutionTarget, query};
    use hades_proto::extraction::extraction_service_server::{
        ExtractionService, ExtractionServiceServer,
    };
    use hades_proto::extraction::{
        CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo, RenderRegionRequest,
        RenderRegionResponse,
    };

    /// Returns the file's own text, so a search can tell the documents apart.
    struct Extractor;
    #[tonic::async_trait]
    impl ExtractionService for Extractor {
        async fn extract(
            &self,
            request: tonic::Request<ExtractRequest>,
        ) -> Result<tonic::Response<ExtractResponse>, tonic::Status> {
            let full_text = std::fs::read_to_string(&request.get_ref().file_path)
                .map_err(|e| tonic::Status::not_found(e.to_string()))?;
            Ok(tonic::Response::new(ExtractResponse {
                full_text,
                ..Default::default()
            }))
        }
        async fn render_region(
            &self,
            _: tonic::Request<RenderRegionRequest>,
        ) -> Result<tonic::Response<RenderRegionResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("render_region"))
        }
        async fn capabilities(
            &self,
            _: tonic::Request<CapabilitiesRequest>,
        ) -> Result<tonic::Response<ExtractorInfo>, tonic::Status> {
            Ok(tonic::Response::new(ExtractorInfo::default()))
        }
    }

    struct Peer(JoinHandle<()>);
    impl Drop for Peer {
        fn drop(&mut self) {
            self.0.abort();
        }
    }

    async fn rows(pool: &ArangoPool, aql: &str) -> Vec<Value> {
        query(pool, aql, None, None, false, ExecutionTarget::Reader)
            .await
            .unwrap()
            .results
    }

    /// Every stored row's id and revision. A revision changes on any write, so
    /// equal snapshots mean nothing was written and no key moved.
    async fn revisions(pool: &ArangoPool) -> Vec<Value> {
        let mut all = Vec::new();
        for collection in ["documents", "chunks", "embeddings"] {
            let aql = format!("FOR d IN {collection} SORT d._key RETURN [d._id, d._rev]");
            let found = rows(pool, &aql).await;
            assert!(!found.is_empty(), "{collection} is empty");
            all.extend(found);
        }
        all
    }

    /// s38: a name that is no legal document key is ingested, found by search,
    /// and keyed the same on the next run, beside names whose keys must not move.
    #[tokio::test]
    async fn any_file_name_is_ingested_found_and_keyed_the_same_twice() {
        with_temp_db("document_keys", Fixtures::Empty, |pool| async move {
            let services = tempfile::tempdir().unwrap();
            let tree = tempfile::tempdir().unwrap();
            std::fs::create_dir(tree.path().join("notes")).unwrap();
            // Keys are written out, so a change of the rule fails here.
            let files = [
                (
                    "notes/My File.md",
                    "quartz veins",
                    "notes_My_File__e14e14e6ded5a649",
                ),
                (
                    "M\u{fc}nchen & co.md",
                    "sapphire mine",
                    "M_nchen___co__b3a2cb44ee3a84ef",
                ),
                ("notes/plain.md", "ordinary words", "notes_plain"),
                // One version suffix is stripped, by the rule as it always was.
                // The pipeline used to strip the next one too, and store `ip`.
                ("ipv6v2.md", "network words", "ipv6"),
            ];
            for (name, text, _) in files {
                std::fs::write(tree.path().join(name), text).unwrap();
            }

            let socket = services.path().join("extract.sock");
            let listener = tokio::net::UnixListener::bind(&socket).unwrap();
            let incoming = futures::stream::unfold(listener, |listener| async {
                let next = listener.accept().await.map(|(stream, _)| stream);
                Some((next, listener))
            });
            let _peer = Peer(tokio::spawn(async move {
                tonic::transport::Server::builder()
                    .add_service(ExtractionServiceServer::new(Extractor))
                    .serve_with_incoming(incoming)
                    .await
                    .unwrap();
            }));
            let passages = Embedder::for_task("retrieval.passage").await;
            let run = async |args: &[&str]| -> Value {
                let output = cli_command(&pool, &passages, args)
                    .env("HADES_EXTRACTOR_SOCKET", &socket)
                    .current_dir(services.path())
                    .output()
                    .await
                    .unwrap();
                assert!(output.status.success(), "{args:?}: {output:?}");
                let report: Value = serde_json::from_slice(&output.stdout).unwrap();
                assert_eq!(report["success"], true, "{report}");
                report["data"].clone()
            };
            let root = tree.path().to_str().unwrap();

            // First run: all four stored, each under its expected key.
            let first = run(&["ingest", root]).await;
            assert_eq!(first["documents"]["failed"], 0, "{first}");
            assert_eq!(first["documents"]["skipped"], 0, "{first}");
            let mut expected: Vec<&str> = files.iter().map(|(_, _, key)| *key).collect();
            expected.sort_unstable();
            let stored = rows(&pool, "FOR d IN documents RETURN d._key").await;
            let mut stored: Vec<&str> = stored.iter().map(|k| k.as_str().unwrap()).collect();
            stored.sort_unstable();
            assert_eq!(stored, expected);
            for (name, text, key) in files {
                let document = crud::get_document(&pool, "documents", key).await.unwrap();
                assert_eq!(document["source_rel"], name, "{document}");
                assert!(document["content_hash"].is_string(), "{document}");
                let chunk = format!("{key}_chunk_0");
                let row = crud::get_document(&pool, "chunks", &chunk).await.unwrap();
                assert_eq!(row["parent_key"], key, "{row}");
                assert_eq!(row["text"], text, "{row}");
                let vector = format!("{chunk}_emb");
                let row = crud::get_document(&pool, "embeddings", &vector)
                    .await
                    .unwrap();
                assert_eq!(row["parent_key"], key, "{row}");
            }

            // Found by search. The query adapter differs from the passage one.
            let queries = Embedder::for_task("retrieval.query").await;
            for (term, key) in [("quartz", files[0].2), ("sapphire", files[1].2)] {
                let found = cli(
                    &pool,
                    &queries,
                    &["db", "query", term, "--collection", "default", "--limit", "5"],
                    true,
                )
                .await;
                let hit = &found["results"][0];
                assert_eq!(hit["parent_key"], key, "{found}");
                assert!(hit["text"].as_str().unwrap().contains(term), "{found}");
            }

            // Second run over the same tree: all skipped, nothing written.
            let before = revisions(&pool).await;
            let second = run(&["ingest", root]).await;
            assert_eq!(second["documents"]["failed"], 0, "{second}");
            assert_eq!(second["documents"]["skipped"], files.len(), "{second}");
            assert_eq!(revisions(&pool).await, before);

            // One file named with its root reaches the same document.
            let file = tree.path().join(files[0].0);
            let named = run(&["ingest", file.to_str().unwrap(), "--root", root]).await;
            assert_eq!(named["skipped"], 1, "{named}");
            assert_eq!(revisions(&pool).await, before);

            // An edited file is replaced in place, not stored beside itself.
            std::fs::write(&file, "quartz veins, revised").unwrap();
            let third = run(&["ingest", root]).await;
            assert_eq!(third["documents"]["skipped"], files.len() - 1, "{third}");
            let count = rows(&pool, "RETURN LENGTH(documents)").await;
            assert_eq!(count, vec![json!(files.len())]);
            let chunk = format!("{}_chunk_0", files[0].2);
            let row = crud::get_document(&pool, "chunks", &chunk).await.unwrap();
            assert_eq!(row["text"], "quartz veins, revised", "{row}");
        })
        .await;
    }
}
