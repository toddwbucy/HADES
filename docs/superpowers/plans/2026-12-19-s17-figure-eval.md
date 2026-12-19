# s17 Scored Figure Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score figure retrieval over MCP: figure questions are scored on `db_query`'s `figures` list, q20 (the lake photo) becomes scored, and the check passes only when every figure question finds its figure in the top 3, the text questions still score 18 of 19, and a Sonnet session names the figure it used.

**Architecture:** `scripts/check_retrieval_eval.py` gains a second answer key per question, `expected_figures`, scored on the `figures` list of the same `db_query` calls it already makes. A new question file, `docs/evaluation/s17-questions.json`, carries the s14 text questions unchanged plus nine figure questions. The s14 file stays as the record of the s14 run. Task 3 runs the scorer and a locked-down Sonnet session against a fresh database on VM 180 and records both as evidence.

**Tech Stack:** Python 3 standard library (`unittest`), the existing MCP client in `scripts/check_mcp_workflow.py`, Claude Code headless mode (`claude -p`).

**Spec:** `docs/superpowers/specs/2026-12-18-g6-figures-design.md`, section "Checks", s17. Search behavior is section 7, `db_figure` is section 8.

## Global Constraints

- Pass (spec): "every figure question finds its figure in the top 3 figures, and the text questions still score 18 of 19."
- "A Sonnet session over MCP answers the figure questions and names the figure it used."
- Figures are ranked by image vector alone. Hybrid re-scores passages only (spec section 7). `figure_limit` defaults to 3, maximum 10.
- Anti-goal: "Any drop in the s14 text scores." The s14 text questions and their answer key are copied unchanged.
- The embedder card is the 16 GB RTX 2000 Ada (VM 180, cuda index 0). Card peak stays under 16,380 MiB. Never touch any other GPU.
- MCP tokens are never printed, logged or committed. Read the token with `sudo cat /etc/hades/mcp-token` into a file descriptor.
- Evidence files carry no box paths or addresses: no `thinkpad`, `olympus`, `192.168`, `/home`, `/dbpool`, `/bulk-store`, `/srv/`.
- Reports and evidence text are ASCII only, with no em-dashes and no semicolons.
- The check runs against a fresh database created for it (`mcp_s17_check`), never a database anyone else queries.

## Decisions taken in this plan

- **The figure key is document plus page, not figure index.** An expected figure is `{"doc": parent_key}` (any figure of that document, used for whole image files) or `{"doc": parent_key, "page_no": n}` (any figure on that page). Figure keys carry the extractor's picture order, which a docling.rs update could shift. The two panels on page 4 of 2607.08716 are parts (a) and (b) of the paper's Figure 1, so page granularity accepts the right figure.
- **The same picture stored twice counts either way.** Three corpus image files are copies of PDF figures: `chart-tapered-p9` (Tapered Figure 4), `diagram-agent` (2607.08716 Figure 1a), `page-render-tapered-p2` (the whole of Tapered page 2). Their questions list both sources.
- **Questions describe what the picture shows.** Figure ranking reads no caption, so each question names visible content. The questions were written from the pictures before any figure query was run on them. A miss is reported as a finding. It is not fixed by rewording the question.
- **The figure pass reads plain mode.** Figures rank the same in every mode. All three modes are recorded, and a difference between them is itself a finding.
- **The text bar inside the script stays at s14's 15 of 19.** The s17 acceptance of 18 of 19 is checked in Task 3 from the recorded run.

## Review Focus

1. A whole-image figure has no `page_no`. An expected `{"doc", "page_no"}` must not match it, and an expected `{"doc"}` must match a figure on any page. Pinned in Task 1 (`test_page_must_match_when_the_key_names_one`).
2. A server or database that returns no `figures` list, or `figures: []` with `figures_state: "unsupported_profile"`, must make every figure question a miss, not crash the run or skip the question. Pinned in Task 1 (`test_a_response_without_figures_scores_every_figure_question_as_a_miss`).
3. A malformed figure entry (not an object, no `parent_key`) is skipped, never counted. Pinned in Task 1 (`test_malformed_figures_are_skipped_not_counted`).
4. `page_no: true` is an `int` in Python and must be refused by the loader, along with zero and negative pages. Pinned in Task 1 (`test_a_figure_key_with_a_bad_page_is_refused`).
5. One figure question that misses must fail the run even when the text bar passes. Pinned in Task 1 (`test_one_figure_miss_fails_the_run`).

---

### Task 1: The scorer reads the figures list

**Files:**
- Modify: `scripts/check_retrieval_eval.py`
- Test: `scripts/tests/test_retrieval_eval.py`

**Interfaces:**
- Produces:
  - `FIGURE_TOP = 3`, a module constant.
  - `rank_of_figure(figures: list, expected: list[dict]) -> int | None`: the 1-based rank of the first figure whose `parent_key` equals an expected `doc` and whose `page_no` equals the expected `page_no` when one is given. Non-dict entries are skipped. Ranks run over the list as returned.
  - `query(client, database, text, hybrid) -> (hits: list, hybrid_applied, figures: list)`: sends `'figure_limit': FIGURE_TOP` with the existing params. `figures` is `[]` when the response has none or it is not a list.
  - `summarize_figures(ranks: list) -> {'scored', 'hit_at_1', 'hit_at_3', 'mrr'}`.
  - `passes(report: dict, bar=PASS_AT_FIVE) -> bool`: true when `report['plain']['summary']['hit_at_5'] >= bar` and every scored figure question in `report['plain']['questions']` has a `figure_rank` of at most `FIGURE_TOP`. `main` calls it with the report.
  - In `score()`, each per-mode question row gains `figure_rank` (None when it has no figure key) and `top_figures`, a list of `{'figure_key', 'doc', 'page_no', 'score'}`. Each mode gains `figure_summary`, built from the scored rows that have `expected_figures`. The text `summary` counts only scored rows that have a nonempty `expected`.
- `load_questions` accepts an optional `expected_figures` list.
  - Each item needs a nonempty string `doc`. `page_no` is optional and must be an `int` above 0 that is not a `bool`.
  - A scored question needs a nonempty `expected` or a nonempty `expected_figures`. Existing questions with only `expected` load as before.
  - The error message for a bad figure item names the question id.

- [ ] **Step 1: Write the failing tests** in `scripts/tests/test_retrieval_eval.py`.
  - New `class RankOfFigure`:
    - `test_first_matching_figure_gives_its_rank`: figures `[{'parent_key':'a','page_no':2}, {'parent_key':'paper','page_no':4}]`, expected `[{'doc':'paper','page_no':4}]` gives `2`.
    - `test_page_must_match_when_the_key_names_one`:
      - `[{'parent_key':'paper','page_no':3}]` against `{'doc':'paper','page_no':4}` gives `None`.
      - `[{'parent_key':'photo'}]` against `{'doc':'photo','page_no':1}` gives `None`.
      - `[{'parent_key':'paper','page_no':9}]` against `{'doc':'paper'}` gives `1`.
    - `test_any_listed_source_counts`: expected `[{'doc':'chart'}, {'doc':'paper','page_no':9}]` matches either one.
    - `test_malformed_figures_are_skipped_not_counted`: `['x', {'page_no':4}, {'parent_key':'paper','page_no':4}]` gives `3`.
  - In `class LoadQuestions`:
    - `test_a_figure_only_question_loads`: `expected: []` with `expected_figures: [{'doc':'photo'}]`, scored.
    - `test_a_scored_question_needs_some_key`: both empty is refused.
    - `test_a_figure_key_with_a_bad_page_is_refused`: `page_no` of `True`, `0`, `-1` and `'4'` are each refused. A `doc` of `''` is refused.
  - In `class Summarize`: `test_figure_summary_counts_hits_at_one_and_three`: ranks `[1, 3, None, 2]` give `{'scored':4,'hit_at_1':1,'hit_at_3':3,'mrr':round((1+1/3+1/2)/4,4)}`.
  - In `class Score`, extend the existing `Peer` fake so a reply can carry `figures`:
    - `test_figure_questions_are_ranked_on_the_figures_list`:
      - A question with only `expected_figures` gets `figure_rank` from `figures`.
      - It is left out of the text `summary` and counted in `figure_summary`.
      - The peer saw `figure_limit` 3 in every call.
    - `test_a_response_without_figures_scores_every_figure_question_as_a_miss`: replies with no `figures` key, and with `figures: []` plus `figures_state: 'unsupported_profile'`, give `figure_rank` None and a `figure_summary` with `scored` 1 and `hit_at_3` 0.
  - In `class Summarize` or a new `class Passes`:
    - `test_one_figure_miss_fails_the_run`: a report with plain text `hit_at_5` 19 and one scored figure question at `figure_rank` None does not pass.
    - `test_figures_within_three_and_the_text_bar_pass`: the same report with that rank set to 3 passes.
  - Update the existing `Summarize.test_pass_needs_the_bar_at_five` to call `passes` with a report rather than a summary, keeping its two cases.

- [ ] **Step 2: Run the tests and verify they fail**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_retrieval_eval.py' -v`
Expected: the new tests FAIL or ERROR on missing `rank_of_figure`, `summarize_figures` and `figure_rank`. The old tests still pass, apart from the updated `test_pass_needs_the_bar_at_five`.

- [ ] **Step 3: Implement the interfaces above in `scripts/check_retrieval_eval.py`.**
  - Keep the module docstring's "retrieval only" reasoning, and add one paragraph on the figure key: document plus page, and why not the index.
  - Leave `rank_of`, `normalize`, `ingest` and the CLI arguments as they are.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_*.py' -v`
Expected: every test in `scripts/tests` passes. That is the same command CI runs (`.github/workflows/ci.yml:92`).

- [ ] **Step 5: Commit**

```bash
git add scripts/check_retrieval_eval.py scripts/tests/test_retrieval_eval.py
git commit -m "Score figure questions on the figures list (s17)"
```

### Task 2: The s17 question set

**Files:**
- Create: `docs/evaluation/s17-questions.json`
- Modify: `scripts/check_retrieval_eval.py` (the `--questions` default only)
- Test: `scripts/tests/test_retrieval_eval.py`

**Interfaces:**
- Consumes: Task 1's `load_questions` with `expected_figures`.
- Produces: the default question file `docs/evaluation/s17-questions.json`, which Task 3 runs.

- [ ] **Step 1: Write the failing test** `test_the_s17_set_has_nineteen_text_and_nine_figure_questions` in `class LoadQuestions`. It loads `docs/evaluation/s17-questions.json` and asserts:
  - 28 questions in all.
  - 19 scored questions have a nonempty `expected`, and their ids and texts equal the scored questions of `s14-questions.json`, in order.
  - 9 scored questions have a nonempty `expected_figures`: q20 and f01 to f08.
  - q20 has `expected: []` and `scored: true`.
  - No question is unscored.
  - The parser's `--questions` default ends with `s17-questions.json`. Read it through `main`'s parser or a module constant `DEFAULT_QUESTIONS`, whichever Step 3 adds.

  Keep `test_the_shipped_set_has_twenty_questions_and_nineteen_scored`, pointed at `s14-questions.json`: the s14 file is the record of the s14 run and must not change.

- [ ] **Step 2: Run it and verify it fails**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_retrieval_eval.py' -v`
Expected: FAIL, because `s17-questions.json` does not exist.

- [ ] **Step 3: Write `docs/evaluation/s17-questions.json`** with these parts:
  - `corpus`: copied from s14.
  - `key_rule`: s14's text, followed by: "A figure question is answered by a figure in db_query's figures list. Each expected_figures entry is a document key, and a page when the figure sits inside a PDF. A whole image file is matched by its document alone. Where the corpus stores the same picture twice, both are listed."
  - Questions q01 to q19: copied from s14 unchanged.
  - q20: text unchanged, `kind` `image`, `scored` true, `expected` `[]`, `expected_figures` `[{"doc": "photo-lake"}]`.
  - These eight, each with `kind` `figure` and `scored` true, with the texts verbatim:

| id | text | expected_figures |
|---|---|---|
| f01 | Find the timeline that compares synchronous, asynchronous and collocated asynchronous scheduling of full rollouts, partial rollouts and updates across GPUs. | `[{"doc":"2608_17528","page_no":10}]` |
| f02 | Show the architecture diagram where agent harnesses such as OpenHands connect through an API gateway, a rollout controller and a customized trainer to an inference engine and a training engine. | `[{"doc":"2608_17528","page_no":1}]` |
| f03 | Find the line chart of F1 and compression rate plotted against the number of latent tokens. | `[{"doc":"2611_06500","page_no":10}]` |
| f04 | Show the three-part overview of a context-aware encoder with a latent adapter, training against a frozen target agent, and inference that replaces raw tool observations with latent tokens. | `[{"doc":"2611_06500","page_no":5}]` |
| f05 | Find the figure where easy and hard questions trace hidden-state trajectories in 3D and a histogram of effective dimension separates them. | `[{"doc":"Geometric_Signatures_of_Reasoning_2607_01571","page_no":2}]` |
| f06 | Show the diagram of three stacked MLP blocks in uniform, wider-early, wider-late and wider-middle layouts, with a perplexity above each. | `[{"doc":"Tapered_Language_Models_2606_23670","page_no":2},{"doc":"page-render-tapered-p2"}]` |
| f07 | Find the two-panel line chart, Block and MLP, of cosine similarity against relative layer depth for models from 124M to 1.5B parameters. | `[{"doc":"Tapered_Language_Models_2606_23670","page_no":9},{"doc":"chart-tapered-p9"}]` |
| f08 | Show the diagram where an action agent and a memory agent run in one orchestration loop inside a tmux and docker environment. | `[{"doc":"2607_08716","page_no":4},{"doc":"diagram-agent"}]` |

  Text questions have no `expected_figures`. Figure questions f01 to f08 have `expected: []`.
  Change the `--questions` default in `check_retrieval_eval.py` to `docs/evaluation/s17-questions.json`.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_*.py' -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add docs/evaluation/s17-questions.json scripts/check_retrieval_eval.py scripts/tests/test_retrieval_eval.py
git commit -m "Add the s17 question set: q20 and eight PDF and image figures (s17)"
```

### Task 3: The scored check on VM 180, the Sonnet session, and the evidence

**Files:**
- Create: `docs/evidence/retrieval-eval-s17-2026-12.json`
- Modify: `CHANGELOG.md` (`[Unreleased]`, `### Added`)

**Interfaces:**
- Consumes: Tasks 1 and 2, run from this branch on the laptop over the MCP tunnel. VM 180 runs main at ba41e82 or later, and the scorer and question file run client side, so no deploy is needed.

- [ ] **Step 1: Prepare the card sampler.** On VM 180:
  - Pause `nvidia-gpu-metrics.timer`.
  - Start `nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -i 0 -l 1` into `/tmp/s17-gpu.csv` in the background, and record its pid.
  - Open the tunnel: `ssh -f -N -o BatchMode=yes -o ExitOnForwardFailure=yes -L 127.0.0.1:11443:<vm>:10443 todd@<vm>`.
- [ ] **Step 2: Run the scorer with a fresh ingest.**

Run: `python3 scripts/check_retrieval_eval.py --url http://127.0.0.1:11443/mcp --token-file /dev/fd/3 --database mcp_s17_check --ingest /srv/hades-ingest/s14-corpus --output <scratch>/s17-run.json 3< <(ssh ... 'sudo cat /etc/hades/mcp-token')`
Expected:
- `success: true`.
- Ingest 12 of 12.
- Plain and hybrid text `hit_at_5` 18.
- `figure_summary` `hit_at_3` 9 of 9 in all three modes.
- Card peak under 16,380 MiB.

A figure miss is a finding. Record it with the figures that ranked above it, then stop and report. Do not reword the question.

- [ ] **Step 3: Run the Sonnet session.** It is a separate headless session:
  - `claude -p --model sonnet --tools "" --strict-mcp-config --mcp-config <file> --no-session-persistence --output-format stream-json --verbose`.
  - `--allowedTools` covers exactly the read-only HADES tools of the s14 session plus `db_figure`: `db_collections db_count db_get db_list db_lookup db_query db_figure graph_list graph_neighbors graph_traverse orient reading_context`, each as `mcp__<server>__<tool>`.

  The MCP config points at the tunnel. Its bearer token must never appear in a command line, a log or the repo: pass it through `headersHelper`, or through a mode-0600 file in the scratchpad that is deleted after the run.

  The prompt gives the database name and the nine figure question texts only, with none of the expected keys. For each question it asks for:
  - the `figure_key` used
  - its `parent_key` and `page_no`
  - one sentence on what the picture shows, after viewing it with `db_figure`
  - "not found" when nothing fits

  Expected:
  - All 9 named figures satisfy Task 1's key rule.
  - Each named figure was fetched with `db_figure` at least once, which the stream-json tool log shows.
  - Each description matches the picture. Check this by viewing the same figures.
  - No invented figure key.

- [ ] **Step 4: Close the check.**
  - Stop the sampler, restart `nvidia-gpu-metrics.timer`, and close the tunnel.
  - Write `docs/evidence/retrieval-eval-s17-2026-12.json` with schema `hades-retrieval-eval/1` and the same top-level keys as `retrieval-eval-s14-2026-12.json`, plus `figure_pass_rule` and `gpu`.
    - `scripted`: the three modes' `summary` and `figure_summary`, and each figure question's `figure_rank` and `top_figures`.
    - `agent`: model, allowed tools, tool call counts, seconds, cost, scored correct, invented keys 0, and per question the named key, whether it matches, whether it was fetched, and the description.
  - Scrub the evidence by the Global Constraints list.
  - Add to `CHANGELOG.md`, under `[Unreleased]` and `### Added`: "`scripts/check_retrieval_eval.py` scores figure questions on `db_query`'s `figures` list (s17). `docs/evaluation/s17-questions.json` is the new default set: the 19 s14 text questions, q20 scored on figures, and eight figure questions."

- [ ] **Step 5: Commit**

```bash
git add docs/evidence/retrieval-eval-s17-2026-12.json CHANGELOG.md
git commit -m "Record the s17 scored figure check on VM 180 (s17)"
```
