# Scholar Compass

**Agentic academic advisor discovery powered by Claude, LangGraph, BGE-M3, and Neo4j GraphRAG.**

Scholar Compass helps students identify potential research advisors and prepare informed, specific outreach. Students can explore a scholar's recent papers, changes in research focus, and collaboration network before deciding whom to contact. The application combines multi-turn intent routing, entity disambiguation, semantic retrieval, graph queries, and persistent session context.

## Highlights

- Multi-turn AI agent with intent routing and entity resolution
- GraphRAG using Neo4j and BGE-M3 vector retrieval
- Claude-powered structured routing and Text2Cypher fallback
- Fast-path disambiguation without an LLM call
- Advisor comparison and recommendation tools
- Research trajectory analysis and a [D3 collaboration network example](cse6242_project%28frontend%29/webpage/figure/network_visualization/network_visualization/network.html) (bundled historical sample data)
- Evaluation scripts, latency benchmarks, and LangSmith tracing

## Engineering decisions

| Challenge | Approach | Reported result |
| --- | --- | --- |
| Repeated LLM calls during routing | Combine intent classification, reference resolution, and entity extraction in one structured call | 3 calls reduced to 1 |
| Slow follow-up disambiguation | Resolve numbered candidate selections directly from session state | 5.4 ms average fast path |
| Weak semantic retrieval | Add the BGE-M3 query instruction before encoding | Top-1 similarity improved from 0.33 to 0.82 in the documented CV query |
| Ambiguous scholars | Present candidates before answering with the wrong author's data | Interactive entity disambiguation |
| Untrusted LLM-generated Cypher | Static guard plus a Neo4j read transaction with timeout and row cap | 32 attack queries rejected before reaching the database; writes fail at the database even if the guard is bypassed |

The documented graph contains **45,009 papers**, **115,627 authors**, and **288,046 authorship relationships**, sourced from [OpenAlex](https://openalex.org/). These figures and performance results are from the project's existing benchmark notes; see the [detailed implementation and evaluation](cse6242_project%28frontend%29/webpage/README.md).

## Safety for generated Cypher

Text2Cypher output is treated as untrusted. A prompt injection or a model mistake can produce a query that writes to the graph, calls an admin procedure, loads remote data or scans the whole graph. Both Text2Cypher paths go through [`tools/cypher_guard.py`](cse6242_project%28frontend%29/webpage/tools/cypher_guard.py), which applies two independent layers:

1. **Static check.** A single read statement is required. Write clauses, admin commands, `LOAD CSV`, `UNION` and procedures outside an allowlist (vector and full-text index search) are rejected. Variable-length paths may span at most three hops, and the final `LIMIT` is appended or lowered to 50. Keyword checks run after string literals, comments and quoted names are masked, so a paper title containing "delete" is allowed while `/* */ DETACH DELETE` is not. The rejection reason is fed back to the model on retry.
2. **Read-only execution.** Allowed queries run in a Neo4j `READ` transaction with a 10-second timeout and a row cap, so the database refuses writes even if the static check is bypassed.

The [tests](cse6242_project%28frontend%29/webpage/tests/) cover 32 attack queries, 14 benign queries with keyword-like text, and every few-shot example in the Text2Cypher prompts. They also drive both tool paths with a stubbed LLM that returns attack Cypher and check that nothing reaches the database. Four database tests run against a disposable Neo4j 5.15 instance. They confirm that `CREATE`, `MERGE`, `SET` and `DETACH DELETE` fail inside the read transaction with an access-mode error and leave data unchanged, and that the row cap and timeout hold.

```bash
cd 'cse6242_project(frontend)/webpage'
python -m pip install -r requirements-guard-test.txt
python -m unittest discover -s tests -t .
# Optional database checks; use a throwaway instance, never the application graph:
docker run -d --name sc-guard-test -p 127.0.0.1:7697:7687 -e NEO4J_AUTH=neo4j/<test-password> neo4j:5.15.0
NEO4J_TEST_URI=bolt://127.0.0.1:7697 NEO4J_TEST_PASSWORD=<test-password> python -m unittest tests.test_neo4j_read_only -v
```

Limits: the static check is a conservative token scan, not a full Cypher parser. It may reject unusual but valid read queries, for example an alias named `start`. The read transaction is the security boundary; the static check bounds cost and gives the model actionable feedback. The guard covers LLM-generated queries only. Fixed templates and the session store use their own code paths.

## How it works

```text
User question
  → Claude structured router (intent, references, entities)
  → LangGraph workflow
  → Neo4j factual queries / BGE-M3 vector search / advisor analysis tools
  → Session-aware answer
```

The active application is in [`cse6242_project(frontend)/webpage`](cse6242_project%28frontend%29/webpage/). The separate [`backend/rag.py`](backend/rag.py) is an earlier Flask RAG service, not the LangGraph application described above.

## Try the live preview

**[Open the one-click interactive preview](https://aimee-rh.github.io/scholar-compass/)** — no setup or account required. It uses fictional advisor profiles and runs entirely in the browser.

The [research insights gallery](https://aimee-rh.github.io/scholar-compass/insights/) includes four interactive views: a D3 collaboration network plus publication venue, publication mix, and yearly trend charts. These use bundled historical project data and are distinct from the fictional advisor preview.

The GitHub Pages source is saved in [`docs/`](docs/). It is a self-contained export of the Flask preview UI; edits to the Flask app do not automatically update the deployed site.

The [1,000-paper embedding pilot](docs/embedding-pilot.md) records what was verified on an isolated local graph copy and what remains before the real advisor discovery flow can be published.

The [interactive preview](demo_app.py) runs with four clearly labeled **fictional** advisor profiles. Its web interface offers one-click research prompts, advisor cards, comparison, and follow-up questions without requiring API keys, a graph database, or the large BGE-M3 model. The sample API returns structured profile data so the cards reflect the same answer as the conversation. It does **not** claim to return real advisor recommendations or the full GraphRAG results described above.

### Run the Flask preview on Replit

Import this repository at [Replit's GitHub import page](https://replit.com/import). The root [`requirements.txt`](requirements.txt) installs only the preview dependencies, and [`.replit`](.replit) runs the preview on port 5001. Click **Run**, then check `/api/health` and try the prompt buttons. Replit's Publishing tool can publish the same app using the configured deployment command.

To run the preview locally: `python -m pip install -r requirements.txt && python demo_app.py`.

For the full GraphRAG app, use the separate [application requirements](cse6242_project%28frontend%29/webpage/requirements.txt), populate a Neo4j instance with the graph data and embeddings, and configure `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, and `ANTHROPIC_API_KEY` as secrets. The full app defaults to CPU embedding (`USE_MPS=false`) and reads `PORT` or `FLASK_PORT` for its HTTP port. Replit's SQL database does not replace Neo4j without a data and query rewrite.

## Run locally

The main application needs Python, a Neo4j database populated with the project data and embeddings, and an Anthropic API key. The database is not bundled in this repository.

```bash
git clone https://github.com/aimee-RH/scholar-compass.git
cd 'scholar-compass/cse6242_project(frontend)/webpage'
python -m pip install -r requirements.txt
cp .env.example .env
# Add your Anthropic key and Neo4j connection settings to .env.
python app.py
```

For the data import scripts and evaluation details, see the [application README](cse6242_project%28frontend%29/webpage/README.md). If you run the earlier `backend/rag.py` service, set its variables from [`backend/.env.example`](backend/.env.example) in your environment. Never commit a populated `.env` file.

## Repository map

- [`cse6242_project(frontend)/webpage`](cse6242_project%28frontend%29/webpage/) — LangGraph app, retrieval and analysis tools, evaluation scripts
- [`backend`](backend/) — earlier Flask RAG service and graph setup files
- [`datapreprocess`](datapreprocess/) — source data filtering and cleaning
- [`final_report.pdf`](final_report.pdf) — project report
