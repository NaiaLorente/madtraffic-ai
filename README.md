# MadTraffic AI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**A conversational assistant that answers natural-language questions about Madrid's road traffic in English or Spanish — grounded entirely in real historical sensor data, with no hallucinated numbers.**

Built as a Bachelor's thesis (TFG) project at the University of Deusto. It combines a large language model with an analytical database of Madrid's ~4,700 traffic sensors (recording every 15 minutes since 2018) so that anyone can ask things like *"What's the best time to drive from A1 to Gran Vía on a Monday?"* and get an answer backed by real data — not a plausible-sounding guess.

🎥 **Demo video:** _link coming soon_ — no live-hosted instance right now (see [Running it yourself](#getting-started) below), but the code runs as-is with [your own OpenRouter/xAI/Groq key](#bring-your-own-key-byok).

---

## Why

Madrid's Open Data Portal exposes a huge, valuable traffic dataset — but querying it requires SQL and a deep understanding of the underlying schema. This project asks: *can a non-technical citizen get rigorous, data-grounded answers about Madrid mobility just by asking a question in plain language — without the system fabricating an answer when it doesn't actually know?*

## How it works

```
Browser (chat UI)
      │
      ▼
  FastAPI backend
      │
      ▼
 Conversational agent (6-step deterministic pipeline)
      │
      ├── DuckDB  ──── historical traffic records (columnar, analytical)
      └── ChromaDB ─── multilingual semantic index of zones/streets
      │
      ▼
  LLM (via OpenRouter, xAI, or Groq) — reasons over language only;
  the database is always the source of truth for numbers
```

Every query passes through six deterministic steps, designed to be auditable end-to-end:

1. **Scope filter** — rejects out-of-domain queries early (wrong geography, topic, or malicious content) before any expensive LLM call.
2. **Structured entity extraction** — location, time window, question type — validated against Pydantic schemas.
3. **Semantic enrichment** — the vector store resolves ambiguous or colloquial phrasing ("near the stadium" → the right zone).
4. **SQL generation** — a parametrized query is generated against the DuckDB schema.
5. **Execution** — the query runs against the real sensor data.
6. **Natural-language synthesis** — the model writes the answer, always checked against the data actually returned.

**Anti-hallucination by design:** any query that returns an empty result set gets an honest "no data for this" response instead of a fabricated one, and locations outside the modeled coverage are intercepted before the LLM is even invoked.

**Zone assignment:** mapping thousands of physical sensors to coherent urban zones combines three independent signals — spatial proximity to administrative polygons, declared district membership, and semantic similarity between text descriptions — with a verdict system (valid / doubtful / rejected) that favors data quality over blanket coverage.

## Evaluation

The system was evaluated on a 94-question suite spanning 9 categories (scope classification, entity extraction, historical queries, multi-zone comparisons, multi-turn dialogue, multilingual handling, and out-of-domain rejection):

| Metric | Score |
|---|---|
| Aggregate score (coverage + execution correctness + consistency) | **0.973 / 1** |
| Independent LLM-judge score | **4.54 / 5** |

Every LLM call, chain step, and retriever query is traced end-to-end via [LangSmith](https://smith.langchain.com) when tracing is enabled, for full observability and debugging.

## Features

- **Multilingual** — ask in English or Spanish, mid-conversation, and the agent keeps context across turns and languages.
- **Route + map visualization** — navigation-style questions get an actual driving route (via OSRM/Nominatim, no API key needed) drawn on the map.
- **Auto-generated charts** — comparative/trend questions render as bar or line charts alongside the answer.
- **PDF reporting** — see `ver_tablas.py` / `reporte_trafico_madrid.pdf` for the generated-report pipeline.
- **Session history** — conversations are kept server-side per session and browsable from the UI.

## Bring your own key (BYOK)

The app doesn't need a server-side API key baked in. Click **🔑 API Key** in the header and paste your own **OpenRouter**, **xAI**, or **Groq** key — it's stored only in your browser's `localStorage`, sent directly with each request via headers, and never persisted or logged server-side. This is what would make it safe to deploy publicly without exposing your own key or spend to visitors.

If you're self-hosting for personal/local use, you can skip this entirely and just set `OPENROUTER_API_KEY` in `.env` instead — the server falls back to that whenever a request doesn't carry its own key.

## Tech stack

**Backend:** FastAPI · DuckDB · ChromaDB · LangChain · LangSmith
**LLM:** OpenRouter (DeepSeek by default), xAI, or Groq — all OpenAI-compatible
**Data:** GeoPandas/Shapely (zone geometry) · Pandas · BeautifulSoup (scraping)
**Frontend:** vanilla HTML/JS + Leaflet (map)

## Getting started

Requires Python 3.12+.

```bash
git clone https://github.com/<your-username>/madtraffic-ai.git
cd madtraffic-ai
pip install -r requirements.txt
cp .env.example .env   # fill in your OpenRouter/xAI/Groq key, or leave blank for BYOK-only mode
```

Build the local data stores (historical traffic data + zone/RAG index) — see each script's docstring for details and data-source URLs:

```bash
python load_data.py      # ingest Madrid Open Data traffic history into DuckDB
python setup_zones.py    # assign sensors to urban zones (3-layer verdict system)
python setup_rag.py      # build the ChromaDB semantic index
```

This downloads and processes years of historical data, so it takes a while.
A pre-built copy (the last 12 months, ~1GB) is published at
[huggingface.co/datasets/NaiaLo/madtraffic-data](https://huggingface.co/datasets/NaiaLo/madtraffic-data)
if you'd rather skip straight to running the app — `python fetch_data.py`
downloads it into `data/`.

Then run the app:

```bash
python app.py            # http://localhost:8000
```

### Running in Docker / deploying elsewhere

```bash
docker build -t madtraffic-ai .
docker run -p 8000:8000 --env-file .env -e HF_TOKEN=your-hf-read-token madtraffic-ai
```

The image runs `fetch_data.py` on startup (pulling the pre-built dataset above
if `data/` isn't already present) and uses `RAG_EMBEDDING_BACKEND=remote` —
calling HF's free Inference API for embeddings instead of loading the model
in-process, which cuts RAM use by roughly 40% (verified to produce
numerically identical retrieval results to the in-process model). That needs
a free HF access token (`huggingface.co/settings/tokens`, "Read" scope is
enough) set as `HF_TOKEN`. Listens on `$PORT` if set (Render, Cloud Run,
...), falling back to 8000 otherwise.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | FastAPI app + embedded frontend (chat UI, map, charts) |
| `agent.py` | The 6-step conversational agent pipeline (LLM orchestration, SQL generation, RAG) |
| `load_data.py` | Ingests Madrid Open Data traffic history into DuckDB |
| `setup_zones.py` | Multi-layer sensor → urban zone assignment |
| `setup_rag.py` | Builds the ChromaDB semantic index over zones/streets |
| `fetch_data.py` | Downloads the pre-built DuckDB/ChromaDB data at container startup if not already present |
| `automatic_test.py`, `automatic_test_v3.py` | Automated evaluation harness (LLM-judge + statistical scoring) |
| `auditoria_zonas.py` | Full audit of `setup_zones.py`'s output — geometry, sensor assignment, keyword quality, threshold coherence |
| `diagnostico_completo.py`, `diagnostico_zonas.py` | Diagnostic reports on zone/sensor assignment quality |
| `barrios.py` | Maps sensors to Madrid's official neighborhood ("barrio") shapefile boundaries |
| `generar_barrios.py` | Exports the official Madrid neighborhoods shapefile to CSV/Excel/PDF |
| `ver_documentos.py` | Exports all stored ChromaDB RAG documents to a PDF for review |
| `ver_perfiles_umbrales.py` | Prints the stored statistical profiles / congestion thresholds from ChromaDB |
| `ver_tablas.py` | PDF report generation |
| `sensor_heatmap.py` | Folium heatmap of sensor coverage |

## License

MIT — see [LICENSE](LICENSE).

## Author

**Naia Lorente** — Bachelor's thesis, University of Deusto, 2026.
