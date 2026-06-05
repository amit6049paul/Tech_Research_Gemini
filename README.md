# Tech Research Agent — `gemini-3-flash-preview`

AI research agent: **Gemini 3 Flash** + **Playwright** scraping + **TF-IDF RAG** + **MCP** tools.

## Setup

```bash
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # → paste GOOGLE_API_KEY
                             #   free key: https://aistudio.google.com/apikey
```

## Run

```bash
python main.py --demo              # 4-step scripted demo (recommended first run)
python main.py -q "AI agents 2025" # single question
python main.py                     # interactive REPL

python main.py --demo --mcp        # same demo but via MCP server subprocess
python main.py --mcp               # interactive + MCP
```

## File structure (5 files)

```
main.py         ← entry point: agent loop + Gemini tool declarations
tools.py        ← 5 tool implementations (Playwright, RAG, HN API)
rag_store.py    ← TF-IDF vector store (no model downloads)
mcp_server.py   ← MCP server (optional, used with --mcp flag)
```

## Architecture

```
User Query
    │
    ▼
Gemini 3 Flash Preview ──── tool calls ────► dispatch() in tools.py
    │                                             │
    └── Final Answer (markdown)       ┌───────────┴────────────┐
                                      │                        │
                                 scrape_url              fetch_hn
                                 (Playwright)          (HN Firebase)
                                      │
                                 add_to_kb ──► KB (TF-IDF)
                                                    │
                                              search_kb
```

## Tools

| Tool | What it does |
|------|-------------|
| `fetch_hn` | Live HN stories via Firebase API — discovers URLs by topic |
| `scrape_url` | Playwright Chromium scraper — handles JS-rendered pages |
| `add_to_kb` | Chunk + TF-IDF index content for semantic retrieval |
| `search_kb` | Cosine similarity search over indexed chunks |
| `kb_stats` | Inspect what's currently indexed |

## News sites that work well

```
https://news.ycombinator.com   — Hacker News (also available as JSON API)
https://techcrunch.com         — TechCrunch
https://arstechnica.com        — Ars Technica
https://www.theverge.com       — The Verge
https://dev.to                 — Developer articles (very clean HTML)
```

## Change the model

Edit `main.py` line 28:
```python
MODEL = "gemini-3-flash-preview"   # current
MODEL = "gemini-2.0-flash"         # stable fallback
MODEL = "gemini-3.1-pro-preview"   # most capable
```

## Upgrade RAG to embeddings

Replace `rag_store.py` with ChromaDB + sentence-transformers —
the `add()` / `search()` / `stats()` API stays identical.
