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



Here's a complete walkthrough of every file — what it does, how it's wired, and why each piece exists.

---

## `rag_store.py` — the knowledge base

This is the foundation everything else builds on, so it's worth understanding first. It's a self-contained TF-IDF vector store — no API keys, no model downloads.

**How TF-IDF works here:** When you add text, it gets sliced into overlapping 600-character chunks (with 100-character overlap so sentences don't get cut off mid-thought). Each chunk is stored as a row. When you search, scikit-learn converts your query and every stored chunk into numerical vectors — words that appear rarely across the whole corpus score higher — then computes cosine similarity to rank the chunks. Higher score = more relevant.

The class exposes three methods: `add(content, source_url, title, tags)` which chunks and indexes text, `search(query, n)` which returns ranked results, and `stats()` which tells you what's indexed. Everything else in the project calls through these three methods — nothing else ever touches the underlying sklearn objects directly.

The `hashlib.md5(source_url)` trick gives each document a stable 12-character ID. This means re-adding the same URL is idempotent — chunks with IDs already in `self._ids` are skipped, so you never get duplicates.

---

## `tools.py` — the five tool implementations

This file contains all actual "doing" — the side-effecting work the agent requests. It owns one shared `KB = RAGStore()` instance that persists for the whole session.

**`scrape_url`** launches Playwright's headless Chromium, navigates to the URL, and waits for `networkidle` (meaning no network requests for 500ms, so JavaScript-rendered content has settled). It then strips `<script>`, `<style>`, `<nav>`, `<footer>`, and `<header>` tags using BeautifulSoup, and prefers semantic containers (`<article>` → `<main>` → `id="content"` → `<body>`) to get the actual article text rather than boilerplate. The result is truncated to 5,500 characters (~1,400 tokens) to stay inside Gemini's context budget per tool call. News sites that work well: `news.ycombinator.com`, `arstechnica.com`, `techcrunch.com`, `theverge.com`, `dev.to`.

**`add_to_kb` and `search_kb`** are thin wrappers that delegate straight to the `RAGStore`. They exist as named functions so the dispatcher can route to them and so `mcp_server.py` can decorate them with `@mcp.tool()`.

**`fetch_hn`** calls the official Hacker News Firebase REST API — no key required. It fetches a list of story IDs from `/{feed}.json`, then fires all item fetches concurrently with `asyncio.gather()`. The `return_exceptions=True` flag means one slow or failing request doesn't crash the whole batch.

**`dispatch(name, args)`** is the single routing function. Every entry point — `main.py`'s standalone mode and `agent.py`'s MCP bridge — calls `dispatch("scrape_url", {"url": "..."})` and gets back a JSON string. Using `match/case` keeps this clean and raises nothing for unknown tool names — it returns a JSON error instead, which Gemini reads gracefully.

---

## `rag_store.py` + `tools.py` data flow---

## `main.py` — the brain

This is where the Gemini agent loop lives. It has three distinct responsibilities.

**Tool declarations** tell Gemini what tools exist and what arguments each one takes. The compact helpers `_s()`, `_i()`, `_b()`, `_o()` just reduce boilerplate — `_s("Full URL")` is shorthand for `types.Schema(type="STRING", description="Full URL")`. These declarations are the *contract* between the LLM and your code: Gemini reads the `description` to decide which tool to call, and validates the arguments against `parameters` before sending them.

**`GEMINI_CONFIG`** sets the model to `gemini-3-flash-preview`, pins temperature to `0.0` (deterministic, important for agents), and sets `mode="AUTO"` which lets Gemini decide freely when to call tools vs when to just respond. The alternative modes are `NONE` (never call tools) and `ANY` (always call at least one tool per turn).

**The `run()` loop** is the agentic cycle. It works like this:The `history` list is the conversation memory — every turn (user message, model response, tool results) gets appended. Gemini sees the full history on every call, which is how it knows what it has already done and what it found. The `candidate.content` object is appended raw after each model turn so nothing is lost (text parts and function-call parts both stay in).

Tool results go back to Gemini as `Content(role="user", parts=[FunctionResponse(...)])`. The `role="user"` is not a mistake — the MCP protocol specifies that tool results come from the user turn, not the model turn. Gemini reads these before deciding its next action.

**The three run modes** in `main.py` are just different entry points to the same `run()` function:
- `run_standalone()` — imports `dispatch` from `tools.py` directly and passes it in
- `run_with_mcp()` — connects to `mcp_server.py` via stdio, then builds a lambda that calls `session.call_tool()` and passes that in as the dispatcher
- `--demo` / `-q` / interactive — three CLI modes that all call one of the two runners above

---

## `mcp_server.py` — the MCP layer

This file is 44 lines and intentionally thin. It registers the same five tools with `@mcp.tool()` decorators and delegates every call straight to `tools.py`. The `FastMCP` class handles all the protocol machinery — serialisation, tool schema generation from docstrings, the stdio transport handshake.

When `main.py` runs with `--mcp`, it spawns `mcp_server.py` as a subprocess. The two processes communicate over stdin/stdout using JSON-RPC. The MCP client in `main.py` calls `session.list_tools()` to discover what's available, then builds a dispatcher that routes through `session.call_tool()` instead of calling Python functions directly.

The tools in `mcp_server.py` have `_tool` suffixed names (`scrape_url_tool`, etc.) purely because MCP requires unique function names — the underlying `tools.py` functions they call have the clean names. This is why `main.py`'s MCP dispatcher appends `"_tool"` when routing: `session.call_tool(name + "_tool", arguments=args)`.

The practical benefit of this separation: `mcp_server.py` could be deployed as a separate service (over HTTP/SSE instead of stdio), and `main.py` wouldn't need any changes — it would just connect to a different address.

---

## How a full research query flows end to end

Say you ask: *"Research open-source LLM inference engines."*

1. `main.py` builds `history = [Content(role="user", text="Research...")]` and calls `generate_content()`
2. Gemini reads the tool declarations, decides to call `fetch_hn` with `feed="topstories"`, `limit=8`
3. `run()` spots the `function_call` part, routes it to `dispatch("fetch_hn", {...})` in `tools.py`
4. `fetch_hn()` fires 8 concurrent HTTP requests to the HN Firebase API, returns JSON of stories
5. The JSON goes back to Gemini as a `FunctionResponse` — Gemini reads the titles and URLs
6. Gemini picks the most relevant URL and calls `scrape_url` with it
7. `scrape_url()` launches Playwright, waits for the page to settle, strips boilerplate, returns clean text
8. Gemini calls `add_to_kb` with that text, `source_url`, and tags like `"LLM,inference"`
9. `add_to_kb()` delegates to `KB.add()` in `rag_store.py` — text is chunked and TF-IDF matrix refit
10. Gemini calls `search_kb` with `query="LLM inference engines performance"`
11. `search_kb()` delegates to `KB.search()` — cosine similarity run, top 5 chunks returned with scores
12. Gemini gets back the ranked snippets with source URLs — it has enough to synthesise
13. Gemini's next response has `finish_reason="STOP"` and no function calls — `run()` returns the text
14. `main.py` prints it via `rich.Markdown`

The whole pipeline — HN API → Playwright scrape → RAG index → RAG search → answer — was decided by Gemini dynamically. You didn't hardcode the sequence; the tool descriptions and the system prompt guided it there.