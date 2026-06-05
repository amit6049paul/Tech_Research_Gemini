"""
tools.py — Research tool implementations
Five async-friendly tools:  scrape · add_to_kb · search_kb · fetch_hn · kb_stats
"""

import asyncio, json
import httpx
from bs4 import BeautifulSoup
from rag_store import RAGStore

# One shared in-memory knowledge base for the whole session
KB = RAGStore(chunk_size=600, overlap=100)

# ── 1. Playwright scraper ──────────────────────────────────────────────────────
async def scrape_url(url: str, extract_links: bool = False) -> str:
    """Scrape a URL with Playwright (handles JS pages). Returns clean text + optional links."""
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"]
            )
            page = await (await browser.new_context(
                user_agent="Mozilla/5.0 (compatible; ResearchBot/2.0)"
            )).new_page()
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=25_000)
                await page.wait_for_load_state("networkidle", timeout=8_000)
            except Exception:
                pass  # use whatever loaded
            title, html = await page.title(), await page.content()
            await browser.close()

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script","style","nav","footer","header","aside","iframe"]):
            tag.decompose()
        body = soup.find("article") or soup.find("main") or soup.find(id="content") or soup.body
        text = body.get_text("\n", strip=True) if body else ""

        links = []
        if extract_links:
            seen: set[str] = set()
            for a in soup.find_all("a", href=True)[:25]:
                h = a["href"]
                if h.startswith("http") and h not in seen:
                    seen.add(h); links.append({"url": h, "text": a.get_text(strip=True)[:70]})

        return json.dumps({"status":"ok","url":url,"title":title,
                           "content":text[:5500],"links":links})
    except Exception as e:
        return json.dumps({"status":"error","url":url,"error":str(e)})

# ── 2 & 3. Knowledge base: add + search ───────────────────────────────────────
def add_to_kb(content: str, source_url: str, title: str = "", tags: str = "") -> str:
    """Chunk and index text into the RAG vector store."""
    return json.dumps(KB.add(content, source_url, title, tags))

def search_kb(query: str, n: int = 5) -> str:
    """Semantic search over indexed documents. Returns ranked snippets + source URLs."""
    return json.dumps(KB.search(query, n=min(n, 10)), indent=2)

# ── 4. Hacker News API ────────────────────────────────────────────────────────
async def fetch_hn(feed: str = "topstories", limit: int = 8, min_score: int = 0) -> str:
    """
    Fetch live Hacker News stories via the official Firebase API (no key needed).
    feed: topstories | newstories | beststories | askstories | showstories
    """
    BASE = "https://hacker-news.firebaseio.com/v0"
    valid = {"topstories","newstories","beststories","askstories","showstories"}
    if feed not in valid: feed = "topstories"
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            ids = (await c.get(f"{BASE}/{feed}.json")).json()[:limit*2]
            items = await asyncio.gather(*[c.get(f"{BASE}/item/{i}.json") for i in ids],
                                         return_exceptions=True)
        stories = []
        for r in items:
            if isinstance(r, Exception): continue
            it = r.json()
            if not it or it.get("type") != "story" or it.get("score",0) < min_score: continue
            stories.append({
                "title":    it.get("title",""),
                "url":      it.get("url", f"https://news.ycombinator.com/item?id={it['id']}"),
                "score":    it.get("score",0),
                "author":   it.get("by",""),
                "comments": it.get("descendants",0),
                "hn_link":  f"https://news.ycombinator.com/item?id={it['id']}",
            })
            if len(stories) >= limit: break
        stories.sort(key=lambda x: x["score"], reverse=True)
        return json.dumps({"feed":feed,"count":len(stories),"stories":stories}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

# ── 5. KB stats ───────────────────────────────────────────────────────────────
def kb_stats() -> str:
    """Return knowledge base statistics: doc count, indexed URLs, tags."""
    return json.dumps(KB.stats(), indent=2)

# ── Dispatcher: name → function ───────────────────────────────────────────────
async def dispatch(name: str, args: dict) -> str:
    match name:
        case "scrape_url":    return await scrape_url(**args)
        case "add_to_kb":     return add_to_kb(**args)
        case "search_kb":     return search_kb(**args)
        case "fetch_hn":      return await fetch_hn(**args)
        case "kb_stats":      return kb_stats()
        case _:               return json.dumps({"error": f"Unknown tool: {name}"})
