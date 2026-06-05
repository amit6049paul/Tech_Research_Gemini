#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════╗
║  Tech Research Agent  —  gemini-3-flash-preview          ║
║  Playwright · TF-IDF RAG · HN API · MCP                 ║
╚══════════════════════════════════════════════════════════╝

Setup (one-time):
    pip install -r requirements.txt
    playwright install chromium
    cp .env.example .env          ← add GOOGLE_API_KEY

Run:
    python main.py --demo          # 4-step demo
    python main.py -q "query"      # single question
    python main.py                 # interactive REPL
    python main.py --mcp           # use MCP server subprocess
"""

import asyncio, argparse, json, os, sys
from dotenv import load_dotenv
import google.genai as genai
import google.genai.types as types
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich import box

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL     = "gemini-3-flash-preview"
MAX_STEPS = 20
API_KEY   = os.environ.get("GOOGLE_API_KEY", "")

SYSTEM = """You are a Tech Research Agent.  For every research question:
1. fetch_hn  — discover trending URLs on the topic
2. scrape_url — scrape 1-2 relevant pages with Playwright
3. add_to_kb  — index the scraped content (include descriptive tags)
4. search_kb  — retrieve relevant passages via semantic search
5. Synthesise a clear answer in markdown with source URLs cited.
Always cite sources.  Be specific: names, numbers, dates."""

console = Console()

# ── Tool declarations (compact dict style) ────────────────────────────────────
def _s(desc): return types.Schema(type="STRING",  description=desc)
def _i(desc): return types.Schema(type="INTEGER", description=desc)
def _b(desc): return types.Schema(type="BOOLEAN", description=desc)
def _o(props, req=None): return types.Schema(type="OBJECT", properties=props, required=req or [])

TOOLS = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="scrape_url",
        description="Scrape any webpage with Playwright (handles JS/SPAs). Returns clean text + optional links.",
        parameters=_o({"url": _s("Full URL to scrape"), "extract_links": _b("Return hyperlinks too")}, ["url"])
    ),
    types.FunctionDeclaration(
        name="add_to_kb",
        description="Index text into the RAG knowledge base. Call this after scraping so content is searchable.",
        parameters=_o({"content": _s("Text to index"), "source_url": _s("Source URL"),
                        "title": _s("Document title"), "tags": _s("Comma-separated tags e.g. AI,Python")},
                       ["content", "source_url"])
    ),
    types.FunctionDeclaration(
        name="search_kb",
        description="Semantic search over indexed documents. Returns ranked snippets with source URLs.",
        parameters=_o({"query": _s("Natural language query"), "n": _i("Number of results (default 5)")}, ["query"])
    ),
    types.FunctionDeclaration(
        name="fetch_hn",
        description=(
            "Fetch live Hacker News stories (HN Firebase API, no key needed). "
            "Use this to discover relevant URLs. "
            "feed: topstories | newstories | beststories | askstories | showstories"
        ),
        parameters=_o({"feed": _s("Feed name (default topstories)"),
                        "limit": _i("Max stories (default 8)"),
                        "min_score": _i("Minimum score filter")})
    ),
    types.FunctionDeclaration(
        name="kb_stats",
        description="Return knowledge base stats: chunk count, indexed URLs, tags.",
        parameters=_o({})
    ),
])

GEMINI_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=[TOOLS],
    max_output_tokens=4096,
    temperature=0.0,
    tool_config=types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="AUTO")
    ),
)

# ── Core agent loop ───────────────────────────────────────────────────────────
async def run(query: str, dispatcher, verbose=True) -> str:
    """
    Agentic loop: send query → execute tool calls → loop until STOP.
    dispatcher: async (name, args) → str
    """
    client  = genai.Client(api_key=API_KEY)
    history = [types.Content(role="user", parts=[types.Part(text=query)])]

    for step in range(1, MAX_STEPS + 1):
        if verbose:
            console.print(f"[dim]  step {step} — asking Gemini…[/dim]")

        resp      = client.models.generate_content(model=MODEL, contents=history, config=GEMINI_CONFIG)
        candidate = resp.candidates[0]
        texts     = [p.text for p in candidate.content.parts if p.text]
        calls     = [p.function_call for p in candidate.content.parts if p.function_call]

        history.append(candidate.content)

        if candidate.finish_reason == "STOP" and not calls:
            return "\n".join(texts).strip()
        if not calls:
            return "\n".join(texts).strip()

        # Print tool calls table
        if verbose:
            t = Table(box=box.SIMPLE, show_header=False, padding=(0,1))
            t.add_column("", style="yellow"); t.add_column("", style="cyan bold"); t.add_column("", style="dim", max_width=70)
            for fc in calls:
                args_str = json.dumps(dict(fc.args)); t.add_row("🔧", fc.name, args_str[:70] + ("…" if len(args_str)>70 else ""))
            console.print(t)

        # Execute all tool calls concurrently
        async def exec_call(fc):
            try:
                result = await dispatcher(fc.name, dict(fc.args))
                if verbose:
                    preview = result[:100].replace("\n"," ")
                    console.print(f"   [green]✓[/green] [dim]{preview}{'…' if len(result)>100 else ''}[/dim]")
            except Exception as e:
                result = json.dumps({"error": str(e)})
                if verbose: console.print(f"   [red]✗ {fc.name}: {e}[/red]")
            return types.Part(function_response=types.FunctionResponse(name=fc.name, response={"result": result}))

        result_parts = await asyncio.gather(*[exec_call(fc) for fc in calls])
        history.append(types.Content(role="user", parts=list(result_parts)))

    return "Max iterations reached."

# ── Mode: standalone (tools imported directly) ────────────────────────────────
async def run_standalone(query: str, verbose=True) -> str:
    from tools import dispatch
    return await run(query, dispatch, verbose)

# ── Mode: MCP (tools via subprocess) ─────────────────────────────────────────
async def run_with_mcp(query: str, verbose=True) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(command=sys.executable, args=["mcp_server.py"], env={**os.environ})
    async with stdio_client(server) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools_info = await session.list_tools()
            if verbose:
                console.print(f"[green]✓ MCP:[/green] {len(tools_info.tools)} tools connected\n")

            async def mcp_dispatch(name: str, args: dict) -> str:
                result = await session.call_tool(name + "_tool", arguments=args)  # mcp_server adds _tool suffix
                return "\n".join(b.text for b in result.content if hasattr(b,"text"))

            return await run(query, mcp_dispatch, verbose)

# ── Demo scenarios ─────────────────────────────────────────────────────────────
DEMO = [
    ("📡 Live HN Feed",
     "Fetch the top 5 Hacker News stories right now. Show title, score, URL."),
    ("🌐 Scrape + Index",
     "Scrape https://news.ycombinator.com, index the content with tags 'HN,tech'. "
     "Report how many chunks were added to the knowledge base."),
    ("🔍 RAG Search",
     "Search the knowledge base for 'AI tools programming'. "
     "Show snippets with relevance scores and sources."),
    ("🧠 Full Pipeline",
     "Research 'open source LLM inference 2025'. "
     "Fetch HN stories → scrape 1 relevant URL → index it → search KB → "
     "write a 150-word summary with citations."),
]

async def demo_mode(use_mcp=False):
    console.print(Panel(
        f"[bold cyan]Tech Research Agent[/bold cyan]  [dim]{MODEL}[/dim]\n"
        "[dim]Playwright · TF-IDF RAG · Hacker News API · MCP[/dim]",
        border_style="cyan", padding=(1,4)
    ))
    runner = run_with_mcp if use_mcp else run_standalone
    for i, (title, query) in enumerate(DEMO, 1):
        console.print(Panel(f"[bold]Step {i}/4 — {title}[/bold]\n[dim italic]{query}[/dim italic]", border_style="blue"))
        answer = await runner(query)
        console.print("\n[bold green]Gemini:[/bold green]")
        console.print(Markdown(answer))
        console.print("\n" + "─"*68 + "\n")

async def interactive_mode(use_mcp=False):
    console.print(Panel(
        f"[bold cyan]Tech Research Agent[/bold cyan]  [dim]{MODEL}[/dim]\n"
        "[dim]quit · stats · help[/dim]",
        border_style="cyan"
    ))
    runner = run_with_mcp if use_mcp else run_standalone
    while True:
        try:
            q = console.input("\n[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q: continue
        if q.lower() in ("quit","q","exit"): break
        if q.lower() == "stats":
            from tools import kb_stats; console.print_json(kb_stats()); continue
        if q.lower() == "help":
            console.print("[dim]Examples:\n"
                "  Research Rust async runtimes trending on HN\n"
                "  Scrape https://arstechnica.com and summarise the top stories\n"
                "  Compare open-source LLM frameworks — find HN discussions[/dim]")
            continue
        answer = await runner(q)
        console.print("\n[bold blue]Gemini:[/bold blue]")
        console.print(Markdown(answer))

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not API_KEY:
        console.print("[red]Error: GOOGLE_API_KEY not set.  Copy .env.example → .env[/red]")
        sys.exit(1)

    p = argparse.ArgumentParser(description="Tech Research Agent — gemini-3-flash-preview")
    p.add_argument("--demo",  action="store_true", help="Run 4-step scripted demo")
    p.add_argument("--mcp",   action="store_true", help="Use MCP server subprocess")
    p.add_argument("-q","--query", help="Single research query")
    args = p.parse_args()

    use_mcp = args.mcp

    if args.demo:
        asyncio.run(demo_mode(use_mcp))
    elif args.query:
        result = asyncio.run(run_with_mcp(args.query) if use_mcp else run_standalone(args.query))
        console.print(Markdown(result))
    else:
        asyncio.run(interactive_mode(use_mcp))
