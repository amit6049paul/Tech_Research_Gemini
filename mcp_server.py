#!/usr/bin/env python3
"""
mcp_server.py — MCP Server (launched as subprocess by main.py)
Exposes the five research tools over the stdio MCP protocol.
Run standalone to test:  python mcp_server.py
"""
import asyncio, sys, os
sys.path.insert(0, os.path.dirname(__file__))

from mcp.server.fastmcp import FastMCP
from tools import scrape_url, add_to_kb, search_kb, fetch_hn, kb_stats

mcp = FastMCP("ResearchServer")

# Register each tool with a docstring that Gemini will read as the description

@mcp.tool()
async def scrape_url_tool(url: str, extract_links: bool = False) -> str:
    """Scrape any webpage with Playwright (handles JS). Returns title + clean text."""
    return await scrape_url(url, extract_links)

@mcp.tool()
def add_to_kb_tool(content: str, source_url: str, title: str = "", tags: str = "") -> str:
    """Chunk and index content into the RAG vector store for later semantic search."""
    return add_to_kb(content, source_url, title, tags)

@mcp.tool()
def search_kb_tool(query: str, n: int = 5) -> str:
    """Semantic search over indexed documents. Returns ranked snippets with source URLs."""
    return search_kb(query, n)

@mcp.tool()
async def fetch_hn_tool(feed: str = "topstories", limit: int = 8, min_score: int = 0) -> str:
    """Fetch live Hacker News stories (no API key). feed: topstories|newstories|beststories"""
    return await fetch_hn(feed, limit, min_score)

@mcp.tool()
def kb_stats_tool() -> str:
    """Return knowledge base statistics: total chunks, documents indexed, tags."""
    return kb_stats()

if __name__ == "__main__":
    print("🚀 ResearchServer MCP ready", file=sys.stderr)
    mcp.run(transport="stdio")
