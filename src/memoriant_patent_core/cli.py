"""Memoriant Patent Core — Command Line Interface."""

import argparse
import asyncio
import json
import sys
import structlog

logger = structlog.get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        prog="memoriant-patent",
        description="AI-powered patent workflow: search, analyze, draft, review, export"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Search command
    search_parser = subparsers.add_parser("search", help="Search for prior art")
    search_parser.add_argument("query", help="Invention description or keywords")
    search_parser.add_argument("--providers", nargs="+", default=["patentsview"], help="Search providers")
    search_parser.add_argument("--max-results", type=int, default=10, help="Max results")
    search_parser.add_argument("--format", choices=["json", "table", "markdown"], default="table", help="Output format")

    # Analyze command (placeholder — requires LLM)
    analyze_parser = subparsers.add_parser("analyze", help="Analyze patentability (requires LLM config)")
    analyze_parser.add_argument("description", help="Invention description")

    # Version
    subparsers.add_parser("version", help="Show version")

    args = parser.parse_args()

    if args.command == "version":
        from memoriant_patent_core import __version__
        print(f"memoriant-patent-core {__version__}")
    elif args.command == "search":
        asyncio.run(_run_search(args))
    elif args.command == "analyze":
        print("Analysis requires LLM configuration. Run: memoriant-patent config --help")
    else:
        parser.print_help()


async def _run_search(args):
    """Run patent search from CLI."""
    from memoriant_patent_core.search.patentsview import PatentsViewProvider
    from memoriant_patent_core.search.base import SearchQuery
    import os

    api_key = os.getenv("PATENTSVIEW_API_KEY")
    if not api_key:
        print("Error: PATENTSVIEW_API_KEY environment variable not set")
        print("Get a free key at: https://patentsview.org/apis/purpose")
        sys.exit(1)

    provider = PatentsViewProvider(api_key=api_key)
    query = SearchQuery(query=args.query, max_results=args.max_results)

    try:
        response = await provider.search(query)
    except Exception as e:
        print(f"Search failed: {e}")
        sys.exit(1)

    if response.error:
        print(f"Search failed: {response.error}")
        sys.exit(1)

    if args.format == "json":
        results = [r.model_dump() for r in response.results]
        print(json.dumps(results, indent=2, default=str))
    elif args.format == "markdown":
        for r in response.results:
            print(f"### {r.patent_id}: {r.title}")
            if r.abstract:
                print(f"\n{r.abstract[:200]}...\n")
            print(f"Date: {r.patent_date or ''} | CPC: {', '.join(r.cpc_codes or [])}\n---\n")
    else:  # table
        print(f"{'Patent ID':<15} {'Title':<60} {'Date':<12}")
        print("-" * 87)
        for r in response.results:
            title = (r.title[:57] + "...") if len(r.title) > 60 else r.title
            print(f"{r.patent_id:<15} {title:<60} {str(r.patent_date or ''):<12}")

    print(f"\n{len(response.results)} results from {response.provider} ({response.duration_ms}ms)")


if __name__ == "__main__":
    main()
