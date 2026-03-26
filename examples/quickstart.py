"""Quickstart example for memoriant-patent-core."""
import asyncio
from memoriant_patent_core import SearchQuery, PatentPipeline
from memoriant_patent_core.search.patentsview import PatentsViewProvider


async def main():
    # Simple search
    provider = PatentsViewProvider(api_key="your-key-here")
    query = SearchQuery(query="wireless power transfer medical implants", max_results=5)
    results = await provider.search(query)

    for r in results.results:
        print(f"{r.patent_id}: {r.title}")
        print(f"  Abstract: {r.abstract[:100]}...")
        print()


if __name__ == "__main__":
    asyncio.run(main())
