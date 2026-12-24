# memoriant-patent-core

<p align="center">
  <a href="https://pypi.org/project/memoriant-patent-core/"><img src="https://img.shields.io/pypi/v/memoriant-patent-core?cacheBust=1" alt="PyPI" /></a>
  <a href="https://pypi.org/project/memoriant-patent-core/"><img src="https://img.shields.io/pypi/pyversions/memoriant-patent-core?cacheBust=1" alt="Python" /></a>
  <img src="https://img.shields.io/github/actions/workflow/status/NathanMaine/memoriant-patent-core/test.yml" alt="Tests" />
  <img src="https://img.shields.io/badge/coverage-100%25-brightgreen" alt="Coverage" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License" />
</p>

AI-powered patent workflow library: prior art search, novelty analysis, and application drafting for provisional, non-provisional, and PCT filings.

## Installation

```bash
pip install memoriant-patent-core
```

With optional extras:

```bash
pip install "memoriant-patent-core[vector]"   # Qdrant vector storage
pip install "memoriant-patent-core[postgres]"  # PostgreSQL/Supabase storage
pip install "memoriant-patent-core[pdf]"       # PDF export via WeasyPrint
pip install "memoriant-patent-core[all]"       # All optional dependencies
```

## Quick Start

```python
import asyncio
import os

from memoriant_patent_core import (
    ClaudeProvider,
    PatentPipeline,
    ProvisionalDrafter,
    SearchAggregator,
)
from memoriant_patent_core.analysis.novelty import NoveltyAnalyzer
from memoriant_patent_core.search.patentsview import PatentsViewProvider


async def main():
    provider = ClaudeProvider(api_key=os.environ.get("ANTHROPIC_API_KEY", "YOUR_ANTHROPIC_KEY"))
    pipeline = PatentPipeline(
        llm_provider=provider,
        search_aggregator=SearchAggregator(
            providers=[PatentsViewProvider(api_key=os.environ["PATENTSVIEW_API_KEY"])]
        ),
        analysis_modules=[NoveltyAnalyzer(provider)],
        drafter=ProvisionalDrafter(provider),
    )

    result = await pipeline.run(
        invention_description="A method for lossless compression of neural network weights using structured sparsity masks.",
    )

    print(f"Stage reached: {result.current_stage}")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    if result.draft_application:
        print(f"Draft title: {result.draft_application.title}")
        print(f"Claims: {len(result.draft_application.claims)}")


asyncio.run(main())
```

A check that had nothing to examine has status `not_checked`, which is not a clearance.
Claim-based checks run in the review stage on the drafted claims. To check your own claims
before drafting, pass `claims=[...]` to `run()`.

## Features

- **Prior Art Search** — USPTO ODP, PatentsView, Semantic Scholar, SerpAPI (Google Patents), semantic vector search
- **AI Analysis** — Novelty, obviousness, claim quality scoring, eligibility assessment, formalities review
- **Application Drafting** — Provisional, non-provisional (utility), PCT with structured claims and specifications
- **Export** — DOCX (python-docx) and PDF (WeasyPrint) with USPTO-compliant formatting
- **LLM Agnostic** — Claude (default), OpenAI-compatible endpoints (Ollama, vLLM, LM Studio)
- **Encrypted Storage** — SQLite (local), Qdrant (vector), PostgreSQL/Supabase, with AES-256 secret storage
- **Pipeline Orchestration** — Full end-to-end workflow with stage re-entry, metrics, and structured logging

## Usage

The examples below run inside an `async` function (each wraps its own here).

### Search

```python
import asyncio
import os

from memoriant_patent_core import SearchAggregator, SearchQuery
from memoriant_patent_core.search.patentsview import PatentsViewProvider


async def search():
    aggregator = SearchAggregator(
        providers=[PatentsViewProvider(api_key=os.environ["PATENTSVIEW_API_KEY"])]
    )
    query = SearchQuery(query="neural network weight compression", max_results=20)
    response = await aggregator.search(query)
    for result in response.results:
        print(result.patent_id, result.title, result.relevance_score)
    return response.results


prior_art = asyncio.run(search())
```

### Analyze

```python
from memoriant_patent_core import Claim, ClaudeProvider
from memoriant_patent_core.analysis.novelty import NoveltyAnalyzer

provider = ClaudeProvider(api_key="sk-ant-...")
claims = [Claim(number=1, type="independent", text="A method comprising pruning weights.")]


async def analyze():
    analyzer = NoveltyAnalyzer(provider)
    result = await analyzer.analyze("A weight compression method.", prior_art, claims=claims)
    print(result.status, result.recommendation)


asyncio.run(analyze())
```

### Draft

```python
from memoriant_patent_core import NonProvisionalDrafter, ProvisionalDrafter


async def make_drafts():
    description = "A weight compression method."
    draft = await ProvisionalDrafter(provider).draft(description, prior_art)
    await NonProvisionalDrafter(provider).draft(description, prior_art)
    return draft


draft = asyncio.run(make_drafts())
```

### Export

`export_pdf` needs the `pdf` extra.

```python
from memoriant_patent_core import export_docx

docx_bytes = export_docx(draft)

with open("application.docx", "wb") as f:
    f.write(docx_bytes)
```

## Configuration

### Claude (default)

```python
from memoriant_patent_core import ClaudeProvider

provider = ClaudeProvider(api_key="sk-ant-...", model="claude-opus-4-5")
```

### Ollama / vLLM / LM Studio (local)

```python
from memoriant_patent_core import OpenAICompatProvider

# Ollama on DGX Spark
provider = OpenAICompatProvider(base_url="http://10.0.4.93:11434/v1", model="qwen2.5:72b")

# LM Studio
provider = OpenAICompatProvider(base_url="http://10.0.4.93:1234/v1", model="your-model")

# vLLM
provider = OpenAICompatProvider(base_url="http://localhost:8000/v1", model="meta-llama/Llama-3-70b")
```

## Command Line

```bash
# Search for prior art
export PATENTSVIEW_API_KEY=your-key
memoriant-patent search "wireless power transfer for medical implants"
memoriant-patent search "adaptive frequency hopping" --format json --max-results 20

# Show version
memoriant-patent version
```

## Related Projects

- [memoriant-patent-platform](https://github.com/NathanMaine/memoriant-patent-platform) — Full platform with FastAPI REST API, Docker Compose, authentication, and web UI
- Memoriant skills plugin — Claude Code skill for in-IDE patent workflows (coming soon)

## Disclaimer

This library is a workflow automation tool. It does not constitute legal advice. Patent applications should be reviewed by a registered patent attorney or agent before filing with the USPTO or any patent office.

## License

MIT License — Copyright (c) 2025 Nathan Maine
