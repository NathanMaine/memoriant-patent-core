# memoriant-patent-core

<p align="center">
  <a href="https://pypi.org/project/memoriant-patent-core/"><img src="https://img.shields.io/pypi/v/memoriant-patent-core?cacheBust=1" alt="PyPI" /></a>
  <a href="https://pypi.org/project/memoriant-patent-core/"><img src="https://img.shields.io/pypi/pyversions/memoriant-patent-core?cacheBust=1" alt="Python" /></a>
  <img src="https://img.shields.io/github/actions/workflow/status/NathanMaine/memoriant-patent-core/test.yml" alt="Tests" />
  <img src="https://img.shields.io/badge/coverage-100%25-brightgreen" alt="Coverage" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License" />
</p>

AI-powered patent workflow library: prior art search, novelty analysis, and application drafting for provisional, non-provisional, and PCT filings.

<!-- current-status:start -->
## Current status

Last update applied: 2026-12-27.

**Changed in this update**

- The language model runs on your own OpenAI-compatible server (Ollama on this machine by default). Claude is used only if you choose it.
- A model that cannot be reached, or replies without an answer, is now an error. Before, it could show up as a patent finding or a placeholder draft.
- Drafting reads more of what local models write: Markdown headings, list-style claims and several embodiment layouts.
- Removed personal paths, network addresses and contact details, corrected the security reporting note, and updated `.gitignore`.

**Checked**

- Python 3.12 on macOS (Apple silicon): a clean install and 759 tests pass.
- With Llama 3.1 8B Instruct (Q4_K_M) on Ollama, each of the three drafters read as many claims and embodiments as the model wrote.

**Known issues**

- A numbered claim or embodiment header that cannot be read fails the whole draft. Run it again.
- If `OPENAI_ORG_ID` or `OPENAI_PROJECT_ID` is set in your shell, it is sent to your local server too.

**Not checked**

- LM Studio, vLLM, the Claude option, and the analyzers against a live model.
<!-- current-status:end -->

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

The language model runs on your own server, Ollama on this machine by default
(`ollama pull llama3.1:8b`). See [Use your own local AI](#use-your-own-local-ai).

```python
import asyncio
import os

from memoriant_patent_core import (
    OpenAICompatProvider,
    PatentPipeline,
    ProvisionalDrafter,
    SearchAggregator,
)
from memoriant_patent_core.analysis.novelty import NoveltyAnalyzer
from memoriant_patent_core.search.patentsview import PatentsViewProvider


async def main():
    provider = OpenAICompatProvider()  # reads LLM_BASE_URL and LLM_MODEL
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
    if result.error:
        print(f"Error: {result.error}")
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
- **LLM Agnostic**: local OpenAI-compatible servers (Ollama by default, vLLM, LM Studio); Claude as an opt-in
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
from memoriant_patent_core import Claim, OpenAICompatProvider
from memoriant_patent_core.analysis.novelty import NoveltyAnalyzer

provider = OpenAICompatProvider()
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

## Use your own local AI

`OpenAICompatProvider()` talks to any OpenAI-compatible server. Choose it with
environment variables (see `.env.example`):

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3.1:8b"
```

or pass the same values in code:

```python
from memoriant_patent_core import OpenAICompatProvider

provider = OpenAICompatProvider(base_url="http://localhost:11434/v1", model="llama3.1:8b")
```

| Server | `LLM_BASE_URL` | `LLM_MODEL` |
|---|---|---|
| Ollama (default) | `http://localhost:11434/v1` | a name from `ollama list` |
| LM Studio | `http://localhost:1234/v1` | the model id LM Studio shows |
| vLLM | `http://localhost:8000/v1` | the model you served |

To use a server on another machine on your network, put its address in the URL,
for example `http://<ai-server-ip>:11434/v1`. Ollama needs `OLLAMA_HOST=0.0.0.0`
on that machine, and LM Studio and vLLM must also be set to listen on the
network. These servers have no authentication by default, so use trusted
networks only: invention disclosures are sensitive. `LLM_API_KEY` is only needed
if your server asks for one. No CORS setting is needed for this library.

Patent prompts are long. Ollama cuts off input that exceeds its context window
without an error, so raise it on the server with `OLLAMA_CONTEXT_LENGTH` if your
disclosures or prior art are large. Small models also follow the requested
output format less reliably: check every result's status. In testing, an 8B
model called a claim anticipated while listing an element the reference lacked,
so do not rely on a small model's verdicts.

If the model cannot be reached or gives no answer, analyzers and drafters raise
`LLMCallError` instead of recording a finding or writing a placeholder draft.
Drafters also raise it when a reply lacks a title, a detailed description or,
for non-provisional and PCT filings, claims.

Prior art search calls public patent APIs over the internet with your query text,
whichever model you use.

### Claude (optional, cloud)

Used only if you construct it. Your text is sent to Anthropic.

```python
from memoriant_patent_core import ClaudeProvider

provider = ClaudeProvider(api_key="sk-ant-...", model="claude-opus-4-5")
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
