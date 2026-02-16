# vSME Universal File Crawler and Chat Agent

## Overview

The vSME Universal File Crawler and Chat Agent provides an end-to-end framework for building a Virtual Subject Matter Expert capable of reading file systems, indexing structured and unstructured content, and answering user queries with contextual citations. The system integrates local crawling, chunking, embeddings, FAISS semantic search, prompt templating, multi-step reasoning, and Azure OpenAI-based generative responses.

This module is designed for enterprise-grade knowledge retrieval, compliance documentation support, customer service automation, and internal operational intelligence.

## Key Capabilities

### File System Perception

* Scans nested directory structures.
* Extracts PDF, text, image, audio, and video metadata.
* Generates structured JSONL chunks for storage and indexing.

### Memory Router

* Organizes knowledge into namespaced memory packs.
* Supports hierarchical content addressing.
* Enables lineage tracking across multiple chunk sources.

### Prompt Engine

* Versioned and template-driven prompts.
* Multi-step chained reasoning using sequential conversation states.
* Supports domain specialization and contextual constraints.

### Semantic Search

* Uses Azure Foundry Embeddings for vector generation.
* Stores vectors in FAISS for fast similarity search.
* Provides range-based metadata such as page numbers or timestamps.

### Azure OpenAI Chat Integration

* Processes queries with system and user messages.
* Produces contextual answers using retrieved file-based evidence.
* Ensures strict grounding via context-only reasoning constraints.

### Result Lineage and DAG Tracing

* Creates dependency chains showing how the final answer is assembled.
* Enables auditability through structured reference paths.

### Output Synthesis Stubs

* Extensible hooks for text-to-speech and visualization.
* Ready for integration with workflow tools and knowledge portals.

## Architecture

The framework consists of six layers:

1. Crawler
   Walks through the file system and extracts structured chunks.

2. Registry
   Stores metadata for all scanned content.

3. Indexer
   Converts chunks into embeddings and maintains a FAISS index.

4. Retriever
   Executes semantic search queries and returns the top relevant chunks.

5. Prompt Engine
   Chains system prompts, user prompts, and context-enforced templates.

6. Chat Agent
   Integrates retrieval with Azure OpenAI chat completions for grounded responses.

Each layer functions independently but is optimized to work cohesively within the full vSME pipeline.

## Setup

Install the required dependencies:

```
pip install -r requirements.txt
```

Ensure environment variables for Azure OpenAI endpoint and keys are configured via the provided settings module.

## Crawling the File System

```
from vsme_file_crawler.local_crawler import LocalCrawler

crawler = LocalCrawler()
crawler.crawl()
crawler.export_registry()
```

This produces chunked JSON files under the designated storage directory.

## Indexing Content

```
from vsme_file_crawler.local_indexer import LocalIndexer
from vsme_file_crawler.azure_foundry_embedding import azure_foundry_embedding_function

embedder = azure_foundry_embedding_function()

indexer = LocalIndexer(
    index_path="local/faiss.index",
    metadata_path="local/chunks.jsonl",
    embedding_func=embedder,
    embedding_dim=3072
)

chunks = load_all_chunks("data/storage")
indexer.index_chunks(chunks)
```

## Querying with Retrieval-Augmented Generation

```
query = "how to apply for refund in airline"
results = indexer.search(query, top_k=3)
```

These results are then passed to the Prompt Engine.

## Prompt Chaining Workflow

```
from vsme_file_crawler.prompt_engine import Prompt

p1 = Prompt("You are a tax expert. Answer with citations.")
res1 = p1("Explain GST for restaurants in India.")

p2 = Prompt("Summarize in 4 bullets.")
res2 = res1.next(p2, res1.response)
```

The system maintains lineage, enabling inspection of intermediate steps.

## Context-Grounded QA Example

```
context = build_context(results)
c1 = Prompt(system_template_with_context)
response = c1(query)
```

Responses always remain grounded in file-system context and follow the defined constraints.

## Recommended Usage Patterns

* Use the crawler to prepare the file-based knowledge store.
* Index content immediately after scanning to maintain vector consistency.
* Apply chained prompts for complex reasoning tasks.
* Prefer contextual constraints in high-compliance environments.
* Validate that all answers refer to file-based ranges.

## Extensibility

The system can be extended to support:

* Additional file formats
* Custom chunking strategies
* Fine-tuned embedding models
* Graph-based knowledge routing
* Multilingual retrieval and response synthesis

## Compliance and Auditability

All outputs provide:

* Source references
* File paths
* Range locations
* Full lineage traces

This ensures transparency and verifiability for operational and regulatory environments within FCTG.

---
