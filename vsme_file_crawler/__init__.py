"""
vSME File Crawler - Universal file processing and semantic search

A production-grade package for crawling, parsing, indexing, and searching
files with support for multiple formats (text, PDF, audio, video, images).

Quick Start:
    from vsme_file_crawler import LocalCrawler
    
    crawler = LocalCrawler()
    crawler.crawl()
    crawler.export_registry()

Or use CLI:
    vsme-crawl --root-dir /path/to/files
    vsme-index --storage-root /path/to/chunks
    vsme-search --query "your search query"
"""

from .__version__ import __version__, __version_info__
from .local_crawler import LocalCrawler
from .local_indexer import LocalIndexer, CosmosIndexer
from .config import CrawlerConfig
from .file_registry import PromptChunkRegistry, Prompt, Chunk

__all__ = [
    "__version__",
    "__version_info__",
    "LocalCrawler",
    "LocalIndexer",
    "CosmosIndexer",
    "CrawlerConfig",
    "PromptChunkRegistry",
    "Prompt",
    "Chunk",
]
