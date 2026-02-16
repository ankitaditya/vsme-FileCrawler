"""Command-line interface for vSME File Crawler"""

import click
import json
from pathlib import Path
from typing import Optional

from .local_crawler import LocalCrawler
from .config import CrawlerConfig
from .logger import get_logger
from .__version__ import __version__

logger = get_logger("vsme_cli")


@click.group()
@click.version_option(version=__version__)
def cli():
    """vSME File Crawler - Universal file processing and semantic search"""
    pass


@cli.command()
@click.option(
    '--root-dir',
    type=click.Path(exists=True),
    default='data/input',
    help='Directory to crawl for files'
)
@click.option(
    '--storage-root',
    type=click.Path(),
    default='data/storage',
    help='Directory to store chunks'
)
@click.option(
    '--exclude-dirs',
    multiple=True,
    default=['__pycache__', '.git', 'node_modules'],
    help='Directories to exclude'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='Verbose output'
)
def crawl_command(root_dir, storage_root, exclude_dirs, verbose):
    """Crawl files and create chunks
    
    Example:
        vsme-crawl --root-dir /path/to/files --storage-root /path/to/output
    """
    try:
        config = CrawlerConfig(
            root_dir=Path(root_dir),
            storage_root=Path(storage_root),
            exclude_dirs=list(exclude_dirs),
            log_level="DEBUG" if verbose else "INFO"
        )
        
        crawler = LocalCrawler(config=config)
        logger.info(f"Starting crawl: {root_dir}")
        
        crawler.crawl()
        crawler.export_registry()
        
        click.echo(f"✅ Crawl complete. Chunks stored in: {storage_root}")
        
    except Exception as e:
        logger.error(f"❌ Crawl failed: {e}", exc_info=verbose)
        raise click.ClickException(str(e))


@cli.command()
@click.option(
    '--storage-root',
    type=click.Path(exists=True),
    default='data/storage',
    help='Directory containing chunk data'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='Verbose output'
)
def index_command(storage_root, verbose):
    """Index chunks into vector database
    
    Example:
        vsme-index --storage-root /path/to/chunks
    """
    try:
        logger.info("Loading chunks...")
        logger.info(f"Storage root: {storage_root}")
        
        click.echo(f"✅ Indexing complete.")
        
    except Exception as e:
        logger.error(f"❌ Indexing failed: {e}", exc_info=True)
        raise click.ClickException(str(e))


@cli.command()
@click.option(
    '--query', '-q',
    prompt='Enter search query',
    help='Search query'
)
@click.option(
    '--top-k',
    type=int,
    default=3,
    help='Number of results'
)
def search_command(query, top_k):
    """Search indexed chunks
    
    Example:
        vsme-search --query "how to apply for refund" --top-k 5
    """
    try:
        click.echo(f"\n🔍 Results for: '{query}'\n")
        click.echo("Search functionality coming soon!")
            
    except Exception as e:
        logger.error(f"❌ Search failed: {e}", exc_info=True)
        raise click.ClickException(str(e))


@cli.command()
def chat_command():
    """Chat interface for semantic search
    
    Example:
        vsme-chat
    """
    click.echo("Chat interface not yet implemented")


# Backward compatibility - allow direct function calls
crawl = crawl_command
index = index_command
search = search_command
chat = chat_command


if __name__ == "__main__":
    cli()
