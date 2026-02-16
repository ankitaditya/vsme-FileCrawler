"""
indexer.py

Embeddings + Azure Cosmos DB indexer for vSME File Crawler.

Responsibilities:
- Compute embeddings for chunk.text_content (or chunk.summary)
- Upsert chunk documents into Cosmos DB with embedding metadata and optionally the vector
- Batch and retry operations with exponential backoff
- Provide a pluggable embedding function so you can replace OpenAI with any other provider

Notes:
- This module expects `vsme_file_crawler.config.CrawlerConfig` to provide Cosmos and embedding settings.
- Do NOT hard-code secrets. Provide them via environment variables or config.
"""

from __future__ import annotations
import time
import logging
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from dataclasses import asdict
from vsme_file_crawler.config import CONFIG

try:
    import openai
except Exception:
    openai = None

try:
    from azure.cosmos import CosmosClient, PartitionKey, exceptions as cosmos_exceptions
except Exception:
    CosmosClient = None
    PartitionKey = None
    cosmos_exceptions = None

from vsme_file_crawler.config import CrawlerConfig
from vsme_file_crawler.models.chunk import UniversalFileChunk

logger = logging.getLogger("vSME_indexer")
logger.addHandler(logging.NullHandler())


# -------------------------
# Helpers & Types
# -------------------------
EmbeddingFunc = Callable[[List[str]], List[List[float]]]  # takes list of texts -> list of vectors


def default_openai_embedding_function(model: str) -> EmbeddingFunc:
    """
    Return an embedding function that uses OpenAI's embeddings API.
    Requires `openai` package and OPENAI_API_KEY env var.
    """
    if openai is None:
        raise RuntimeError("openai library not available. Install with `pip install openai` or provide a custom embedding function.")

    def embed(texts: List[str]) -> List[List[float]]:
        # Use batching in case user passes many texts
        resp = openai.Embeddings.create(model=model, input=texts)
        # resp.data is list of objects with .embedding
        return [item["embedding"] for item in resp["data"]]

    return embed


def exponential_backoff_sleep(attempt: int, base: float = 0.5, factor: float = 2.0, jitter: float = 0.1):
    """Sleep with exponential backoff and jitter."""
    wait = base * (factor ** (attempt - 1))
    # add small jitter
    wait = wait * (1.0 + (jitter * (2 * (math.random() - 0.5)) if hasattr(math, "random") else 1.0))
    time.sleep(wait)


# -------------------------
# Indexer Class
# -------------------------


class Indexer:
    """
    Indexer that converts chunks into embeddings and upserts them into Cosmos DB.

    Example usage:
        config = CrawlerConfig.from_json(Path("config.json"))
        indexer = Indexer(config)
        indexer.initialize_cosmos()
        indexer.index_chunks(chunks)
    """

    DEFAULT_BATCH_SIZE = 32
    MAX_RETRIES = 5

    def __init__(self, config: CrawlerConfig, embedding_func: Optional[EmbeddingFunc] = None):
        self.config = config
        # choose embedder
        if embedding_func is not None:
            self.embedding_func = embedding_func
        else:
            if config.enable_embeddings:
                if openai is None:
                    raise RuntimeError("OpenAI SDK not available; either install it or pass a custom embedding_func.")
                self.embedding_func = default_openai_embedding_function(config.embedding_model)
            else:
                self.embedding_func = lambda texts: [[0.0]] * len(texts)  # dummy vectors

        # cosmos client will be set in initialize_cosmos()
        self.cosmos_client = None
        self.database = None
        self.container = None

    # -------------------------
    # Cosmos init
    # -------------------------
    def initialize_cosmos(
        self,
        endpoint: Optional[str] = None,
        key: Optional[str] = None,
        database_name: Optional[str] = None,
        container_name: Optional[str] = None,
        partition_key_path: str = "/root_id",
        throughput: int = 400,
    ):
        """
        Initialize the Cosmos client, database and container. Credentials should be provided
        via parameters or present in the CrawlerConfig.metadata (recommended).
        """
        if CosmosClient is None:
            raise RuntimeError("azure-cosmos SDK not available. Install with `pip install azure-cosmos`.")

        endpoint = endpoint or self.config.metadata.get("cosmos_endpoint")
        key = key or self.config.metadata.get("cosmos_key")
        database_name = database_name or self.config.metadata.get("cosmos_database", "vsme_db")
        container_name = container_name or self.config.metadata.get("cosmos_container", "vsme_chunks")

        if not endpoint or not key:
            raise ValueError("Cosmos endpoint/key must be provided either as args or in config.metadata")

        logger.info("Initializing Cosmos client for database=%s container=%s", database_name, container_name)
        self.cosmos_client = CosmosClient(endpoint, key)
        # create db if not exists
        try:
            self.database = self.cosmos_client.create_database_if_not_exists(id=database_name)
        except Exception as e:
            logger.exception("Failed to create or connect to Cosmos DB database: %s", e)
            raise

        # create container if not exists
        try:
            self.container = self.database.create_container_if_not_exists(
                id=container_name,
                partition_key=PartitionKey(path=partition_key_path),
                offer_throughput=throughput,
            )
        except Exception as e:
            logger.exception("Failed to create or connect to Cosmos DB container: %s", e)
            raise

        logger.info("Cosmos DB initialized and container ready.")

    # -------------------------
    # Indexing API
    # -------------------------
    def index_chunks(self, chunks: Iterable[UniversalFileChunk], batch_size: int = None, store_vector: bool = True) -> int:
        """
        Compute embeddings and upsert chunks to Cosmos.
        Returns number of chunks indexed.

        Behavior:
            - Batches texts for embedding (batch_size)
            - Adds `embedding_id` field to chunk (generated id)
            - Stores full embedding vector under `embedding_vector` if store_vector=True
        """
        batch_size = batch_size or self.DEFAULT_BATCH_SIZE
        queued: List[UniversalFileChunk] = []
        count = 0

        for chunk in chunks:
            queued.append(chunk)
            if len(queued) >= batch_size:
                self._process_batch(queued, store_vector=store_vector)
                count += len(queued)
                queued = []

        if queued:
            self._process_batch(queued, store_vector=store_vector)
            count += len(queued)

        return count

    def _process_batch(self, batch: Sequence[UniversalFileChunk], store_vector: bool):
        # choose text field
        texts = [ (c.summary or c.text_content or "")[:8192] for c in batch ]  # cap input
        # get embeddings
        try:
            embeddings = self.embedding_func(texts)
        except Exception as e:
            logger.exception("Embedding function failed: %s", e)
            raise

        # Validate output shape
        if len(embeddings) != len(batch):
            raise RuntimeError(f"Embedding function returned {len(embeddings)} vectors for {len(batch)} inputs")

        # Upsert into cosmos in a retry loop (per-item upsert to preserve partial success)
        for chunk, emb in zip(batch, embeddings):
            # annotate chunk
            embedding_id = f"emb-{chunk.chunk_id}"
            chunk.embedding_id = embedding_id
            # attach embedding vector if required
            doc = chunk.to_dict()
            if store_vector:
                doc["_embedding_vector"] = emb
                doc["_embedding_dim"] = len(emb)

            self._upsert_item_with_retries(doc)

    # -------------------------
    # Upsert with retries
    # -------------------------
    def _upsert_item_with_retries(self, item: Dict, max_retries: int = None):
        max_retries = max_retries or self.MAX_RETRIES
        attempt = 0
        while True:
            attempt += 1
            try:
                # id is required in Cosmos; ensure unique id field
                if "chunk_id" in item:
                    item["id"] = item["chunk_id"]
                else:
                    item["id"] = item.get("id") or str(time.time())

                # Partition key must exist (we assume root_id is partition key)
                if "root_id" not in item:
                    raise ValueError("item must contain root_id for partitioning in Cosmos")

                self.container.upsert_item(item)
                logger.debug("Upserted item id=%s", item["id"])
                return
            except Exception as e:
                # handle rate-limiting or transient errors
                attempt += 0  # maintain attempt count
                if attempt >= max_retries:
                    logger.exception("Max retries reached while upserting item id=%s: %s", item.get("id"), e)
                    if self.config.continue_on_error:
                        logger.warning("Continuing after failed upsert due to config.continue_on_error=True")
                        return
                    else:
                        raise
                sleep_time = min(10, 2 ** attempt)
                logger.warning("Upsert failed (attempt %s/%s). Retrying in %ss. Error: %s", attempt, max_retries, sleep_time, e)
                time.sleep(sleep_time)

    # -------------------------
    # Query helper (for verification)
    # -------------------------
    def get_chunk_by_id(self, chunk_id: str, partition_key: Optional[str] = None) -> Optional[Dict]:
        """
        Retrieve a stored chunk by chunk_id.
        """
        if self.container is None:
            raise RuntimeError("Cosmos not initialized. Call initialize_cosmos() first.")
        try:
            pk = partition_key or chunk_id.split("-")[0]  # naive fallback
            response = self.container.read_item(item=chunk_id, partition_key=pk)
            return response
        except cosmos_exceptions.CosmosResourceNotFoundError:
            return None

    # -------------------------
    # Misc helpers
    # -------------------------
    def close(self):
        # CosmosClient doesn't require explicit close, but if using other clients, handle here.
        self.cosmos_client = None
        self.database = None
        self.container = None
