from __future__ import annotations

import os
import logging
from typing import Callable, List, Iterable, Dict, Optional, Sequence
from datetime import datetime

from dotenv import load_dotenv
from azure.cosmos import CosmosClient, PartitionKey
from openai import OpenAI

logger = logging.getLogger("CosmosIndexer")
logger.setLevel(logging.INFO)

# -------------------------------------------------------------
# Azure OpenAI Client (Singleton)
# -------------------------------------------------------------
def get_openai_client() -> OpenAI:
    load_dotenv()
    required = [
        "AZURE_OPENAI_API_BASE",
        "AZURE_OPENAI_KEY",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    ]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise ValueError(f"Missing required env vars: {', '.join(missing)}")

    return OpenAI(
        base_url=os.environ["AZURE_OPENAI_API_BASE"],
        api_key=os.environ["AZURE_OPENAI_KEY"],
    )

# -------------------------------------------------------------
# Embedding Function Type
# -------------------------------------------------------------
EmbeddingFunc = Callable[[List[str]], List[List[float]]]

# -------------------------------------------------------------
# Azure OpenAI Embedding Function
# -------------------------------------------------------------
def azure_openai_embedding_function() -> EmbeddingFunc:
    client = get_openai_client()
    deployment = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]

    def embed(texts: List[str]) -> List[List[float]]:
        response = client.embeddings.create(
            model=deployment,
            input=texts,
        )
        return [item.embedding for item in response.data]

    return embed

# -------------------------------------------------------------
# Cosmos Vector Indexer (No FAISS)
# -------------------------------------------------------------
class CosmosIndexer:
    DEFAULT_BATCH_SIZE = 32

    def __init__(
        self,
        embedding_func: EmbeddingFunc,
        embedding_dim: int,
    ):
        self.embedding_func = embedding_func
        self.embedding_dim = embedding_dim

        # Cosmos config
        self.endpoint = os.environ["COSMOS_ENDPOINT"]
        self.key = os.environ["COSMOS_KEY"]
        self.database_name = os.environ["COSMOS_DATABASE"]
        self.metadata_container_name = os.environ["COSMOS_METADATA_CONTAINER"]

        self.client = CosmosClient(self.endpoint, credential=self.key)
        self.database = self.client.create_database_if_not_exists(
            id=self.database_name
        )

        self.metadata_container = self.database.create_container_if_not_exists(
            id=self.metadata_container_name,
            partition_key=PartitionKey(path="/id"),
        )

        logger.info("Cosmos vector indexer initialized (Azure OpenAI embeddings)")

    # -------------------------------------------------------------
    # Index Chunks
    # -------------------------------------------------------------
    def index_chunks(
        self,
        chunks: Iterable[Dict],
        batch_size: Optional[int] = None,
    ) -> int:
        batch_size = batch_size or self.DEFAULT_BATCH_SIZE
        buffer: List[Dict] = []
        count = 0

        for chunk in chunks:
            buffer.append(chunk)
            if len(buffer) >= batch_size:
                self._process_batch(buffer)
                count += len(buffer)
                buffer = []

        if buffer:
            self._process_batch(buffer)
            count += len(buffer)

        return count

    # -------------------------------------------------------------
    def _process_batch(self, batch: Sequence[Dict]):
        texts = [
            c["text_content"][:8192]
            for c in batch
            if isinstance(c.get("text_content"), str) and c["text_content"].strip()
        ]

        vectors = self.embedding_func(texts)

        for chunk, vector in zip(batch, vectors):
            if len(vector) != self.embedding_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(vector)}"
                )

            doc = {
                "id": chunk.get("id") or os.urandom(16).hex(),
                "vector": vector,
                "chunk": chunk,
                "createdAt": datetime.now().isoformat(),
            }

            self.metadata_container.upsert_item(doc)

    # -------------------------------------------------------------
    # Native Cosmos Vector Search
    # -------------------------------------------------------------
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        query_vector = self.embedding_func([query])[0]

        sql = """
        SELECT TOP @topK
            c.chunk,
            VectorDistance(c.vector, @queryVector) AS score
        FROM c
        ORDER BY VectorDistance(c.vector, @queryVector)
        """

        params = [
            {"name": "@topK", "value": top_k},
            {"name": "@queryVector", "value": query_vector},
        ]

        results = self.metadata_container.query_items(
            query=sql,
            parameters=params,
            enable_cross_partition_query=True,
        )

        return [item["chunk"] for item in results]
