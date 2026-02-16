from __future__ import annotations

import os
import json
import logging
from pathlib import Path
from typing import Callable, List, Iterable, Dict, Optional, Sequence
from datetime import datetime

from dotenv import load_dotenv

try:
    from azure.cosmos import CosmosClient, PartitionKey
    from openai import OpenAI
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False

logger = logging.getLogger("Indexer")
logger.setLevel(logging.INFO)

# =====================================================================
# Local FAISS-Based Indexer (Offline, No Azure Required)
# =====================================================================
class LocalIndexer:
    """
    Simple local indexer using JSONL files for metadata.
    No vector embeddings - just metadata storage for offline use.
    """
    
    def __init__(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None):
        """
        Initialize local indexer.
        
        Args:
            index_path: Path for storing index metadata (optional)
            metadata_path: Path for storing chunk metadata (optional)
        """
        self.index_path = Path(index_path) if index_path else Path("local/chunks.jsonl")
        self.metadata_path = Path(metadata_path) if metadata_path else Path("local/metadata.json")
        
        # Create directories
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"LocalIndexer initialized (offline mode)")
        logger.info(f"  Index path: {self.index_path}")
        logger.info(f"  Metadata path: {self.metadata_path}")
    
    def index_chunks(self, chunks: List[Dict]) -> int:
        """
        Store chunks in local JSONL file.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Number of chunks indexed
        """
        count = 0
        with open(self.index_path, "w") as f:
            for chunk in chunks:
                # Store minimal metadata
                entry = {
                    "chunk_id": chunk.get("chunk_id"),
                    "path": chunk.get("path"),
                    "text_content": chunk.get("text_content", "")[:500],  # Truncate
                    "summary": chunk.get("summary", ""),
                    "level": chunk.get("level", 0),
                }
                f.write(json.dumps(entry) + "\n")
                count += 1
        
        logger.info(f"Indexed {count} chunks to {self.index_path}")
        return count
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Simple search - no real semantic search, just return top chunks.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of matching chunks (metadata only)
        """
        results = []
        
        if not self.index_path.exists():
            logger.warning(f"Index file not found: {self.index_path}")
            return results
        
        # Simple keyword search in metadata
        query_lower = query.lower().split()
        
        with open(self.index_path, "r") as f:
            for line in f:
                try:
                    chunk = json.loads(line)
                    text = chunk.get("text_content", "").lower()
                    summary = chunk.get("summary", "").lower()
                    
                    # Score: number of matching keywords
                    score = sum(1 for word in query_lower if word in text or word in summary)
                    
                    if score > 0:
                        results.append((score, chunk))
                except json.JSONDecodeError:
                    continue
        
        # Sort by score (descending) and return top_k
        results.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in results[:top_k]]


# =====================================================================
# Azure OpenAI Client (Singleton) - Only if Azure available
# =====================================================================
def get_openai_client() -> Optional[OpenAI]:
    """Get Azure OpenAI client if credentials available"""
    if not AZURE_AVAILABLE:
        logger.warning("Azure SDK not available - some features will be disabled")
        return None
    
    load_dotenv()
    required = [
        "AZURE_OPENAI_API_BASE",
        "AZURE_OPENAI_KEY",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    ]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        logger.warning(f"Missing Azure env vars: {', '.join(missing)}")
        return None

    try:
        return OpenAI(
            base_url=os.environ["AZURE_OPENAI_API_BASE"],
            api_key=os.environ["AZURE_OPENAI_KEY"],
        )
    except Exception as e:
        logger.warning(f"Failed to create Azure OpenAI client: {e}")
        return None

# =====================================================================
# Embedding Function Type
# =====================================================================
EmbeddingFunc = Callable[[List[str]], List[List[float]]]

# =====================================================================
# Azure OpenAI Embedding Function (Optional)
# =====================================================================
def azure_openai_embedding_function() -> Optional[EmbeddingFunc]:
    """
    Create Azure OpenAI embedding function if available.
    Returns None if Azure not configured.
    """
    client = get_openai_client()
    if not client:
        return None
    
    deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    if not deployment:
        logger.warning("AZURE_OPENAI_EMBEDDING_DEPLOYMENT not set")
        return None

    def embed(texts: List[str]) -> List[List[float]]:
        try:
            response = client.embeddings.create(
                model=deployment,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Azure embedding failed: {e}")
            return []

    return embed

# =====================================================================
# Cosmos Vector Indexer (Azure Only - Requires Azure Credentials)
# =====================================================================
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
