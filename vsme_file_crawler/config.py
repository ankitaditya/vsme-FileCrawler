"""
vSME File Crawler Configuration
- Centralized configuration for all crawler options
- Supports file system paths, cloud storage, parsing rules, and indexing
- Can be extended or overridden via environment variables
- Intelligent defaults work offline without Azure
"""

import os
from pathlib import Path
from typing import List, Optional, Dict
from pydantic import Field, validator
from pydantic_settings import BaseSettings


class CrawlerConfig(BaseSettings):
    """
    Configuration for vSME File Crawler
    
    Configuration Priority (highest to lowest):
    1. Environment variables
    2. .env file
    3. Constructor parameters
    4. Smart defaults (offline-friendly)
    """

    # -----------------------------
    # File / Directory Settings
    # SMART DEFAULTS: Use home directory if not in repo
    # -----------------------------
    root_dir: Path = Field(
        default_factory=lambda: Path.cwd() / "data" / "input" if (Path.cwd() / "data").exists() else Path.home() / ".vsme_crawler" / "data",
        description="Root directory to start crawling"
    )
    include_extensions: List[str] = Field(
        default_factory=lambda: [".pdf", ".txt", ".docx", ".mp4", ".mp3", ".jpg", ".png", ".md", ".wav", ".log", ".csv", ".xlsx"],
        description="File extensions to include"
    )
    exclude_dirs: List[str] = Field(
        default_factory=lambda: ["node_modules", "__pycache__", ".git", ".venv", "venv"],
        description="Directories to skip during crawling"
    )

    # -----------------------------
    # Parsing Options
    # -----------------------------
    text_parser: bool = True
    pdf_parser: bool = True
    audio_parser: bool = True
    video_parser: bool = True
    image_parser: bool = True

    max_chunk_level: int = Field(3, description="Maximum depth of chunking")
    chunk_size: int = Field(1000, description="Approximate characters per chunk for text")
    overlap_size: int = Field(100, description="Overlap characters between chunks")

    # -----------------------------
    # Storage / Registry
    # SMART DEFAULTS: Use home directory for standalone use
    # -----------------------------
    storage_backend: str = Field("local", description="Storage backend: local | azure_blob | s3")
    storage_root: Path = Field(
        default_factory=lambda: Path.cwd() / "data" / "storage" if (Path.cwd() / "data").exists() else Path.home() / ".vsme_crawler" / "storage",
        description="Root path for storing chunks"
    )
    registry_file: Path = Field(
        default_factory=lambda: Path.cwd() / "data" / "file_registry.json" if (Path.cwd() / "data").exists() else Path.home() / ".vsme_crawler" / "file_registry.json",
        description="File to store registry JSON"
    )

    # -----------------------------
    # Indexing / Embeddings
    # OFFLINE-FIRST: Default to FAISS, Azure optional
    # -----------------------------
    enable_embeddings: bool = True
    embedding_model: Optional[str] = Field(None, description="Embedding model name")
    vector_store: str = Field("faiss", description="Vector store backend: faiss (offline) | cosmosdb (Azure)")

    # -----------------------------
    # Logging / Debug
    # -----------------------------
    log_level: str = Field("INFO", description="Logging level: DEBUG | INFO | WARNING | ERROR")
    save_raw: bool = Field(True, description="Save raw parsed content along with chunks")

    # -----------------------------
    # Azure Configuration (OPTIONAL)
    # All Azure fields are optional - use local/FAISS by default
    # Set these only if using Azure services
    # -----------------------------
    # Cosmos DB (optional, for Azure vector storage)
    cosmos_endpoint: Optional[str] = Field(None, env="COSMOS_ENDPOINT", description="Azure Cosmos DB endpoint (optional)")
    cosmos_key: Optional[str] = Field(None, env="COSMOS_KEY", description="Azure Cosmos DB key (optional)")
    cosmos_database: Optional[str] = Field(None, env="COSMOS_DATABASE", description="Azure Cosmos DB database name (optional)")
    cosmos_index_container: Optional[str] = Field(None, env="COSMOS_INDEX_CONTAINER", description="Cosmos container for indexes (optional)")
    cosmos_metadata_container: Optional[str] = Field(None, env="COSMOS_METADATA_CONTAINER", description="Cosmos container for metadata (optional)")
    
    # Azure OpenAI (optional, for Azure embedding)
    azure_openai_key: Optional[str] = Field(None, env="AZURE_OPENAI_KEY", description="Azure OpenAI API key (optional)")
    azure_openai_api_base: Optional[str] = Field(None, env="AZURE_OPENAI_API_BASE", description="Azure OpenAI API base URL (optional)")
    azure_openai_deployment: Optional[str] = Field(None, env="AZURE_OPENAI_DEPLOYMENT", description="Azure OpenAI deployment name (optional)")
    azure_openai_endpoint: Optional[str] = Field(None, env="AZURE_OPENAI_ENDPOINT", description="Azure OpenAI endpoint (optional)")
    azure_embedding_deployment: Optional[str] = Field(None, env="AZURE_EMBEDDING_DEPLOYMENT", description="Azure embedding model deployment (optional)")

    # Environment
    app_environment: str = Field("development", env="APP_ENVIRONMENT", description="Environment: development | production")

    # File Metadata Defaults
    # These are optional and used for organizing parsed content
    topic: Optional[str] = Field(None, description="Top-level topic assigned to parsed files")
    sub_topic: Optional[str] = Field(None, description="Sub-topic for organizing parsed content")
    level: int = Field(0, description="Default hierarchical level for parser")
    file_name: Optional[str] = Field(None, description="Default file name (overridden per file)")
    file_type: Optional[str] = Field(None, description="Default file type (overridden per file)")
    file_size: Optional[int] = Field(None, description="Default file size in bytes (overridden per file)")

    env: str = Field("dev", description="Environment: dev | prod")

    # Validators
    @validator("root_dir", "storage_root")
    def validate_paths(cls, v: Path):
        """Create directories if they don't exist"""
        if not v.exists():
            v.mkdir(parents=True, exist_ok=True)
        return v

    @validator("include_extensions", each_item=True)
    def validate_extensions(cls, v: str):
        """Ensure extensions start with dot"""
        if not v.startswith("."):
            raise ValueError(f"Invalid file extension: {v}")
        return v

    @validator("vector_store")
    def validate_vector_store(cls, v: str):
        """Validate vector store choice"""
        valid_options = ["faiss", "cosmosdb", "pinecone"]
        if v not in valid_options:
            raise ValueError(f"Invalid vector_store: {v}. Must be one of {valid_options}")
        return v

    def is_azure_configured(self) -> bool:
        """Check if Azure credentials are configured"""
        return bool(
            self.cosmos_endpoint and 
            self.cosmos_key and 
            self.cosmos_database
        )

    def is_azure_openai_configured(self) -> bool:
        """Check if Azure OpenAI credentials are configured"""
        return bool(
            self.azure_openai_key and 
            self.azure_openai_api_base and 
            self.azure_openai_deployment
        )

    class Config:
        """Pydantic configuration"""
        env_file = ".env"
        env_file_encoding = "utf-8"
        # Allow environment variable override for all fields
        case_sensitive = False
        # Allow extra fields from .env without error
        extra = "ignore"


# Singleton instance for global import
CONFIG = CrawlerConfig()
