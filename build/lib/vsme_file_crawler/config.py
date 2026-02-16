"""
vSME File Crawler Configuration
- Centralized configuration for all crawler options
- Supports file system paths, cloud storage, parsing rules, and indexing
- Can be extended or overridden via environment variables
"""

import os
from pathlib import Path
from typing import List, Optional, Dict
from pydantic import Field, validator
from pydantic_settings import BaseSettings


class CrawlerConfig(BaseSettings):
    """
    Configuration for vSME File Crawler
    """

    # -----------------------------
    # File / Directory Settings
    # -----------------------------
    root_dir: Path = Field(
        default=Path("data/input2"),
        description="Root directory to start crawling"
    )
    include_extensions: List[str] = Field(
        default_factory=lambda: [".pdf", ".txt", ".docx", ".mp4", ".mp3", ".jpg", ".png", ".md", ".wav", ".log", ".csv", ".xlsx"],
        description="File extensions to include"
    )
    exclude_dirs: List[str] = Field(
        default_factory=lambda: ["node_modules", "__pycache__"],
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
    # -----------------------------
    storage_backend: str = Field("local", description="Storage backend: local | azure_blob | s3")
    storage_root: Path = Field(Path("data/storage2"), description="Root path for storing chunks")
    registry_file: Path = Field(Path("data/file_registry.json"), description="File to store registry JSON")

    # -----------------------------
    # Indexing / Embeddings
    # -----------------------------
    enable_embeddings: bool = True
    embedding_model: Optional[str] = Field("development", env="AZURE_EMBEDDING_DEPLOYMENT")
    vector_store: str = Field("cosmosdb", description="Vector store backend: cosmosdb | pinecone | faiss")

    # -----------------------------
    # Logging / Debug
    # -----------------------------
    log_level: str = Field("INFO", description="Logging level: DEBUG | INFO | WARNING | ERROR")
    save_raw: bool = Field(True, description="Save raw parsed content along with chunks")

    # -----------------------------
    # Cloud / Azure Specific
    # -----------------------------
    # azure_blob_connection_str: Optional[str] = Field(None, env="AZURE_BLOB_CONNECTION")
    cosmos_endpoint: Optional[str] = Field(None, env="COSMOS_ENDPOINT")
    cosmos_key: Optional[str] = Field(None, env="COSMOS_KEY")
    cosmos_database: Optional[str] = Field(None, env="COSMOS_DATABASE")
    cosmos_index_container: Optional[str] = Field(None, env="COSMOS_INDEX_CONTAINER")
    cosmos_metadata_container: Optional[str] = Field(None, env="COSMOS_METADATA_CONTAINER")
    app_environment: Optional[str] = Field("development", env="APP_ENVIRONMENT")

    azure_openai_key: Optional[str] = Field(None, env="AZURE_OPENAI_KEY")
    azure_openai_api_base: Optional[str] = Field(None, env="AZURE_OPENAI_API_BASE")
    azure_openai_service_id: Optional[str] = Field(None, env="AZURE_OPENAI_SERVICE_ID")
    azure_openai_deployment: Optional[str] = Field(None, env="AZURE_OPENAI_DEPLOYMENT")
    azure_openai_endpoint: Optional[str] = Field(None, env="AZURE_OPENAI_ENDPOINT")
    azure_embedding_deployment: Optional[str] = Field(None, env="AZURE_EMBEDDING_DEPLOYMENT")

    # -----------------------------
    # File Metadata Defaults
    # -----------------------------
    topic: Optional[str] = Field(
        default=None, description="Top-level topic assigned to parsed files"
    )
    sub_topic: Optional[str] = Field(
        default=None, description="Sub-topic for organizing parsed content"
    )
    level: int = Field(
        default=0, description="Default hierarchical level for parser"
    )

    file_name: Optional[str] = Field(
        default=None, description="Default file name (overridden per file)"
    )
    file_type: Optional[str] = Field(
        default=None, description="Default file type (overridden per file)"
    )
    file_size: Optional[int] = Field(
        default=None, description="Default file size in bytes (overridden per file)"
    )

    env: str = Field(
        default="dev", description="Environment: dev | prod"
    )

    # -----------------------------
    # Validators
    # -----------------------------
    @validator("root_dir", "storage_root")
    def validate_paths(cls, v: Path):
        if not v.exists():
            v.mkdir(parents=True, exist_ok=True)
        return v

    @validator("include_extensions", each_item=True)
    def validate_extensions(cls, v: str):
        if not v.startswith("."):
            raise ValueError(f"Invalid file extension: {v}")
        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton instance for global import
CONFIG = CrawlerConfig()
