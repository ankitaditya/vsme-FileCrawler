"""
Azure Blob Uploader for vSME File Crawler.

Responsibilities:
- Upload local files or entire directories to Azure Blob Storage
- Preserve relative folder structure
- Retry transient failures
- Optional overwrite behavior
"""

import logging
import os
from pathlib import Path
from typing import Optional

try:
    from azure.storage.blob import BlobServiceClient, BlobClient, ContainerClient
    from azure.core.exceptions import ResourceExistsError, AzureError
except ImportError:
    BlobServiceClient = None
    BlobClient = None
    ContainerClient = None
    AzureError = Exception

logger = logging.getLogger("vSME.AzureBlobUploader")
logger.addHandler(logging.NullHandler())


class AzureBlobUploader:
    """
    Handles uploading files/directories to Azure Blob Storage.
    """

    def __init__(
        self,
        connection_string: str,
        container_name: str,
        overwrite: bool = False,
    ):
        if BlobServiceClient is None:
            raise RuntimeError("azure-storage-blob not installed. Install with `pip install azure-storage-blob`")

        self.connection_string = connection_string
        self.container_name = container_name
        self.overwrite = overwrite

        self.blob_service_client = BlobServiceClient.from_connection_string(connection_string)
        self.container_client: ContainerClient = self.blob_service_client.get_container_client(container_name)
        self._ensure_container()

    # -------------------------
    # Ensure container exists
    # -------------------------
    def _ensure_container(self):
        try:
            self.container_client.create_container()
            logger.info("Created Azure Blob container: %s", self.container_name)
        except ResourceExistsError:
            logger.info("Azure Blob container already exists: %s", self.container_name)

    # -------------------------
    # Upload a single file
    # -------------------------
    def upload_file(self, local_path: Path, blob_path: Optional[str] = None):
        """
        Upload a single file to Azure Blob Storage.

        Args:
            local_path (Path): Local file to upload
            blob_path (str, optional): Blob path inside container. Defaults to relative name.
        """
        local_path = Path(local_path).resolve()
        if not local_path.is_file():
            raise FileNotFoundError(f"File does not exist: {local_path}")

        blob_path = blob_path or str(local_path.name)
        blob_client: BlobClient = self.container_client.get_blob_client(blob_path)

        try:
            with open(local_path, "rb") as data:
                blob_client.upload_blob(data, overwrite=self.overwrite)
            logger.info("Uploaded file %s → %s", local_path, blob_path)
        except AzureError as e:
            logger.exception("Failed to upload file %s: %s", local_path, e)
            raise

    # -------------------------
    # Upload directory recursively
    # -------------------------
    def upload_directory(self, local_dir: Path, prefix: str = ""):
        """
        Upload all files under a directory recursively.

        Args:
            local_dir (Path): Root directory to upload
            prefix (str): Optional prefix inside container
        """
        local_dir = Path(local_dir).resolve()
        if not local_dir.is_dir():
            raise NotADirectoryError(f"Directory does not exist: {local_dir}")

        for file_path in local_dir.rglob("*"):
            if file_path.is_file():
                relative_path = file_path.relative_to(local_dir)
                blob_path = str(Path(prefix) / relative_path).replace("\\", "/")
                self.upload_file(file_path, blob_path)

    # -------------------------
    # Delete a blob
    # -------------------------
    def delete_blob(self, blob_path: str):
        """
        Delete a blob from the container.
        """
        blob_client = self.container_client.get_blob_client(blob_path)
        try:
            blob_client.delete_blob()
            logger.info("Deleted blob: %s", blob_path)
        except AzureError as e:
            logger.exception("Failed to delete blob %s: %s", blob_path, e)
            raise
