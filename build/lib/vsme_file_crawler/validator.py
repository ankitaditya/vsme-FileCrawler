# vsme_file_crawler/utils/validator.py

import json
from pathlib import Path
from typing import Optional, Dict, Any

from jsonschema import Draft7Validator, ValidationError

from .models.chunk import Chunk
from .config import UniversalSchema


class ChunkValidator:
    """
    Validates Chunk objects or raw dictionaries against the UniversalFileChunk schema.

    Usage:
        validator = ChunkValidator()
        validator.assert_valid(chunk)  # raises clean error
    """

    def __init__(self, schema: Optional[Dict[str, Any]] = None):
        self.schema = schema or UniversalSchema.CHUNK_SCHEMA
        self.validator = Draft7Validator(self.schema)

    # ----------------------------------------------------------------------
    # Validate a Chunk dataclass
    # ----------------------------------------------------------------------
    def validate_chunk(self, chunk: Chunk) -> bool:
        """
        Validates a Chunk dataclass instance.
        Returns True if valid, otherwise raises ValidationError.
        """
        data = chunk.to_dict()
        self.validator.validate(data)
        return True

    # ----------------------------------------------------------------------
    # Validate any raw JSON dict
    # ----------------------------------------------------------------------
    def validate_raw_dict(self, data: Dict[str, Any]) -> bool:
        """
        Validates a raw dictionary (already JSON-like).
        """
        self.validator.validate(data)
        return True

    # ----------------------------------------------------------------------
    # Check if chunk is valid without raising
    # ----------------------------------------------------------------------
    def is_valid(self, chunk: Chunk) -> bool:
        """
        Returns True/False instead of raising an exception.
        """
        errors = list(self.validator.iter_errors(chunk.to_dict()))
        return len(errors) == 0

    # ----------------------------------------------------------------------
    # Assert & pretty-print validation issues
    # ----------------------------------------------------------------------
    def assert_valid(self, chunk: Chunk):
        """
        Asserts that a chunk obeys the schema.
        If invalid → raises detailed ValidationError.
        """
        errors = list(self.validator.iter_errors(chunk.to_dict()))
        if not errors:
            return True

        message = self._format_errors(errors)
        raise ValidationError(message)

    # ----------------------------------------------------------------------
    # Save schema to a file (if needed for debugging)
    # ----------------------------------------------------------------------
    def save_schema(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.schema, f, indent=4)

    # ----------------------------------------------------------------------
    # Pretty formatting
    # ----------------------------------------------------------------------
    def _format_errors(self, errors) -> str:
        msgs = []
        for e in errors:
            path = ".".join(str(p) for p in e.path) or "<root>"
            msgs.append(f"[{path}] {e.message}")

        return (
            "\nSCHEMA VALIDATION FAILED\n"
            "--------------------------------------------\n"
            + "\n".join(msgs)
            + "\n--------------------------------------------"
        )
