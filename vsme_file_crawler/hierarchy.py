"""
Hierarchy management for vSME File Crawler.

Responsibilities:
- Maintain parent/child relationships of chunks
- Generate chunk paths (0/1/2/…)
- Flatten hierarchy, traverse subtrees, or find ancestors
"""

from typing import Dict, List, Optional
from vsme_file_crawler.models.chunk import UniversalFileChunk


class ChunkHierarchy:
    """
    Maintains in-memory hierarchy of UniversalFileChunk objects.
    """

    def __init__(self):
        # chunk_id -> chunk
        self._chunks: Dict[str, UniversalFileChunk] = {}
        # parent_id -> list of children_ids
        self._children_map: Dict[Optional[str], List[str]] = {}

    # -----------------------------
    # Add / register chunks
    # -----------------------------
    def add_chunk(self, chunk: UniversalFileChunk):
        """
        Add a chunk to the hierarchy.
        """
        self._chunks[chunk.chunk_id] = chunk
        parent_id = chunk.parent_chunk_id
        self._children_map.setdefault(parent_id, [])
        self._children_map[parent_id].append(chunk.chunk_id)

    def add_chunks(self, chunks: List[UniversalFileChunk]):
        for c in chunks:
            self.add_chunk(c)

    # -----------------------------
    # Retrieve children
    # -----------------------------
    def get_children(self, chunk_id: str) -> List[UniversalFileChunk]:
        """
        Return list of child chunks (empty if none)
        """
        child_ids = self._children_map.get(chunk_id, [])
        return [self._chunks[cid] for cid in child_ids]

    # -----------------------------
    # Retrieve parent
    # -----------------------------
    def get_parent(self, chunk_id: str) -> Optional[UniversalFileChunk]:
        """
        Return parent chunk, or None if root
        """
        chunk = self._chunks.get(chunk_id)
        if chunk is None or chunk.parent_chunk_id is None:
            return None
        return self._chunks.get(chunk.parent_chunk_id)

    # -----------------------------
    # Flatten hierarchy
    # -----------------------------
    def flatten(self, root_id: Optional[str] = None, level_first: bool = True) -> List[UniversalFileChunk]:
        """
        Return all chunks under root_id (or all if root_id=None) in a flattened list.
        level_first=True → BFS; level_first=False → DFS
        """
        output: List[UniversalFileChunk] = []
        queue: List[UniversalFileChunk] = []

        if root_id:
            root_chunk = self._chunks.get(root_id)
            if not root_chunk:
                return []
            queue.append(root_chunk)
        else:
            # all top-level chunks (parent=None)
            for cid in self._children_map.get(None, []):
                queue.append(self._chunks[cid])

        while queue:
            current = queue.pop(0) if level_first else queue.pop()
            output.append(current)
            children = self.get_children(current.chunk_id)
            if level_first:
                queue.extend(children)
            else:
                queue.extend(reversed(children))

        return output

    # -----------------------------
    # Get ancestors
    # -----------------------------
    def get_ancestors(self, chunk_id: str) -> List[UniversalFileChunk]:
        """
        Return list of ancestors from parent → root
        """
        ancestors: List[UniversalFileChunk] = []
        current = self._chunks.get(chunk_id)
        while current and current.parent_chunk_id:
            parent = self._chunks.get(current.parent_chunk_id)
            if parent:
                ancestors.append(parent)
            current = parent
        return ancestors[::-1]  # root first

    # -----------------------------
    # Generate tree paths
    # -----------------------------
    def update_paths(self):
        """
        Updates chunk.path for all chunks based on hierarchy (0/1/2/…)
        """
        def _dfs(chunk: UniversalFileChunk, path: List[int]):
            chunk.path = "/".join(map(str, path))
            children = self.get_children(chunk.chunk_id)
            for idx, child in enumerate(children):
                _dfs(child, path + [idx])

        # start from roots
        roots = [self._chunks[cid] for cid in self._children_map.get(None, [])]
        for idx, root in enumerate(roots):
            _dfs(root, [0, idx])  # Level 0 is 0

    # -----------------------------
    # Utility access
    # -----------------------------
    def get_chunk(self, chunk_id: str) -> Optional[UniversalFileChunk]:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> List[UniversalFileChunk]:
        return list(self._chunks.values())
