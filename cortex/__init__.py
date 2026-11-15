"""CortexAI — grounded document Q&A with hybrid retrieval and citation checks."""

from .version import __version__
from .config import Settings
from .models import Chunk
from .retrieval import LocalIndex, QdrantIndex, chunks, embed
from .pipeline import build_graph

__all__ = [
    "__version__",
    "Settings",
    "Chunk",
    "LocalIndex",
    "QdrantIndex",
    "chunks",
    "embed",
    "build_graph",
]
