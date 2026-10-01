"""Domain exception hierarchy for CortexAI."""
from __future__ import annotations


class CortexError(Exception):
    """Base error for CortexAI operations."""
    code = "CORTEX_ERROR"


class ValidationError(CortexError):
    code = "VALIDATION_ERROR"


class NotFoundError(CortexError):
    code = "NOT_FOUND"


class BackendUnavailableError(CortexError):
    code = "BACKEND_UNAVAILABLE"
