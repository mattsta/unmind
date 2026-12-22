"""Backend abstraction.

Encapsulates library-specific differences (unsloth fast paths vs vanilla
transformers) behind a single Protocol. The runtime never imports unsloth or
transformers directly — it only talks to the selected backend.

Top-level helper:
    from unmind.backends import select_backend
    backend = select_backend(cfg)
    model, tokenizer = backend.model, backend.tokenizer
"""

from unmind.backends.base import Backend
from unmind.backends.factory import (
    BACKENDS,
    BackendRegistry,
    UnsupportedBackendError,
    select_backend,
)

__all__ = [
    "BACKENDS",
    "Backend",
    "BackendRegistry",
    "UnsupportedBackendError",
    "select_backend",
]
