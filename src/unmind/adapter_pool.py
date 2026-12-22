"""Multi-tenant adapter routing.

A single base model serving many users — each user's per-user LoRA stays
attached to the same `peft` model, and `activate(user_id)` toggles which
one is "live" for the next forward pass. When the pool fills past
`max_size`, the least-recently-used user's adapter is saved + detached
to free GPU memory.

Why this matters: the existing `Runtime` serialises per-user (one active
adapter at a time, swap via on-disk save/load on every user switch).
That works for chatty multi-user demos but the disk round-trip is slow.
`AdapterPool` keeps N adapters resident in GPU memory and toggles the
active one with `peft.set_adapter` — millisecond-scale, not second-scale.

Encapsulation:

  - The pool owns the lifecycle of each tenant's adapter on the peft
    model: load (`add_adapter` + `set_peft_model_state_dict`), activate
    (`set_adapter`), evict (save_pretrained + `delete_adapter`).
  - LRU is tracked via an `OrderedDict` — moving on every activate.
  - The pool does NOT do training itself; callers run their own
    optimizer steps after `activate(user_id)`. This separation keeps
    the pool's responsibility narrow and easily testable with a mock model.

Public API:

  - `add(user_id, *, source_dir=None)` — load this user's adapter into
    the pool. If `source_dir` is given, weights are restored from there;
    otherwise a fresh peft-init adapter is created.
  - `activate(user_id) -> str` — set the model's active adapter to this
    user's. Marks them MRU. Raises `KeyError` if not in the pool.
  - `evict(user_id)` — save + detach. Returns the adapter dir written.
  - `evict_lru()` — `evict(...)` on the LRU entry.
  - `loaded_users` — tuple of currently-loaded user ids, ordered LRU→MRU.
  - `__len__`, `__contains__`, `__iter__` — ergonomic membership queries.

Storage layout: same per-user directory layout as `Runtime` writes, so an
`AdapterPool` and a `Runtime` can interoperate on the same `<root>`.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .storage import adapter_path, validate_name, write_adapter_dir

log = logging.getLogger(__name__)


class AdapterPool:
    """LRU pool of per-user LoRA adapters attached to one peft model."""

    def __init__(
        self,
        model: Any,
        *,
        lora_config: Any,
        max_size: int,
        save_root: Path | str,
    ):
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self.model = model
        self.lora_config = lora_config
        self.max_size = max_size
        self.save_root = Path(save_root)
        # OrderedDict: oldest-first (LRU at index 0). On activate(), we
        # move_to_end so MRU lives at the rightmost position.
        self._loaded: OrderedDict[str, str] = OrderedDict()  # user_id -> adapter_name
        self._adapter_name_by_user: dict[str, str] = {}

    # ---------- introspection ----------

    @property
    def loaded_users(self) -> tuple[str, ...]:
        """Loaded user ids ordered LRU → MRU."""
        return tuple(self._loaded.keys())

    def __len__(self) -> int:
        return len(self._loaded)

    def __contains__(self, user_id: object) -> bool:
        return user_id in self._loaded

    def __iter__(self):
        return iter(self._loaded)

    # ---------- lifecycle ----------

    def add(self, user_id: str, *, source_dir: Path | str | None = None) -> str:
        """Load `user_id`'s adapter into the pool. Returns the adapter name.

        - If the user is already loaded, this is a no-op (returns the
          existing adapter name; LRU position untouched).
        - If `source_dir` is set, weights are restored from there via
          `peft.load_adapter`.
        - Otherwise a fresh peft-init adapter is created in-place.

        Evicts LRU if the pool would exceed `max_size`.
        """
        validate_name(user_id)
        if user_id in self._loaded:
            return self._adapter_name_by_user[user_id]

        if len(self._loaded) >= self.max_size:
            evicted = self.evict_lru()
            log.info("adapter_pool: evicted %s to make room for %s", evicted, user_id)

        adapter_name = self._adapter_name_for(user_id)
        if source_dir is not None:
            # peft's load_adapter attaches weights from disk under the given name.
            self.model.load_adapter(str(Path(source_dir)), adapter_name=adapter_name)
        else:
            self.model.add_adapter(adapter_name, self.lora_config)

        self._loaded[user_id] = adapter_name
        self._adapter_name_by_user[user_id] = adapter_name
        return adapter_name

    def activate(self, user_id: str) -> str:
        """Set this user's adapter as the model's active one. Returns the adapter name.

        Marks the user as MRU. Raises KeyError if the user isn't loaded.
        Callers should `add` first if needed (or use `ensure_active`).
        """
        if user_id not in self._loaded:
            raise KeyError(f"user {user_id!r} is not loaded; call add() first")
        adapter_name = self._adapter_name_by_user[user_id]
        self.model.set_adapter(adapter_name)
        self._loaded.move_to_end(user_id)
        return adapter_name

    def ensure_active(self, user_id: str, *, source_dir: Path | str | None = None) -> str:
        """Add (if needed) + activate. The common per-request path."""
        self.add(user_id, source_dir=source_dir)
        return self.activate(user_id)

    def evict(self, user_id: str) -> Path:
        """Save + detach this user's adapter. Returns the on-disk dir written.

        The save dir is `<save_root>/<user_id>/adapter/` — same layout as
        `storage.adapter_path` so the regular `Runtime` can pick the user
        back up later.
        """
        if user_id not in self._loaded:
            raise KeyError(f"user {user_id!r} is not loaded")
        adapter_name = self._adapter_name_by_user[user_id]

        # Activate it so save_pretrained writes the right weights.
        self.model.set_adapter(adapter_name)
        save_dir = adapter_path(self.save_root, user_id)
        write_adapter_dir(save_dir, self.model, adapter_name=adapter_name)

        self.model.delete_adapter(adapter_name)
        self._loaded.pop(user_id)
        self._adapter_name_by_user.pop(user_id, None)
        return save_dir

    def evict_lru(self) -> str:
        """Evict the least-recently-used user. Returns their user_id."""
        if not self._loaded:
            raise RuntimeError("pool is empty; nothing to evict")
        lru_user = next(iter(self._loaded))
        self.evict(lru_user)
        return lru_user

    def evict_all(self) -> list[str]:
        """Save + detach every loaded user. Useful at shutdown."""
        evicted: list[str] = []
        while self._loaded:
            evicted.append(self.evict_lru())
        return evicted

    # ---------- helpers ----------

    @staticmethod
    def _adapter_name_for(user_id: str) -> str:
        """Collision-free peft adapter name for `user_id`.

        peft adapter names cannot contain every character a user id can (notably
        "."), so those become "_". That alone would map "a.b" and "a_b" to the
        same adapter — one tenant would be served another's weights — so any id
        that had to be altered also gets a digest of the original.
        """
        safe = "".join(c if c.isalnum() or c == "_" else "_" for c in user_id)
        if safe != user_id:
            safe = f"{safe}_{hashlib.sha256(user_id.encode()).hexdigest()[:12]}"
        return f"tenant_{safe}"
