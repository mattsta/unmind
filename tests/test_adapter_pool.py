"""Tests for AdapterPool LRU semantics.

The pool's behaviour is decoupled from any real model — we use a fake
peft model that records calls. End-to-end with peft + a real LoRA happens
in the smoke suite (covered separately).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import pytest

from unmind.adapter_pool import AdapterPool


class _FakePeftModel:
    """Records every peft method call so tests can assert ordering."""

    def __init__(self):
        self.calls: deque[tuple[str, tuple, dict]] = deque()
        self.attached: set[str] = set()
        self.active_adapter: str | None = None

    def add_adapter(self, name, cfg):
        self.calls.append(("add_adapter", (name,), {"cfg": cfg}))
        self.attached.add(name)

    def load_adapter(self, source, adapter_name):
        self.calls.append(("load_adapter", (source, adapter_name), {}))
        self.attached.add(adapter_name)

    def set_adapter(self, name):
        self.calls.append(("set_adapter", (name,), {}))
        self.active_adapter = name

    def delete_adapter(self, name):
        self.calls.append(("delete_adapter", (name,), {}))
        self.attached.discard(name)
        if self.active_adapter == name:
            self.active_adapter = None

    def save_pretrained(self, path, selected_adapters=None):
        self.calls.append(("save_pretrained", (path,), {"selected_adapters": selected_adapters}))
        # Mimic peft writing files under the path.
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "adapter_config.json").write_text("{}")
        (Path(path) / "adapter_model.safetensors").write_bytes(b"\x00")


# ---------- basic invariants ----------


def test_pool_constructor_rejects_zero_max_size(tmp_path):
    with pytest.raises(ValueError, match="max_size"):
        AdapterPool(_FakePeftModel(), lora_config=object(), max_size=0, save_root=tmp_path)


def test_pool_initially_empty(tmp_path):
    pool = AdapterPool(_FakePeftModel(), lora_config=object(), max_size=4, save_root=tmp_path)
    assert len(pool) == 0
    assert pool.loaded_users == ()
    assert "alice" not in pool


def test_pool_add_creates_adapter(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    pool.add("alice")
    assert "alice" in pool
    assert any(c[0] == "add_adapter" for c in fake.calls)
    assert "tenant_alice" in fake.attached


def test_pool_add_idempotent(tmp_path):
    """Adding the same user twice doesn't recreate the adapter."""
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    name1 = pool.add("alice")
    name2 = pool.add("alice")
    assert name1 == name2
    add_calls = [c for c in fake.calls if c[0] == "add_adapter"]
    assert len(add_calls) == 1


def test_pool_add_with_source_dir_uses_load_adapter(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    src = tmp_path / "saved"
    src.mkdir()
    pool.add("alice", source_dir=src)
    assert any(c[0] == "load_adapter" for c in fake.calls)
    assert not any(c[0] == "add_adapter" for c in fake.calls)


# ---------- activate ----------


def test_activate_marks_mru(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    pool.add("alice")
    pool.add("bob")
    pool.add("carol")
    assert pool.loaded_users == ("alice", "bob", "carol")
    pool.activate("alice")
    # alice moves to MRU (rightmost).
    assert pool.loaded_users == ("bob", "carol", "alice")
    assert fake.active_adapter == "tenant_alice"


def test_activate_unknown_raises(tmp_path):
    pool = AdapterPool(_FakePeftModel(), lora_config=object(), max_size=4, save_root=tmp_path)
    with pytest.raises(KeyError):
        pool.activate("nope")


def test_ensure_active_adds_then_activates(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    pool.ensure_active("alice")
    assert "alice" in pool
    assert fake.active_adapter == "tenant_alice"


# ---------- LRU eviction ----------


def test_eviction_drops_lru_when_full(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=2, save_root=tmp_path)
    pool.add("alice")
    pool.add("bob")
    # carol pushes pool past max_size → alice (LRU) gets evicted.
    pool.add("carol")
    assert "alice" not in pool
    assert pool.loaded_users == ("bob", "carol")
    # Evicted user's adapter dir was written to disk.
    assert (tmp_path / "alice" / "adapter" / "adapter_config.json").exists()


def test_eviction_respects_activate_order(tmp_path):
    """Activating bob makes alice the LRU even though bob was added second."""
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=2, save_root=tmp_path)
    pool.add("alice")
    pool.add("bob")
    pool.activate("alice")  # alice now MRU
    pool.add("carol")  # bob is LRU now
    assert "bob" not in pool
    assert "alice" in pool


def test_evict_specific_user(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    pool.add("alice")
    pool.add("bob")
    saved_dir = pool.evict("alice")
    assert saved_dir.exists()
    assert "alice" not in pool


def test_evict_unknown_raises(tmp_path):
    pool = AdapterPool(_FakePeftModel(), lora_config=object(), max_size=4, save_root=tmp_path)
    with pytest.raises(KeyError):
        pool.evict("nope")


def test_evict_lru_when_empty_raises(tmp_path):
    pool = AdapterPool(_FakePeftModel(), lora_config=object(), max_size=4, save_root=tmp_path)
    with pytest.raises(RuntimeError):
        pool.evict_lru()


def test_evict_all_clears_pool(tmp_path):
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    pool.add("alice")
    pool.add("bob")
    evicted = pool.evict_all()
    assert set(evicted) == {"alice", "bob"}
    assert len(pool) == 0


# ---------- adapter naming ----------


def test_adapter_names_never_collide(tmp_path):
    """ "a.b" and "a_b" both sanitise to a_b; sharing one adapter would serve one
    tenant another tenant's weights."""
    fake = _FakePeftModel()
    pool = AdapterPool(fake, lora_config=object(), max_size=4, save_root=tmp_path)
    names = {pool.add(u) for u in ("a_b", "a.b", "a-b")}
    assert len(names) == 3
    assert "tenant_a_b" in names  # ids that need no rewriting stay readable
    assert all("." not in n for n in names)


def test_unsafe_user_id_rejected(tmp_path):
    pool = AdapterPool(_FakePeftModel(), lora_config=object(), max_size=4, save_root=tmp_path)
    with pytest.raises(ValueError, match="invalid user id"):
        pool.add("../other")
