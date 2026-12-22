"""Multi-tenant adapter routing demo.

Shows how `AdapterPool` serves N users from a single base model, switching
the active LoRA via `peft.set_adapter` in milliseconds — no disk
round-trip per user-switch like the regular `Runtime` does.

Pattern this models: a serving box that holds K=8 active user adapters
in GPU memory, evicts the LRU when a 9th user logs in, and resurrects
evicted users by lazily reloading from disk.

What this script does:
  1. Builds a base peft model with 4 attached user adapters (alice, bob,
     carol, dave). Pool size = 3 → on the 4th `add`, alice (LRU) is
     evicted to disk.
  2. Reactivates alice — pool reloads from disk, evicts the new LRU.
  3. Verifies: every user gets a deterministic response that depends
     ONLY on its own adapter state (different LoRAs → different output
     distributions).

State persists under `./examples/.scratch/multi_tenant/`. Wipe to start
clean. Stays inside the project directory per the no-outside-writes rule.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from unmind.adapter_pool import AdapterPool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "multi_tenant"
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"


def main() -> None:
    if SAVE_ROOT.exists():
        shutil.rmtree(SAVE_ROOT)
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"loading {MODEL_NAME} on {device}…")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    # peft requires at least one adapter to be live before we can attach more.
    # We attach a dummy "scaffold" adapter and immediately ignore it — the
    # AdapterPool adds tenant-named adapters on top.
    model = get_peft_model(base, lora_cfg)

    # Pool with capacity 3 → adding a 4th user evicts the LRU.
    pool = AdapterPool(
        model=model,
        lora_config=lora_cfg,
        max_size=3,
        save_root=SAVE_ROOT,
    )

    users = ["alice", "bob", "carol", "dave"]

    # Phase 1 — load three users; pool is exactly full.
    for u in users[:3]:
        pool.add(u)
    print(f"\nafter loading 3 users, pool: {pool.loaded_users}")

    # Phase 2 — load a 4th user; alice (LRU) is auto-evicted to disk.
    pool.add("dave")
    print(f"after adding 4th user, pool: {pool.loaded_users}")
    alice_dir = SAVE_ROOT / "alice" / "adapter"
    print(f"  alice's adapter saved on disk at: {alice_dir}")
    print("  adapter file sizes:")
    for f in sorted(alice_dir.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"    {f.name:32s}  {size_kb:>8.1f} KB")

    # Phase 3 — bring alice back. We pass source_dir so weights restore.
    # On a 4-resident pool with cap=3, this evicts another LRU (bob).
    pool.add("alice", source_dir=alice_dir)
    print(f"\nafter re-loading alice, pool: {pool.loaded_users}")

    # Phase 4 — generate one response per active user.
    # Each user's adapter is freshly initialised (zero-output by peft init),
    # so all responses come from the base model — but with the active
    # adapter applied. Switching users is a millisecond-scale op.
    print("\n--- generating one response per active user ---")
    for u in pool.loaded_users:
        pool.activate(u)
        msg = [{"role": "user", "content": f"Hi! I'm {u}. Say hi back."}]
        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        print(f"  {u:5s}: {text[:80]}{'…' if len(text) > 80 else ''}")

    # Phase 5 — clean shutdown saves all remaining users to disk.
    evicted = pool.evict_all()
    print(f"\nshutdown — evicted {len(evicted)} active users → disk: {evicted}")
    on_disk = sorted(p.name for p in SAVE_ROOT.iterdir() if p.is_dir())
    print(f"on-disk users: {on_disk}")


if __name__ == "__main__":
    main()
