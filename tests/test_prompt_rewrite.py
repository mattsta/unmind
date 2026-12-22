"""Tests for reverse-loop prompt rewriting.

The pure helpers — `_extract_rewrite` and the fallback paths of
`rewrite_message` — are testable without a model. End-to-end behaviour
(does the rewrite actually improve responses?) is empirical work for the
benchmark suite; here we lock in the contract:

  - common preambles get stripped;
  - quote wrappers get stripped;
  - empty / runaway rewrites fall back to the original;
  - exceptions during generate fall back to the original.
"""

from __future__ import annotations

import pytest

from unmind.prompt_rewrite import _extract_rewrite, rewrite_message

# ---------- _extract_rewrite ----------


def test_extract_strips_common_preambles():
    assert _extract_rewrite("Rewrite: Hello world") == "Hello world"
    assert _extract_rewrite("Rewritten: Hello world") == "Hello world"
    assert _extract_rewrite("Rewritten message: Hello world") == "Hello world"
    assert _extract_rewrite("Here's the rewrite: Hello world") == "Hello world"
    assert _extract_rewrite("Here is the rewrite: Hello world") == "Hello world"


def test_extract_case_insensitive_preamble():
    assert _extract_rewrite("REWRITE: hi") == "hi"
    assert _extract_rewrite("rewritten: hi") == "hi"


def test_extract_strips_wrapping_quotes():
    assert _extract_rewrite('"Hello world"') == "Hello world"
    assert _extract_rewrite("'Hello world'") == "Hello world"


def test_extract_preserves_interior_quotes():
    """Strip only matched outer pairs, not inner quotes."""
    assert _extract_rewrite('"He said "hi""') == 'He said "hi"'


def test_extract_unmatched_quotes_left_alone():
    assert _extract_rewrite('"Hello world') == '"Hello world'
    assert _extract_rewrite("Hello world'") == "Hello world'"


def test_extract_strips_whitespace():
    assert _extract_rewrite("  Hello  \n") == "Hello"


def test_extract_handles_empty():
    assert _extract_rewrite("") == ""
    assert _extract_rewrite("   ") == ""


def test_extract_no_known_pattern_returns_as_is():
    assert _extract_rewrite("Just plain text") == "Just plain text"


# ---------- rewrite_message fallbacks ----------


class _FakeModel:
    """Minimal stand-in for a HF model: device attribute + generate method.

    We control `generate`'s output through the fixture-passed `output_text`.
    """

    def __init__(self, output_text: str | None = None, raises: Exception | None = None):
        import torch

        self.device = torch.device("cpu")
        self._output_text = output_text
        self._raises = raises

    def generate(self, **kwargs):
        if self._raises is not None:
            raise self._raises
        # Build a tensor that decodes to <prompt> + <output>.
        # The runtime slice past prompt_tokens uses the input length; we
        # pad the right side with the encoded output.
        import torch

        input_ids = kwargs["input_ids"]
        out_ids = self._tokenizer_ref.encode(self._output_text or "", add_special_tokens=False)
        out_tensor = torch.tensor(out_ids, dtype=input_ids.dtype, device=input_ids.device)
        full = torch.cat([input_ids[0], out_tensor], dim=0).unsqueeze(0)
        return full


@pytest.fixture
def tokenizer():
    """Use the SmolLM tokenizer — small download, real chat template.

    Marked module-level via lru_cache equivalence: pytest's fixture cache
    keeps it across tests, so we pay the load cost once."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


@pytest.mark.smoke
def test_rewrite_message_returns_extracted_text(tokenizer):
    fake = _FakeModel(output_text="Rewritten: clarified prompt")
    fake._tokenizer_ref = tokenizer

    out = rewrite_message(fake, tokenizer, "vague")
    assert out == "clarified prompt"


@pytest.mark.smoke
def test_rewrite_message_falls_back_on_empty(tokenizer):
    fake = _FakeModel(output_text="")
    fake._tokenizer_ref = tokenizer

    out = rewrite_message(fake, tokenizer, "original message")
    assert out == "original message"


@pytest.mark.smoke
def test_rewrite_message_falls_back_on_runaway(tokenizer):
    """If the rewrite is way longer than the original, reject it."""
    long_text = "x" * 500
    fake = _FakeModel(output_text=long_text)
    fake._tokenizer_ref = tokenizer

    out = rewrite_message(fake, tokenizer, "short", max_growth_factor=2.0)
    assert out == "short"


@pytest.mark.smoke
def test_rewrite_message_falls_back_on_exception(tokenizer):
    fake = _FakeModel(raises=RuntimeError("CUDA OOM"))
    fake._tokenizer_ref = tokenizer

    out = rewrite_message(fake, tokenizer, "original")
    assert out == "original"


@pytest.mark.smoke
def test_rewrite_message_passes_through_empty_input(tokenizer):
    """Empty input → return empty without invoking the model."""
    fake = _FakeModel(raises=RuntimeError("should not be called"))
    fake._tokenizer_ref = tokenizer

    out = rewrite_message(fake, tokenizer, "")
    assert out == ""
