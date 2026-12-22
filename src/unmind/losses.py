"""Loss strategies for TTT updates.

The default loss is **SFT with response masking**: prompt tokens get label=-100
(no gradient), assistant-response tokens are the training target. This matches
the inference objective and avoids the trap of training the model to *predict*
its own user prompts.

Raw next-token-prediction over the whole prompt is also available behind a flag
for ablations.
"""

from dataclasses import dataclass

import torch


@dataclass
class TrainBatch:
    """Pre-tokenized, padded batch ready for forward + loss."""

    input_ids: torch.Tensor  # [B, L]
    labels: torch.Tensor  # [B, L], -100 where masked
    attention_mask: torch.Tensor  # [B, L]


def render_pair_for_sft(
    tokenizer,
    history_ending_in_user: list[dict[str, str]],
    assistant_response: str,
    *,
    complete: bool = True,
) -> tuple[str, str]:
    """Render (history → response) into a (prompt_text, response_text) pair.

    `history_ending_in_user` must end with a user message. We apply the chat
    template with `add_generation_prompt=True` so `prompt_text` ends at the
    assistant role marker. `response_text` is the training target: the reply,
    plus EOS only if it is `complete`. Ending a truncated reply with EOS would
    teach the model to stop mid-sentence.
    """
    prompt_text = tokenizer.apply_chat_template(
        history_ending_in_user,
        tokenize=False,
        add_generation_prompt=True,
    )
    eos = (tokenizer.eos_token or "") if complete else ""
    return prompt_text, assistant_response + eos


def build_sft_batch(
    tokenizer,
    pairs: list[tuple[str, str]],  # (prompt_text, response_text)
    max_length: int,
    device: torch.device | str = "cuda",
) -> TrainBatch:
    """Response-masked batch from `render_pair_for_sft` pairs, used exactly as given."""
    if not pairs:
        raise ValueError("build_sft_batch called with empty pairs")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    all_input_ids: list[list[int]] = []
    all_labels: list[list[int]] = []

    for prompt_text, response_text in pairs:
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]

        full_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + list(response_ids)

        # Truncate from the LEFT so we keep the response intact at the end
        if len(full_ids) > max_length:
            cut = len(full_ids) - max_length
            full_ids = full_ids[cut:]
            labels = labels[cut:]

        all_input_ids.append(full_ids)
        all_labels.append(labels)

    max_len = max(len(x) for x in all_input_ids)
    padded_input: list[list[int]] = []
    padded_labels: list[list[int]] = []
    attention_mask: list[list[int]] = []
    for ids, lbl in zip(all_input_ids, all_labels, strict=True):
        pad_n = max_len - len(ids)
        padded_input.append(ids + [pad_id] * pad_n)
        padded_labels.append(lbl + [-100] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)

    return TrainBatch(
        input_ids=torch.tensor(padded_input, dtype=torch.long, device=device),
        labels=torch.tensor(padded_labels, dtype=torch.long, device=device),
        attention_mask=torch.tensor(attention_mask, dtype=torch.long, device=device),
    )


def build_ntp_batch(
    tokenizer,
    texts: list[str],
    max_length: int,
    device: torch.device | str = "cuda",
) -> TrainBatch:
    """Next-token-prediction over the whole text (`cfg.train.loss="ntp"`).

    Over-long texts are truncated from the LEFT, like `build_sft_batch`: the end
    holds the current turn, which is what this update is meant to learn.
    """
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    encoded = [tokenizer(t, add_special_tokens=True)["input_ids"][-max_length:] for t in texts]
    max_len = max(len(x) for x in encoded)
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    mask: list[list[int]] = []
    for ids in encoded:
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        # mirror input_ids but mask padding for loss
        labels.append(ids + [-100] * pad_n)
        mask.append([1] * len(ids) + [0] * pad_n)
    return TrainBatch(
        input_ids=torch.tensor(input_ids, dtype=torch.long, device=device),
        labels=torch.tensor(labels, dtype=torch.long, device=device),
        attention_mask=torch.tensor(mask, dtype=torch.long, device=device),
    )
