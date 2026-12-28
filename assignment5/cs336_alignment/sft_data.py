from __future__ import annotations

import json
import os
import random

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase
from xopen import xopen

ALPACA_SFT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{response}"
)


class PackedSFTDataset(Dataset):
    """Packed constant-length instruction-tuning dataset for causal LM training."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | os.PathLike,
        seq_length: int,
        shuffle: bool,
    ) -> None:
        self.seq_length = seq_length

        documents: list[str] = []
        with xopen(dataset_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                formatted = ALPACA_SFT_TEMPLATE.format(
                    instruction=record["prompt"],
                    response=record["response"],
                )
                documents.append(formatted)

        if shuffle:
            random.shuffle(documents)

        eos_id = tokenizer.eos_token_id
        all_token_ids: list[int] = []
        for doc in documents:
            doc_ids = tokenizer.encode(doc, add_special_tokens=True)
            all_token_ids.extend(doc_ids)
            if eos_id is not None:
                all_token_ids.append(eos_id)

        num_chunks = (len(all_token_ids) - 1) // seq_length
        self._tokens = torch.tensor(
            all_token_ids[: num_chunks * seq_length + 1], dtype=torch.long
        )
        self._num_chunks = num_chunks

    def __len__(self) -> int:
        return self._num_chunks

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0:
            idx += self._num_chunks
        if idx < 0 or idx >= self._num_chunks:
            raise IndexError(idx)
        start = idx * self.seq_length
        end = start + self.seq_length
        return {
            "input_ids": self._tokens[start:end],
            "labels": self._tokens[start + 1 : end + 1],
        }


def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Return a DataLoader iterating one epoch over the dataset."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
