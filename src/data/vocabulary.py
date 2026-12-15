
"""Vocabulary utilities for image captioning."""

import json
from collections import Counter
from pathlib import Path

from src.data.captions import clean_caption


class Vocabulary:
    """Maps caption words to integer IDs and back."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    START_TOKEN = "<start>"
    END_TOKEN = "<end>"

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq

        # Special tokens always occupy the first four IDs.
        self.word_to_idx = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            self.START_TOKEN: 2,
            self.END_TOKEN: 3,
        }

        self.idx_to_word = {
            idx: word for word, idx in self.word_to_idx.items()
        }

    def __len__(self) -> int:
        """Return the total vocabulary size."""
        return len(self.word_to_idx)

    def build(self, captions: list[list[str]]) -> None:
        """
        Build the vocabulary from training captions.

        captions contains one list of captions per image.
        """
        counter = Counter()

        for image_captions in captions:
            for caption in image_captions:
                cleaned = clean_caption(caption)
                counter.update(cleaned.split())

        # Add words that appear at least min_freq times.
        for word, frequency in sorted(counter.items()):
            if frequency >= self.min_freq and word not in self.word_to_idx:
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word

    def encode(self, caption: str) -> list[int]:
        """Convert a caption into a list of token IDs."""
        cleaned = clean_caption(caption)
        words = cleaned.split()

        tokens = [self.word_to_idx[self.START_TOKEN]]

        for word in words:
            idx = self.word_to_idx.get(
                word, self.word_to_idx[self.UNK_TOKEN]
            )
            tokens.append(idx)

        tokens.append(self.word_to_idx[self.END_TOKEN])

        return tokens

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back into a readable caption."""
        words = []

        for idx in token_ids:
            word = self.idx_to_word.get(idx, self.UNK_TOKEN)

            if word == self.END_TOKEN:
                break

            if word not in {
                self.PAD_TOKEN,
                self.START_TOKEN,
                self.UNK_TOKEN,
            }:
                words.append(word)

        return " ".join(words)

    def save(self, path: str) -> None:
        """Save the vocabulary to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "min_freq": self.min_freq,
            "word_to_idx": self.word_to_idx,
        }

        path.write_text(
            json.dumps(data, indent=4),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Load a previously saved vocabulary."""
        path = Path(path)

        data = json.loads(path.read_text(encoding="utf-8"))

        vocab = cls(min_freq=data["min_freq"])
        vocab.word_to_idx = data["word_to_idx"]
        vocab.idx_to_word = {
            int(idx): word
            for word, idx in vocab.word_to_idx.items()
        }

        return vocab
