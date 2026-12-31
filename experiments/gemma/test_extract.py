"""Exercise Gemma 4 extraction, including padding and legacy shard compatibility."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Gemma4TextConfig, PreTrainedTokenizerFast
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from core.activation_storage import load_activation_shard
from sae.data.pickle_source import PickleShardSource

from .extract import extract


class GemmaExtractionTest(unittest.TestCase):
    def test_padded_batch_preserves_token_alignment(self):
        model = Gemma4TextModel(Gemma4TextConfig(
            vocab_size=8, vocab_size_per_layer_input=8, hidden_size=16,
            hidden_size_per_layer_input=4, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
            layer_types=["sliding_attention", "full_attention"], sliding_window=8,
        )).eval()
        vocabulary = {"[PAD]": 0, "[UNK]": 1, "one": 2, "two": 3, "three": 4}
        tokenizer_backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer_backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer_backend, pad_token="[PAD]", unk_token="[UNK]", padding_side="right",
        )
        samples = [(1, "one two three"), (3, "one")]
        args = Namespace(layer=0, shard_mib=1, batch_size=2, chat=False, max_length=16, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batched_dir, single_dir = root / "batch", root / "single"
            summary = extract(model, tokenizer, iter(samples), batched_dir, args)
            args.batch_size = 1
            extract(model, tokenizer, iter(samples), single_dir, args)
            self.assertEqual(summary, {"samples": 2, "tokens": 4, "hidden_size": 16})
            tokens = (batched_dir / "tokens.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(row) for row in tokens], [
                {"sample_idx": 1, "token_ids": [2, 3, 4]}, {"sample_idx": 3, "token_ids": [2]},
            ])
            batch = load_activation_shard(batched_dir / "shard_0001.pkl.gz")[0]
            self.assertEqual([entry["activation"].shape for entry in batch], [(3, 16), (1, 16)])
            for actual, expected in zip(
                PickleShardSource(str(batched_dir), 0).iter_vectors(),
                PickleShardSource(str(single_dir), 0).iter_vectors(), strict=True,
            ):
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
