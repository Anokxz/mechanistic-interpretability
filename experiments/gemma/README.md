# Gemma 4 residual-stream SAE pilot

This experiment reuses `core.activation_storage` and the repository's JumpReLU SAE trainer. The default checkpoint is `google/gemma-4-E2B-it`, with a hook on the output of zero-based decoder block 12. This captures the residual before the final model norm. The text-only forward pass records input-token activations with padding removed. It measures representations during prefill. To study agent completions you already collected, include them in the input transcript and use plain-text mode.

The pilot measures held-out reconstruction error, explained variance, and feature sparsity. Those aggregate metrics help select training settings. Interpreting individual features requires inspecting examples or intervening on the model.

## Run

Use Python 3.12 or later. Run from the root of the `mechanistic-interpretability` checkout, in an isolated environment. Install a CUDA-enabled PyTorch build first if using an NVIDIA GPU.

```text
python -m pip install -r experiments/gemma/requirements.txt
```

Prepare separate `train.jsonl` and `eval.jsonl` files with one `{"text":"..."}` record per line. Split by source document or task before extracting, so near-duplicate passages and overlapping pieces stay in the same split. Add `--chat` to both extraction commands to format each input as a single user turn. Use `--revision <commit-sha>` on both commands to pin the checkpoint explicitly.

```text
python -m experiments.gemma.extract --input train.jsonl --output experiments/gemma/runs/pilot/train
python -m experiments.gemma.extract --input eval.jsonl --output experiments/gemma/runs/pilot/eval
python -m experiments.gemma.train --train experiments/gemma/runs/pilot/train --eval experiments/gemma/runs/pilot/eval --output experiments/gemma/runs/pilot/sae
```

The extraction command uses CUDA when available. It stores gzip-compressed activation shards plus `experiment.json` and `tokens.jsonl`. For each input, `sample_idx` is the one-based JSONL line number, and the token IDs line up with the activation rows for that sample. Load pickle shards only from sources you trust.

SAE training defaults to JAX on CPU and has its own `--backend` option. For a short wiring check use `--steps 2 --batch-size 8 --features 32`. Provide at least one batch of training tokens. Keep each run in a new output directory. The trainer saves checkpoints and writes `heldout-metrics.json` for the final requested step.

To check the decoder hook, token alignment, and compatibility with the original shard reader using a tiny randomly initialized model, run `python -m unittest experiments.gemma.test_extract`.

Model API reference: [Hugging Face Transformers Gemma 4](https://huggingface.co/docs/transformers/v5.15.0/en/model_doc/gemma4).
