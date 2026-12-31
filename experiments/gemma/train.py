"""Train the existing JumpReLU SAE and evaluate it on held-out Gemma shards."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from .extract import positive_int


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=1000, type=positive_int)
    parser.add_argument("--batch-size", default=256, type=positive_int)
    parser.add_argument("--features", type=positive_int, help="Dictionary width (default: 4x model width)")
    parser.add_argument("--sparsity-coeff", default=0.005, type=float)
    parser.add_argument("--backend", choices=["cpu", "gpu", "tpu"], default="cpu")
    args = parser.parse_args()

    if args.train.resolve() == args.eval.resolve():
        parser.error("Provide separate training and held-out activation directories")
    train, heldout = [json.loads((path / "experiment.json").read_text(encoding="utf-8"))
                      for path in (args.train, args.eval)]
    for key in ("model", "revision", "layer", "hook", "mode", "chat_template",
                "max_length", "model_dtype", "transformers_version", "hidden_size"):
        if train[key] != heldout[key]:
            parser.error(f"Extraction settings differ for {key}: {train[key]!r} and {heldout[key]!r}")
    if train["tokens"] < args.batch_size:
        parser.error(f"Training has {train['tokens']} tokens, fewer than one batch of {args.batch_size}")
    if not math.isfinite(args.sparsity_coeff) or args.sparsity_coeff < 0:
        parser.error("--sparsity-coeff must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)

    layer = str(train["layer"])
    width = train["hidden_size"]
    checkpoints = args.output / "checkpoints"
    subprocess.run([
        sys.executable, "-m", "sae.scripts.train",
        "--architecture", "jumprelu", "--source_type", "pickle", "--data_dir", str(args.train),
        "--layer_index", layer, "--hidden_dim", str(width), "--dict_size", str(args.features or 4 * width),
        "--l1_coeff", str(args.sparsity_coeff), "--backend", args.backend, "--dtype", "float32",
        "--batch_size", str(args.batch_size), "--shuffle_buffer_size", str(args.batch_size * 16),
        "--num_steps", str(args.steps), "--lr_warmup_steps", str(min(100, args.steps // 10)),
        "--checkpoint_dir", str(checkpoints), "--log_dir", str(args.output / "logs"), "--no_resume",
    ], check=True)
    metrics = args.output / "heldout-metrics.json"
    subprocess.run([
        sys.executable, "-m", "sae.scripts.evaluate", "--checkpoint_dir", str(checkpoints),
        "--step", str(args.steps), "--data_dir", str(args.eval), "--layer_index", layer,
        "--eval_batch_size", str(args.batch_size), "--output", str(metrics),
    ], check=True, env={**os.environ, "JAX_PLATFORMS": args.backend})
    if not metrics.is_file():
        raise RuntimeError("The SAE evaluator did not write held-out metrics")


if __name__ == "__main__":
    main()
