"""Extract one Gemma 4 decoder-block output per input token."""

import argparse
import json
import tempfile
from itertools import batched
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def read_samples(path):
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"{path}:{line_number}: expected a nonempty 'text' string")
            yield line_number, row["text"]


def capture_batch(decoder, layer, tokens):
    """Capture the post-block residual before the model's final normalization."""
    import torch

    captured = []

    def capture(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.detach())

    with torch.inference_mode():
        handle = decoder.layers[layer].register_forward_hook(capture)
        try:
            decoder(**tokens, use_cache=False)
        finally:
            handle.remove()
        if len(captured) != 1 or captured[0].shape[:2] != tokens["input_ids"].shape:
            raise RuntimeError(f"Expected one hidden-state matrix per sample from block {layer}")
        return captured[0].to(device="cpu", dtype=torch.float32)


def extract(decoder, tokenizer, samples, path, args):
    from core.activation_storage import ActivationStorage

    if not 0 <= args.layer < len(decoder.layers):
        raise ValueError(f"Layer must be between 0 and {len(decoder.layers) - 1}")

    storage = ActivationStorage(str(path), shard_size_gb=args.shard_mib / 1024, verbose=False)
    token_count = 0
    sample_count = 0
    hidden_size = decoder.config.hidden_size
    with (path / "tokens.jsonl").open("w", encoding="utf-8") as index:
        for batch in batched(samples, args.batch_size):
            texts = [item[1] for item in batch]
            if args.chat:
                texts = [tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                ) for prompt in texts]
            tokens = tokenizer(
                texts, padding=True, truncation=True, max_length=args.max_length,
                add_special_tokens=not args.chat, return_token_type_ids=False, return_tensors="pt",
            )
            activations = capture_batch(decoder, args.layer, tokens.to(args.device)).numpy()
            valid = tokens["attention_mask"].cpu().bool().numpy()
            token_ids = tokens["input_ids"].cpu().numpy()
            for (line, _), mask, ids, rows in zip(batch, valid, token_ids, activations, strict=True):
                ids = ids[mask].tolist()
                if not ids:
                    raise ValueError(f"Input line {line} tokenized to an empty sequence")
                # Keep raw prompts out of the shard metadata. The index preserves row alignment.
                storage.add_activation(args.layer, rows[mask], line, "")
                index.write(json.dumps({"sample_idx": line, "token_ids": ids}) + "\n")
                sample_count += 1
                token_count += len(ids)
    if not sample_count:
        raise ValueError("Input must contain at least one sample")
    storage.finalize()
    return {"samples": sample_count, "tokens": token_count, "hidden_size": hidden_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSONL with one text field per line")
    parser.add_argument("--output", required=True, type=Path, help="New directory for shards and token index")
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default="main", help="Hugging Face revision or commit SHA")
    parser.add_argument("--layer", default=12, type=int, help="Zero-based decoder block index")
    parser.add_argument("--batch-size", default=4, type=positive_int)
    parser.add_argument("--max-length", default=512, type=positive_int)
    parser.add_argument("--shard-mib", default=64, type=positive_int)
    parser.add_argument("--device", help="Torch device, defaults to CUDA if available, otherwise CPU")
    parser.add_argument("--chat", action="store_true", help="Wrap each text as one user turn")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    import torch
    import transformers
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = torch.device(args.device).type == "cuda"
    dtype = torch.float32
    if use_cuda:
        with torch.cuda.device(args.device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Gemma4ForConditionalGeneration.from_pretrained(args.model, revision=args.revision, dtype=dtype)
    resolved_revision = getattr(model.config, "_commit_hash", None) or args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=resolved_revision, padding_side="right")
    decoder = model.model.language_model.eval().to(args.device)
    del model

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "activations"
        summary = extract(decoder, tokenizer, read_samples(args.input), staged, args)
        metadata_file = staged / "metadata.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        for shard in metadata["shards"]:
            shard["local_path"] = str(args.output.resolve() / shard["filename"])
        metadata_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "model": args.model, "revision": resolved_revision, "input": str(args.input),
            "layer": args.layer, "hook": "decoder block output before final model norm",
            "mode": "teacher-forced prefill", "chat_template": args.chat,
            "max_length": args.max_length, "model_dtype": str(dtype),
            "transformers_version": transformers.__version__, **summary,
        }
        (staged / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(args.output)
    print(f"Saved {summary['tokens']} token vectors (width {summary['hidden_size']}) to {args.output}")


if __name__ == "__main__":
    main()
