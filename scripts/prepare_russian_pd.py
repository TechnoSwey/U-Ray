#!/usr/bin/env python3
"""Stream Russian-PD into resumable text shards and train a U-Ray BPE file."""

from __future__ import annotations

import argparse
import json
import random
import re
from contextlib import ExitStack
from pathlib import Path


DATASET_ID = "PleIAs/Russian-PD"
SPECIAL_TOKENS = ["<bos>", "<eos>"]
MAX_LINE_CHARS = 20_000


def _byte_decoder() -> dict[str, int]:
    """Invert the byte-to-Unicode alphabet used by tokenizers' ByteLevel."""
    visible = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), 256))
    )
    codepoints = list(visible)
    missing = 0
    for byte_value in range(256):
        if byte_value not in visible:
            visible.append(byte_value)
            codepoints.append(256 + missing)
            missing += 1
    return {
        chr(codepoint): byte_value
        for byte_value, codepoint in zip(visible, codepoints)
    }


def _merge_pair(merge) -> tuple[str, str]:
    if isinstance(merge, (list, tuple)) and len(merge) == 2:
        return str(merge[0]), str(merge[1])
    if isinstance(merge, str):
        left, separator, right = merge.partition(" ")
        if separator and left and right:
            return left, right
    raise ValueError(f"Unsupported ByteLevel BPE merge: {merge!r}")


def make_uray_tokenizer(
    merges,
    special_tokens=SPECIAL_TOKENS,
    min_frequency=2,
) -> dict:
    """Convert ByteLevel BPE merges to U-Ray's byte-level BPE format."""
    if not isinstance(min_frequency, int) or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")
    decoder = _byte_decoder()
    token_ids = {bytes((byte_value,)): byte_value for byte_value in range(256)}
    uray_merges = []

    def raw_bytes(token: str) -> bytes:
        try:
            return bytes(decoder[character] for character in token)
        except KeyError as error:
            raise ValueError(
                f"ByteLevel token contains an unknown character: {token!r}"
            ) from error

    for raw_merge in merges:
        left, right = _merge_pair(raw_merge)
        left_bytes = raw_bytes(left)
        right_bytes = raw_bytes(right)
        if left_bytes not in token_ids or right_bytes not in token_ids:
            raise ValueError(
                "BPE merges must list each constituent token before use"
            )
        merged_bytes = left_bytes + right_bytes
        if merged_bytes in token_ids:
            raise ValueError("ByteLevel BPE contains a duplicate merged token")
        uray_merges.append([token_ids[left_bytes], token_ids[right_bytes]])
        token_ids[merged_bytes] = 256 + len(uray_merges) - 1

    if (
        not isinstance(special_tokens, (list, tuple))
        or any(not isinstance(token, str) or not token for token in special_tokens)
        or len(set(special_tokens)) != len(special_tokens)
    ):
        raise ValueError("special_tokens must be unique, non-empty strings")
    return {
        "kind": "byte_bpe",
        "version": 1,
        "vocab_size": 256 + len(uray_merges) + len(special_tokens),
        "min_frequency": min_frequency,
        "merges": uray_merges,
        "special_tokens": list(special_tokens),
    }


def train_tokenizer(sample_path: Path, vocab_size: int, min_frequency: int) -> dict:
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as error:
        raise RuntimeError(
            "Install the optional preparation packages with "
            "`pip install datasets tokenizers`."
        ) from error

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False,
        use_regex=False,
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train([str(sample_path)], trainer)
    model_data = json.loads(tokenizer.to_str())["model"]
    converted = make_uray_tokenizer(
        model_data["merges"],
        SPECIAL_TOKENS,
        min_frequency,
    )
    if converted["vocab_size"] != len(model_data["vocab"]):
        raise RuntimeError(
            "Tokenizer conversion changed the vocabulary size: "
            f"U-Ray={converted['vocab_size']}, "
            f"tokenizers={len(model_data['vocab'])}"
        )
    return converted


def _write_document(output, text: str) -> None:
    for start in range(0, len(text), MAX_LINE_CHARS):
        end = min(start + MAX_LINE_CHARS, len(text))
        chunk = text[start:end]
        if end == len(text):
            chunk += " <eos>"
        output.write(chunk + "\n")


def prepare_dataset(
    output_dir: Path,
    shards: int = 128,
    sample_chars: int = 5_000_000,
    vocab_size: int = 8192,
    min_frequency: int = 2,
    seed: int = 1938,
) -> dict:
    if shards <= 0:
        raise ValueError("shards must be > 0")
    if sample_chars <= 0:
        raise ValueError("sample_chars must be > 0")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        raise RuntimeError(
            f"{manifest_path} already exists; choose another output directory "
            "or remove the old prepared dataset before rebuilding it."
        )
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install the optional preparation packages with "
            "`pip install datasets tokenizers`."
        ) from error

    rng = random.Random(seed)
    shard_paths = [output_dir / f"train-{index}.txt" for index in range(shards)]
    validation_path = output_dir / "validation.txt"
    sample_path = output_dir / "tokenizer-sample.txt"
    sample_parts = []
    sample_size = 0
    train_documents = 0
    validation_documents = 0
    dataset_documents = 0

    with ExitStack() as stack:
        shard_files = [
            stack.enter_context(path.open("w", encoding="utf-8"))
            for path in shard_paths
        ]
        validation_output = stack.enter_context(
            validation_path.open("w", encoding="utf-8")
        )
        stream = load_dataset(DATASET_ID, split="train", streaming=True)
        for row in stream:
            text = row.get("text")
            if not isinstance(text, str):
                continue
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            dataset_documents += 1
            if rng.randrange(50) == 0:
                _write_document(validation_output, text)
                validation_documents += 1
            else:
                shard_index = train_documents % shards
                _write_document(shard_files[shard_index], text)
                train_documents += 1
                if sample_size < sample_chars:
                    sample_text = f"{text} <eos>"
                    sample_piece = sample_text[: sample_chars - sample_size]
                    sample_parts.append(sample_piece)
                    sample_size += len(sample_piece)
            if dataset_documents % 100 == 0:
                print(
                    f"documents={dataset_documents}, "
                    f"train={train_documents}, validation={validation_documents}, "
                    f"tokenizer_sample_chars={sample_size}"
                )

    if train_documents == 0 or validation_documents == 0:
        raise RuntimeError("The streamed dataset did not produce both splits.")
    sample_path.write_text("".join(sample_parts), encoding="utf-8")
    tokenizer = train_tokenizer(sample_path, vocab_size, min_frequency)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer_path.write_text(
        json.dumps(tokenizer, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    manifest = {
        "dataset": DATASET_ID,
        "dataset_page": "https://huggingface.co/datasets/PleIAs/Russian-PD",
        "documents": dataset_documents,
        "train_documents": train_documents,
        "validation_documents": validation_documents,
        "shards": shards,
        "seed": seed,
        "tokenizer_sample_chars": sample_size,
        "tokenizer_vocab_size": tokenizer["vocab_size"],
        "special_tokens": SPECIAL_TOKENS,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=128)
    parser.add_argument("--sample-chars", type=int, default=5_000_000)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1938)
    args = parser.parse_args()
    manifest = prepare_dataset(
        args.output_dir,
        args.shards,
        args.sample_chars,
        args.vocab_size,
        args.min_frequency,
        args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
