#!/usr/bin/env python3
"""Apply a curated JSON word supplement to a serialized Plektra .dict (CBOR) file.

Preserves existing entries, CBOR schema (normalizedIndex, prefixCache, symDeletes,
symMeta), frequency-descending bucket ordering, and SymSpell delete parameters.

Usage:
    python3 scripts/apply_dict_supplement.py \
        --input dicts/de_base.dict \
        --supplement sources/de_base_everyday_words.json \
        --output dicts/de_base.dict

Requirements:
    pip install cbor2
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

try:
    import cbor2
except ImportError:
    print("ERROR: cbor2 not installed. Run: pip install cbor2", file=sys.stderr)
    sys.exit(1)


def normalize(word: str) -> str:
    """Match scripts/build_symspell_dict.py: lowercase, NFD, strip combining marks, keep letters."""
    word = word.lower()
    word = unicodedata.normalize("NFD", word)
    word = "".join(ch for ch in word if unicodedata.category(ch) != "Mn")
    word = "".join(ch for ch in word if unicodedata.category(ch).startswith("L"))
    return word


def generate_deletes(term: str, max_distance: int) -> set[str]:
    deletes: set[str] = set()

    def recurse(current: str, d: int) -> None:
        if d == 0:
            return
        for i in range(len(current)):
            deleted = current[:i] + current[i + 1 :]
            if deleted not in deletes:
                deletes.add(deleted)
                recurse(deleted, d - 1)

    recurse(term, max_distance)
    return deletes


def load_supplement_entries(path: Path) -> list[tuple[str, int]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    entries: list[tuple[str, int]] = []
    seen_lower: set[str] = set()
    for category, items in spec["categories"].items():
        for item in items:
            word = item["word"]
            freq = int(item["frequency"])
            if not word or not word.isalpha():
                raise ValueError(f"Invalid non-alphabetic word in {category}: {word!r}")
            if not (1 <= freq <= 255):
                raise ValueError(f"Frequency out of byte range (1..255) for {word!r}: {freq}")
            key = word.lower()
            if key in seen_lower:
                raise ValueError(f"Duplicate supplement word: {word!r}")
            seen_lower.add(key)
            entries.append((word, freq))
    return entries


def rebuild_dict(base_bytes: bytes, supplement_entries: list[tuple[str, int]]) -> tuple[bytes, dict]:
    data = cbor2.loads(base_bytes)
    sym_meta = data.get("symMeta") or {"maxEditDistance": 2, "prefixLength": 4}
    max_edit_distance = int(sym_meta["maxEditDistance"])
    prefix_length = int(sym_meta["prefixLength"])

    normalized_index: dict[str, list[dict]] = data["normalizedIndex"]
    prefix_cache: dict[str, list[dict]] = data["prefixCache"]

    existing_exact_lower = {
        entry["word"].lower()
        for bucket in normalized_index.values()
        for entry in bucket
    }

    added = 0
    skipped = 0
    for word, freq in supplement_entries:
        if word.lower() in existing_exact_lower:
            skipped += 1
            continue
        norm = normalize(word)
        if not norm:
            raise ValueError(f"Word normalizes to empty string: {word!r}")
        record = {"word": word, "frequency": freq, "source": 0}
        bucket = normalized_index.setdefault(norm, [])
        bucket.append(record)
        bucket.sort(key=lambda e: (-e["frequency"], e["word"]))

        for length in range(1, min(len(norm), prefix_length) + 1):
            prefix = norm[:length]
            p_bucket = prefix_cache.setdefault(prefix, [])
            p_bucket.append(record)
            p_bucket.sort(key=lambda e: (-e["frequency"], e["word"]))

        existing_exact_lower.add(word.lower())
        added += 1

    deletes: dict[str, set[str]] = defaultdict(set)
    for norm in normalized_index.keys():
        key = norm[:prefix_length]
        for deleted in generate_deletes(key, max_edit_distance):
            deletes[deleted].add(norm)

    sym_deletes = {k: sorted(deletes[k]) for k in sorted(deletes)}
    out = {
        "normalizedIndex": normalized_index,
        "prefixCache": prefix_cache,
        "symDeletes": sym_deletes,
        "symMeta": {
            "maxEditDistance": max_edit_distance,
            "prefixLength": prefix_length,
        },
    }
    encoded = cbor2.dumps(out)
    total_entries = sum(len(bucket) for bucket in normalized_index.values())
    stats = {
        "added": added,
        "skipped": skipped,
        "normalizedKeys": len(normalized_index),
        "totalEntries": total_entries,
        "prefixBuckets": len(prefix_cache),
        "deleteBuckets": len(sym_deletes),
        "symMeta": out["symMeta"],
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }
    return encoded, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Base .dict CBOR file")
    parser.add_argument("--supplement", type=Path, required=True, help="Curated supplement JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output .dict CBOR file")
    parser.add_argument(
        "--expected-input-sha256",
        help="Optional expected SHA-256 hex digest of --input (abort if mismatched)",
    )
    args = parser.parse_args()

    base_bytes = args.input.read_bytes()
    if args.expected_input_sha256:
        actual_sha256 = hashlib.sha256(base_bytes).hexdigest()
        if actual_sha256.lower() != args.expected_input_sha256.lower():
            raise SystemExit(
                f"ERROR: input SHA-256 mismatch: expected {args.expected_input_sha256}, got {actual_sha256}"
            )
    supplement_entries = load_supplement_entries(args.supplement)
    encoded, stats = rebuild_dict(base_bytes, supplement_entries)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
