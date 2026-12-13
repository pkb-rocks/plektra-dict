#!/usr/bin/env python3
"""
Automated manifest generator for dictionary, layout and language model assets.

This script fetches assets from a GitHub Release and updates manifest files
while preserving stable IDs and existing metadata.
"""

import argparse
import hashlib
from functools import lru_cache
import io
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from typing import Dict, List, Optional
from pathlib import Path
from urllib.request import urlopen

SCHEMA_VERSION = 1


def compute_sha256(url: str) -> str:
    """Download file in chunks and compute SHA-256 hash."""
    digest = hashlib.sha256()
    with urlopen(url) as response:
        while True:
            chunk = response.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_local_sha256(file_path: str) -> str:
    """Compute SHA-256 hash of a local file in chunks."""
    digest = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_file_size(url: str) -> int:
    """Get file size from URL without downloading the full file."""
    with urlopen(url) as response:
        return int(response.headers.get('Content-Length', 0))


def derive_id_from_filename(filename: str, extension: str) -> str:
    """Derive stable ID from filename by removing extension and version suffix."""
    base = filename[:-len(extension)] if filename.endswith(extension) else filename
    # Remove common version patterns (e.g., _v1, -v2, .1.0)
    base = re.sub(r'[-_]v?\d+(\.\d+)*$', '', base)
    base = re.sub(r'\.\d+$', '', base)
    return base.lower().replace(' ', '_').replace('-', '_')


SAFE_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def derive_model_id_from_filename(filename: str) -> str:
    """Derive stable model ID from filename (e.g. plektra_lm_de_en.zip -> de_en)."""
    stripped = filename
    if stripped.startswith("plektra_lm_"):
        stripped = stripped[len("plektra_lm_"):]
    derived = derive_id_from_filename(stripped, ".zip")
    if not SAFE_MODEL_ID_RE.match(derived):
        raise ValueError(f"Derived model ID '{derived}' from '{filename}' does not match Android safe ID pattern")
    return derived


MODEL_FILES = {"model_stateless_int8.onnx", "tokenizer.json", "model_meta.json", "MODEL_CARD.md", "LICENSE"}
MODEL_LIMIT = 64 * 1024 * 1024
V3_MODELS = {f"plektra_lm_{language}_en.zip" for language in ("de", "es", "fr", "it", "nl", "pl", "pt", "ru")}
APP_REPOSITORY = "https://github.com/pkb-rocks/plektra"
DICT_REPOSITORY = "https://github.com/pkb-rocks/plektra-dict"
RELEASE_BASE = DICT_REPOSITORY + "/releases/download/"
MONO_CORPORA = {
    "de": "deu", "en": "eng", "es": "spa", "fr": "fra", "it": "ita",
    "nl": "nld", "pl": "pol", "pt": "por", "ru": "rus",
}


def read_asset(asset: Dict, limit: int) -> bytes:
    """Check the bytes served to app users against the release metadata."""
    if not 0 < asset["size"] <= limit:
        raise ValueError(f"Invalid asset size for {asset['name']}")
    local = asset.get("local_path")
    with (open(local, "rb") if local else urlopen(asset["browser_download_url"], timeout=90)) as stream:
        data = stream.read(asset["size"] + 1)
    if len(data) != asset["size"]:
        raise ValueError(f"Truncated or oversized asset {asset['name']}")
    if asset.get("digest") and asset["digest"] != "sha256:" + hashlib.sha256(data).hexdigest():
        raise ValueError(f"Release digest mismatch for {asset['name']}")
    return data


@lru_cache(maxsize=32)
def published_source_digest(repository: str, revision: str, script: str) -> str:
    """Verify that the exact training script is available without a GitHub login."""
    if repository not in (APP_REPOSITORY, DICT_REPOSITORY):
        raise ValueError("Unknown training repository")
    slug = repository.removeprefix("https://github.com/")
    url = f"https://raw.githubusercontent.com/{slug}/{revision}/{script}"
    with urlopen(url, timeout=30) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_inference(weights: bytes, tokenizer: dict) -> None:
    """Mirror the Android stateless input and full-sequence logit contract."""
    import numpy as np
    import onnxruntime as ort

    if any(prefix in weights for prefix in (b"/Users/", b"/home/", b"/private/var/", b"/tmp/")):
        raise ValueError("Unstripped export paths in ONNX graph")
    model = tokenizer.get("model", {})
    ids = set(model.get("vocab", {}).values())
    if (model.get("type") != "BPE" or ids != set(range(8192))
            or any(t.get("id") not in ids for t in tokenizer.get("added_tokens", []))):
        raise ValueError("Invalid 8k BPE vocabulary")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(weights, sess_options=options, providers=["CPUExecutionProvider"])
    for length in (1, 4):
        tokens = np.arange(1, length + 1, dtype=np.int64).reshape(1, length)
        logits = session.run(None, {"input_ids": tokens})[0]
        if (logits.shape != (1, length, len(ids)) or logits.dtype != np.float32
                or not np.isfinite(logits).all()):
            raise ValueError(f"Incompatible stateless logits for {length} tokens: {logits.shape}")


def check_v3_report(item_id: str, digest: str, meta: dict, report: dict) -> None:
    """Bind the first catalog to all eight inspected packages, including the two new runs."""
    approved = report["models"].get(item_id, {})
    if not approved or approved.get("sha256") != digest:
        raise ValueError(f"{item_id}: archive differs from the v3 evaluation")
    if item_id not in {"de_en", "fr_en"}:
        return
    exclusions = {report["regressionSha256"], approved["heldoutSha256"]}
    check_refined_training(item_id, meta, exclusions)


def check_refined_training(item_id: str, meta: dict, exclusions: set[str]) -> None:
    """Require the recorded split, tokenizer and validated INT8 export to agree."""
    training = meta.get("training", {})
    metrics = meta.get("metrics", {})
    parity = metrics.get("onnx_parity", {})
    corrections = parity.get("corrections", {})
    if (meta["correspondingSource"]["script"] != "tools/lm_training/train_refined_lm.py"
            or training.get("languages") != item_id.split("_") or training.get("exclusion_version") != 2
            or training.get("tokenizer_sha256") != meta["tokenizerSha256"]
            or not exclusions.issubset(training.get("eval_exclusions", []))
            or metrics.get("onnx_contract_valid") is not True or metrics.get("onnx_leak_count") != 0
            or metrics.get("onnx_sha256") != meta["onnxSha256"] or parity.get("passed") is not True
            or corrections.get("strong_reversals") != 0 or corrections.get("multi_token_pairs", 0) < 6):
        raise ValueError(f"{item_id}: missing refined training or export evidence")


def check_monolingual_training(item_id: str, meta: dict) -> None:
    """Reject renamed bilingual runs and runs using translation links."""
    training = meta.get("training", {})
    corpus = MONO_CORPORA[item_id] + "_sentences_detailed.tsv.bz2"
    inputs = training.get("inputs", {})
    exclusions = training.get("eval_exclusions", [])
    if (training.get("codeswitch_ratio") != 0 or set(inputs) != {corpus}
            or not re.fullmatch(r"[a-f0-9]{64}", inputs[corpus])
            or not re.fullmatch(r"[a-f0-9]{64}", training.get("train_texts_sha256", ""))
            or len(set(exclusions)) < 2 or not all(re.fullmatch(r"[a-f0-9]{64}", h) for h in exclusions)):
        raise ValueError(f"{item_id}: missing single-language corpus or evaluation evidence")
    check_refined_training(item_id, meta, set())


def verify_model(asset: Dict, item_id: str, tag: str, metadata: Dict) -> str:
    """Enforce the stateless Android bundle contract before advertising a download."""
    name = f"plektra_lm_{item_id}.zip"
    mono = item_id in MONO_CORPORA
    if (not re.fullmatch(r"v[1-9][0-9]{0,8}", tag)
            or not (mono or re.fullmatch(r"[a-z]{2}_en", item_id))):
        raise ValueError("Invalid language model ID or release tag")
    url = f"{RELEASE_BASE}{tag}/{name}"
    if asset["name"] != name or asset["browser_download_url"] != url:
        raise ValueError(f"Non-canonical model URL or filename for {item_id}")
    data = read_asset(asset, MODEL_LIMIT)
    digest = hashlib.sha256(data).hexdigest()
    sidecar = asset.get("sidecar")
    if sidecar is None or sidecar["browser_download_url"] != url + ".sha256":
        raise ValueError(f"No matching SHA-256 sidecar for {item_id}")
    if read_asset(sidecar, 256).decode("ascii").split() != [digest, name]:
        raise ValueError(f"Checksum mismatch for {item_id}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = archive.infolist()
        names = {entry.filename for entry in files}
        if (len(files) != len(names) or not MODEL_FILES <= names or
                names - MODEL_FILES - {"NOTICE", "NOTICE.md"}):
            raise ValueError(f"Missing, duplicate or unexpected files in {name}")
        if sum(entry.file_size for entry in files) > 2 * MODEL_LIMIT:
            raise ValueError(f"Model expands beyond Android limit: {name}")
        for entry in files:
            if (not entry.file_size or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or (not entry.filename.endswith(".onnx") and entry.file_size > 2 * 1024 * 1024)):
                raise ValueError(f"Unsupported member {entry.filename} in {name}")
        if archive.testzip() is not None:
            raise ValueError(f"Damaged model archive {name}")
        meta = json.loads(archive.read("model_meta.json"))
        expected = {
            "schemaVersion": 1, "id": item_id, "languages": item_id.split("_"),
            "onnxFile": "model_stateless_int8.onnx", "tokenizerFile": "tokenizer.json",
            "architecture": "llama-27m-int8", "license": "GPL-3.0-only",
        }
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Invalid model metadata for {item_id}")
        if not metadata.get("name") or any(
            metadata.get(key) != meta.get(key) for key in ("architecture", "languages", "license", "upstreamCorpus")
        ):
            raise ValueError(f"Catalog metadata mismatch for {item_id}")
        source = meta.get("correspondingSource")
        repository = DICT_REPOSITORY if mono else APP_REPOSITORY
        if (not isinstance(source, dict) or source.get("repository") != repository
                or not re.fullmatch(r"[a-f0-9]{40}", source.get("gitRevision", ""))
                or not re.fullmatch(r"tools/lm_training/[a-z0-9_]+\.py", source.get("script", ""))):
            raise ValueError(f"Missing pinned training source for {item_id}")
        source_hash = source.get("scriptSha256")
        if not source_hash or published_source_digest(repository, source["gitRevision"], source["script"]) != source_hash:
            raise ValueError(f"Published training source mismatch for {item_id}")
        modules = source.get("moduleSha256", {})
        if not isinstance(modules, dict) or (source["script"].endswith("/train_refined_lm.py") and not modules):
            raise ValueError(f"Missing training module hashes for {item_id}")
        for module, expected_hash in modules.items():
            if (not re.fullmatch(r"[a-z0-9_]+\.py", module)
                    or published_source_digest(repository, source["gitRevision"], f"tools/lm_training/{module}") != expected_hash):
                raise ValueError(f"Published training module mismatch for {item_id}")
        if modules and meta.get("training", {}).get("source") != source:
            raise ValueError(f"Training and model card sources disagree for {item_id}")
        card = archive.read("MODEL_CARD.md").decode("utf-8")
        if source["gitRevision"] not in card or source["script"] not in card:
            raise ValueError(f"Model card is missing the source revision or script for {item_id}")
        for kind in ("onnx", "tokenizer"):
            with archive.open(meta[kind + "File"]) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != meta.get(kind + "Sha256"):
                raise ValueError(f"{kind} hash mismatch in {name}")
        if "v3_report" in asset:
            check_v3_report(item_id, digest, meta, asset["v3_report"])
        if mono:
            check_monolingual_training(item_id, meta)
        check_inference(archive.read(meta["onnxFile"]), json.loads(archive.read("tokenizer.json")))
    return digest


def model_assets_with_checksums(assets: List[Dict], tag: str = "") -> List[Dict]:
    by_name = {asset["name"]: asset for asset in assets}
    if len(by_name) != len(assets):
        raise ValueError("Duplicate release asset names")
    if tag == "v3":
        expected = V3_MODELS | {name + ".sha256" for name in V3_MODELS}
        if set(by_name) != expected:
            raise ValueError(f"v3 requires exactly eight model archives and checksums, difference: {sorted(set(by_name) ^ expected)}")
    models = [dict(asset, sidecar=by_name.get(asset["name"] + ".sha256"))
              for asset in assets if asset["name"].startswith("plektra_lm_") and asset["name"].endswith(".zip")]
    if tag == "v3":
        report = json.loads((Path(__file__).parent / "sources/models-v3.json").read_bytes())
        if set(report["models"]) != {derive_model_id_from_filename(name) for name in V3_MODELS}:
            raise ValueError("The evaluation must cover all eight v3 models")
        for model in models:
            model["v3_report"] = report
    return models


def load_local_assets(local_dir: str, owner: str, repo: str, release_tag: str) -> List[Dict]:
    """Build GitHub-release-compatible asset dicts from a local directory."""
    assets: List[Dict] = []
    for entry in sorted(os.listdir(local_dir)):
        full_path = os.path.join(local_dir, entry)
        if not os.path.isfile(full_path):
            continue
        if (
            entry.endswith(".dict")
            or entry.endswith(".json")
            or (entry.startswith("plektra_lm_") and entry.endswith((".zip", ".zip.sha256")))
        ):
            assets.append({
                "name": entry,
                "size": os.path.getsize(full_path),
                "browser_download_url": f"https://github.com/{owner}/{repo}/releases/download/{release_tag}/{entry}",
                "local_path": full_path,
            })
    return assets


def load_existing_manifest(manifest_path: str) -> Dict:
    """Load existing manifest or return empty structure."""
    if os.path.exists(manifest_path):
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if manifest.get("schemaVersion") != SCHEMA_VERSION or not isinstance(manifest.get("items"), list):
            raise ValueError(f"Invalid existing manifest {manifest_path}")
        ids = [item["id"] for item in manifest["items"]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in {manifest_path}")
        return manifest

    return {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": "",
        "releaseTag": "",
        "items": []
    }


def load_dicts_metadata(metadata_path: str) -> Dict[str, Dict[str, str]]:
    """Load dictionary metadata mapping file."""
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.loads(f.read())
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load dicts metadata: {e}", file=sys.stderr)
    return {}


def extract_layout_metadata(url: str) -> tuple[str, str]:
    """Download and parse layout JSON to extract name and description."""
    try:
        with urlopen(url) as response:
            layout_data = json.loads(response.read().decode('utf-8'))
            name = layout_data.get("name", "")
            description = layout_data.get("description", "")
            # Trim description to single line
            if description:
                description = description.split('\n')[0].strip()
            return name, description
    except Exception as e:
        print(f"Warning: Could not parse layout metadata from {url}: {e}", file=sys.stderr)
        return "", ""


def derive_readable_name_from_id(item_id: str) -> str:
    """Derive a readable name from ID as fallback."""
    # Convert "de_base" -> "de base" -> "De Base"
    parts = item_id.split('_')
    return ' '.join(word.capitalize() for word in parts)


def find_existing_item_by_id(items: List[Dict], item_id: str) -> Optional[Dict]:
    """Find existing item by ID."""
    for item in items:
        if item.get("id") == item_id:
            return item
    return None


def find_existing_item_by_filename(items: List[Dict], filename: str) -> Optional[Dict]:
    """Find existing item by filename (for ID preservation)."""
    for item in items:
        if item.get("filename") == filename:
            return item
    return None


def update_manifest(
    manifest_path: str,
    asset_type: str,
    release_tag: str,
    assets: List[Dict],
    extension: str,
    dicts_metadata: Optional[Dict[str, Dict]] = None
) -> None:
    """Update manifest file with new asset information."""
    existing_manifest = load_existing_manifest(manifest_path)
    existing_items = existing_manifest.get("items", [])
    old_tag = existing_manifest.get("releaseTag", "")
    if asset_type == "model" and old_tag and existing_items:
        if not re.fullmatch(r"v[1-9][0-9]{0,8}", release_tag) or int(release_tag[1:]) < int(old_tag[1:]):
            raise ValueError(f"Refusing to replace model catalog {old_tag} with {release_tag}")
    
    # Create mapping of existing IDs by filename for preservation
    id_by_filename = {}
    for item in existing_items:
        if "filename" in item and "id" in item:
            id_by_filename[item["filename"]] = item["id"]
    
    # Start with all existing items as base (preserve items not in this release)
    # Use dict keyed by ID for efficient lookup and updates
    updated_items_dict = {item.get("id"): item.copy() for item in existing_items}
    processed_ids = set()
    
    # Process each asset from the current release
    for asset in assets:
        filename = asset["name"]
        if not filename.endswith(extension):
            continue
        
        # Derive ID from filename first
        if asset_type == "model":
            derived_id = derive_model_id_from_filename(filename)
        else:
            derived_id = derive_id_from_filename(filename, extension)
        
        # Try to find existing item by derived ID (preferred - stable even if filename changes)
        existing_item = find_existing_item_by_id(existing_items, derived_id)
        
        if existing_item:
            # Use existing ID (stable)
            item_id = existing_item.get("id")
        else:
            # Check if filename exists in manifest (backwards compatibility)
            item_id = id_by_filename.get(filename)
            if item_id:
                existing_item = find_existing_item_by_id(existing_items, item_id)
            else:
                # New item - use derived ID
                item_id = derived_id
        
        # Ensure ID uniqueness within this batch
        if asset_type == "model" and item_id in processed_ids:
            raise ValueError(f"Duplicate model ID {item_id}")
        original_id = item_id
        counter = 1
        while item_id in processed_ids or (item_id in updated_items_dict and item_id != original_id):
            item_id = f"{original_id}_{counter}"
            counter += 1
        
        processed_ids.add(item_id)
        
        # Get asset metadata
        download_url = asset["browser_download_url"]
        file_size = asset["size"]
        local_path = asset.get("local_path")
        
        if asset_type == "model":
            metadata = (dicts_metadata or {}).get(item_id, {})
            sha256 = verify_model(asset, item_id, release_tag, metadata)
            if existing_item and existing_item["url"] == download_url and existing_item["sha256"] != sha256:
                raise ValueError(f"Cannot change {item_id} in a published release. Use a new tag.")
        else:
            sha256 = compute_local_sha256(local_path) if local_path else compute_sha256(download_url)
        
        # Check if this is an update to an existing item or a new item
        is_update = item_id in updated_items_dict
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        
        if is_update:
            # Update existing item with new release data
            item = updated_items_dict[item_id]
            print(f"Updating existing {asset_type} '{item_id}' from release {release_tag}", file=sys.stderr)
            # Update technical fields with new release data
            item["url"] = download_url
            item["bytes"] = file_size
            item["sha256"] = sha256
            item["updatedAt"] = now_iso
            # Update filename if changed
            if "filename" not in item or item["filename"] != filename:
                item["filename"] = filename
        else:
            # New item - create from scratch
            print(f"Adding new {asset_type} '{item_id}' from release {release_tag}", file=sys.stderr)
            item = {
                "id": item_id,
                "filename": filename,
                "url": download_url,
                "bytes": file_size,
                "sha256": sha256,
                "updatedAt": now_iso
            }
            updated_items_dict[item_id] = item
        
        # Add/update UI-friendly fields based on asset type
        if asset_type == "layout":
            # Parse layout JSON to extract name and description
            if local_path:
                try:
                    with open(local_path, 'r', encoding='utf-8') as lf:
                        layout_data = json.load(lf)
                    layout_name = layout_data.get("name", "")
                    layout_description = (layout_data.get("description", "") or "").split('\n')[0].strip()
                except Exception:
                    layout_name, layout_description = "", ""
            else:
                layout_name, layout_description = extract_layout_metadata(download_url)
            item["name"] = layout_name
            item["shortDescription"] = layout_description
            if "languageTag" not in item:
                item["languageTag"] = ""
        elif asset_type == "dictionary":
            # Use metadata mapping for dictionaries
            if dicts_metadata and item_id in dicts_metadata:
                metadata = dicts_metadata[item_id]
                item["name"] = metadata.get("name", "")
                item["shortDescription"] = metadata.get("shortDescription", "")
                item["languageTag"] = metadata.get("languageTag", "")
            else:
                # Fallback: derive readable name from ID (only if not already set)
                if "name" not in item or not item.get("name"):
                    item["name"] = derive_readable_name_from_id(item_id)
                if "shortDescription" not in item or not item.get("shortDescription"):
                    item["shortDescription"] = ""
                if "languageTag" not in item or not item.get("languageTag"):
                    item["languageTag"] = ""
                if not is_update:  # Only warn for new items, not updates
                    print(f"Warning: Missing metadata for dictionary '{item_id}'. Please add it to dicts-metadata.json", file=sys.stderr)
        elif asset_type == "model":
            for key in ("name", "shortDescription", "languageTag", "languages", "architecture", "license", "upstreamCorpus"):
                item[key] = metadata[key]

        if existing_item and all(v == existing_item.get(k) for k, v in item.items() if k != "updatedAt"):
            item["updatedAt"] = existing_item["updatedAt"]

    # Convert dict to list and sort by ID for stable ordering
    updated_items_list = list(updated_items_dict.values())
    updated_items_list.sort(key=lambda x: x.get("id", ""))
    
    if updated_items_list == existing_items and old_tag == release_tag:
        print(f"{manifest_path} already up to date", file=sys.stderr)
        return

    # Build final manifest
    manifest = {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "releaseTag": release_tag,
        "items": updated_items_list
    }
    
    # Ensure directory exists
    manifest_dir = os.path.dirname(manifest_path)
    if manifest_dir:
        os.makedirs(manifest_dir, exist_ok=True)
    
    # Write manifest
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    
    print(f"Updated {manifest_path} with {len(updated_items_list)} {asset_type} items", file=sys.stderr)


def fetch_release_assets(owner: str, repo: str, release_tag: Optional[str] = None, tag_pattern: Optional[str] = None) -> tuple[str, List[Dict]]:
    """Fetch release assets from GitHub API."""
    import urllib.request
    import base64
    import re
    
    # Build API URL
    if release_tag:
        url = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{release_tag}"
    elif tag_pattern:
        # Fetch all releases and find the latest matching the pattern
        url = f"https://api.github.com/repos/{owner}/{repo}/releases"
        request = urllib.request.Request(url)
        request.add_header("Accept", "application/vnd.github.v3+json")
        
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            auth = base64.b64encode(f":{token}".encode()).decode()
            request.add_header("Authorization", f"Basic {auth}")
        
        try:
            with urlopen(request) as response:
                releases = json.loads(response.read().decode('utf-8'))
                pattern = re.compile(tag_pattern.replace('*', '.*'))
                for release in releases:
                    if not release.get("draft") and pattern.fullmatch(release["tag_name"]):
                        release_tag = release["tag_name"]
                        assets = release.get("assets", [])
                        return release_tag, assets
                print(f"No release found matching pattern: {tag_pattern}", file=sys.stderr)
                sys.exit(1)
        except Exception as e:
            print(f"Error fetching releases: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        url = f"https://api.github.com/repos/{owner}/{repo}/releases/latest"
    
    # Make request
    request = urllib.request.Request(url)
    request.add_header("Accept", "application/vnd.github.v3+json")
    
    # Add authentication if token is provided
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        auth = base64.b64encode(f":{token}".encode()).decode()
        request.add_header("Authorization", f"Basic {auth}")
    
    try:
        with urlopen(request) as response:
            release_data = json.loads(response.read().decode('utf-8'))
            if release_data.get("draft"):
                raise ValueError("Cannot publish manifest entries for a draft")
            release_tag = release_data["tag_name"]
            assets = release_data.get("assets", [])
            return release_tag, assets
    except Exception as e:
        print(f"Error fetching release: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Update manifest files from GitHub Release assets"
    )
    parser.add_argument(
        "--owner",
        required=True,
        help="GitHub repository owner"
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="GitHub repository name"
    )
    parser.add_argument(
        "--release-tag",
        help="Release tag (default: latest release)"
    )
    parser.add_argument(
        "--tag-pattern",
        help="Tag pattern to match (e.g., 'v*' for v1.0.0, v2.0.0, etc.)"
    )
    parser.add_argument(
        "--dicts-manifest",
        default="docs/dicts-manifest.json",
        help="Path to dictionaries manifest file"
    )
    parser.add_argument(
        "--layouts-manifest",
        default="docs/layouts-manifest.json",
        help="Path to layouts manifest file"
    )
    
    parser.add_argument(
        "--dicts-metadata",
        default="docs/dicts-metadata.json",
        help="Path to dictionaries metadata mapping file"
    )
    parser.add_argument(
        "--models-manifest",
        default="docs/models-manifest.json",
        help="Path to language models manifest file"
    )
    parser.add_argument(
        "--models-metadata",
        default="docs/models-metadata.json",
        help="Path to language models metadata mapping file"
    )
    parser.add_argument(
        "--local-dir",
        help="Read assets from a local directory instead of GitHub API (requires --release-tag)"
    )
    
    args = parser.parse_args()
    
    # Load dictionary & model metadata if present
    dicts_metadata = None
    if os.path.exists(args.dicts_metadata):
        dicts_metadata = load_dicts_metadata(args.dicts_metadata)
    models_metadata = None
    if os.path.exists(args.models_metadata):
        models_metadata = load_dicts_metadata(args.models_metadata)
    
    # Fetch release assets (or load from local directory)
    if args.local_dir:
        if not args.release_tag:
            print("Error: --release-tag is required when using --local-dir", file=sys.stderr)
            sys.exit(2)
        release_tag = args.release_tag
        assets = load_local_assets(args.local_dir, args.owner, args.repo, release_tag)
    else:
        release_tag, assets = fetch_release_assets(args.owner, args.repo, args.release_tag, args.tag_pattern)
    print(f"Processing release: {release_tag}", file=sys.stderr)
    print(f"Found {len(assets)} assets", file=sys.stderr)
    
    # Separate dictionaries, layouts, and language models
    dict_assets = [a for a in assets if a["name"].endswith(".dict")]
    # A model report or a manifest JSON is not a keyboard layout.
    known_layouts = {p.name for p in (Path(__file__).parent / "layouts").glob("*.json")}
    layout_assets = [a for a in assets if a["name"] in known_layouts]
    model_assets = model_assets_with_checksums(assets, release_tag)
    
    # Update manifests
    if dict_assets:
        update_manifest(
            args.dicts_manifest,
            "dictionary",
            release_tag,
            dict_assets,
            ".dict",
            dicts_metadata
        )
    else:
        print("No dictionary assets found", file=sys.stderr)
    
    if layout_assets:
        update_manifest(
            args.layouts_manifest,
            "layout",
            release_tag,
            layout_assets,
            ".json",
            None
        )
    else:
        print("No layout assets found", file=sys.stderr)

    if model_assets:
        update_manifest(
            args.models_manifest,
            "model",
            release_tag,
            model_assets,
            ".zip",
            models_metadata
        )
    else:
        print("No model assets found", file=sys.stderr)


if __name__ == "__main__":
    main()
