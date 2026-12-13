import hashlib
import io
from pathlib import Path
from unittest import mock
import json
import os
import tempfile
import unittest
import zipfile

import update_manifests as um


class UpdateManifestsModelTest(unittest.TestCase):
    def test_derive_model_id_from_filename(self):
        self.assertEqual(um.derive_model_id_from_filename("plektra_lm_de_en.zip"), "de_en")
        self.assertEqual(um.derive_model_id_from_filename("plektra_lm_fr_en_v2.zip"), "fr_en")
        self.assertEqual(um.derive_model_id_from_filename("plektra_lm_it-en-v1.0.zip"), "it_en")
        with self.assertRaises(ValueError):
            um.derive_model_id_from_filename("plektra_lm_../evil.zip")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = self.enterContext(mock.patch.object(um, "published_source_digest", return_value="b"*64))
        self.inference = self.enterContext(mock.patch.object(um, "check_inference"))
        self.root = Path(folder.name)
        self.bundle_dir = self.root / "bundles"
        self.bundle_dir.mkdir()
        self.catalog = self.root / "models-manifest.json"
        self.metadata = um.load_dicts_metadata(Path(um.__file__).parent / "docs/models-metadata.json")

    def bundle(self, lang, *, mono=False, override=None, extra=None, weights=b"onnx"):
        model_id = lang if mono else lang + "_en"
        path = self.bundle_dir / f"plektra_lm_{model_id}.zip"
        meta = {
            "id": model_id, "schemaVersion": 1, "languages": model_id.split("_"),
            "architecture": "llama-27m-int8", "license": "GPL-3.0-only",
            "upstreamCorpus": "Tatoeba (CC BY 2.0 FR)",
            "onnxFile": "model_stateless_int8.onnx", "tokenizerFile": "tokenizer.json",
            "correspondingSource": {"repository": "https://github.com/pkb-rocks/plektra",
                                    "gitRevision": "a"*40, "scriptSha256": "b"*64, "script": "tools/lm_training/train_multilang_lm.py"},
            "onnxSha256": hashlib.sha256(weights).hexdigest(),
            "tokenizerSha256": hashlib.sha256(b"{}").hexdigest(),
        }
        if mono:
            source = meta["correspondingSource"]
            source.update(repository=um.DICT_REPOSITORY, script="tools/lm_training/train_refined_lm.py",
                          moduleSha256={"training_loop.py": "b" * 64})
            meta["training"] = {
                "languages": [lang], "source": source, "tokenizer_sha256": meta["tokenizerSha256"],
                "exclusion_version": 2, "eval_exclusions": ["1" * 64, "2" * 64],
                "inputs": {um.MONO_CORPORA[lang] + "_sentences_detailed.tsv.bz2": "3" * 64},
                "train_texts_sha256": "4" * 64, "codeswitch_ratio": 0,
            }
            meta["metrics"] = {
                "onnx_contract_valid": True, "onnx_leak_count": 0, "onnx_sha256": meta["onnxSha256"],
                "onnx_parity": {"passed": True, "corrections": {"multi_token_pairs": 24, "strong_reversals": 0}},
            }
        script = meta["correspondingSource"]["script"]
        meta.update(override or {})
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("model_meta.json", json.dumps(meta))
            archive.writestr("model_stateless_int8.onnx", weights)
            archive.writestr("tokenizer.json", "{}")
            archive.writestr("MODEL_CARD.md", script + " " + "a"*40)
            archive.writestr("LICENSE", "GPL-3.0-only")
            if extra:
                archive.writestr(extra, "unexpected")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        Path(str(path) + ".sha256").write_text(f"{digest}  {path.name}\n")
        return path, digest

    def assets(self, tag):
        return um.model_assets_with_checksums(
            um.load_local_assets(self.bundle_dir, "pkb-rocks", "plektra-dict", tag)
        )

    def update(self, tag, assets=None):
        um.update_manifest(str(self.catalog), "model", tag, assets if assets is not None else self.assets(tag),
                           ".zip", self.metadata)
        return json.loads(self.catalog.read_text())

    def test_remote_model_manifest_update_with_metadata(self):
        path, digest = self.bundle("ru")
        assets = self.assets("v3")
        data = {}
        for file in [assets[0], assets[0]["sidecar"]]:
            payload = Path(file.pop("local_path")).read_bytes()
            data[file["browser_download_url"]] = payload
            file["digest"] = "sha256:" + hashlib.sha256(payload).hexdigest()
        with mock.patch.object(um, "urlopen", side_effect=lambda url, **kw: io.BytesIO(data[url])):
            manifest = self.update("v3", assets)
            self.assertEqual(len(manifest["items"]), 1)
            item = manifest["items"][0]
            self.assertEqual(item["id"], "ru_en")
            self.assertEqual(item["sha256"], digest)
            self.assertEqual(item["bytes"], path.stat().st_size)
            self.assertEqual(item["languages"], ["ru", "en"])
            self.assertEqual(item["license"], "GPL-3.0-only")
            assets[0]["digest"] = "sha256:" + "1" * 64
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                self.update("v3", assets)

    def test_single_languages_coexist_with_the_eight_original_pairs(self):
        for language in ("de", "es", "fr", "it", "nl", "pl", "pt", "ru"):
            self.bundle(language)
        pairs = {entry["id"]: entry for entry in self.update("v3")["items"]}
        self.assertEqual(len(pairs), 8)
        self.bundle_dir = self.root / "mono"
        self.bundle_dir.mkdir()
        for language in ("de", "en", "es", "fr", "it", "nl", "pl", "pt", "ru"):
            self.bundle(language, mono=True)
        result = self.update("v4")
        installed = {item["id"]: item for item in result["items"]}
        self.assertEqual(len(installed), 17)
        for name, old in pairs.items():
            self.assertEqual(installed[name], old)
        for language in um.MONO_CORPORA:
            self.assertEqual(installed[language]["languages"], [language])
            self.assertEqual(installed[language]["url"], um.RELEASE_BASE + f"v4/plektra_lm_{language}.zip")
        self.source.assert_any_call(um.DICT_REPOSITORY, "a" * 40, "tools/lm_training/train_refined_lm.py")
        self.assertEqual(self.update("v4"), result)

    def test_single_language_requires_a_matching_corpus_and_no_code_switching(self):
        path, _ = self.bundle("de", mono=True)
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read("model_meta.json"))
        training = meta["training"]
        extra_inputs = {**training["inputs"], "eng_sentences_detailed.tsv.bz2": "b" * 64}
        for invalid in [{"inputs": extra_inputs}, {"inputs": {"links.tar.bz2": "b" * 64}},
                        {"languages": ["de", "en"]}, {"codeswitch_ratio": 0.14},
                        {"eval_exclusions": ["1" * 64]}, {"tokenizer_sha256": "0" * 64}]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "evidence"):
                self.bundle("de", mono=True, override={"training": {**training, **invalid}})
                self.update("v4")
        for invalid in [{"languages": ["de", "en"]}, {"metrics": {}},
                        {"correspondingSource": {**training["source"], "repository": um.APP_REPOSITORY}}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.bundle("de", mono=True, override=invalid)
                self.update("v4")
        self.inference.assert_not_called()
        self.assertFalse(self.catalog.exists())

    def test_local_dir_model_manifest_generation_and_id_preservation(self):
        path, expected = self.bundle("fr")
        manifest = self.update("v2")
        self.assertEqual(manifest["schemaVersion"], 1)
        self.assertEqual(manifest["releaseTag"], "v2")
        self.assertEqual(len(manifest["items"]), 1)
        item = manifest["items"][0]
        self.assertEqual(item["id"], "fr_en")
        self.assertEqual(item["filename"], "plektra_lm_fr_en.zip")
        self.assertEqual(item["bytes"], path.stat().st_size)
        self.assertEqual(item["sha256"], expected)
        self.assertEqual(item["languages"], ["fr", "en"])
        self.assertEqual(item["license"], "GPL-3.0-only")
        self.assertEqual(item["url"], um.RELEASE_BASE + "v2/plektra_lm_fr_en.zip")
        self.assertEqual(self.update("v2"), manifest)
        self.bundle("it")
        it_only = [a for a in self.assets("v3") if a["name"] == "plektra_lm_it_en.zip"]
        changed = self.update("v3", it_only)
        self.assertEqual([i["id"] for i in changed["items"]], ["fr_en", "it_en"])
        self.assertEqual(changed["items"][0], item)
        self.assertEqual(self.update("v3", it_only), changed)
        with self.assertRaisesRegex(ValueError, "Refusing"):
            self.update("v2")
        self.assertEqual(json.loads(self.catalog.read_text()), changed)

    def test_invalid_archive_cannot_damage_published_state(self):
        self.bundle("de")
        self.update("v3")
        original = self.catalog.read_bytes()
        for bad in [{"id": "de"}, {"schemaVersion": 2}, {"correspondingSource": "main"},
                    {"architecture": "other"}, {"onnxSha256": "0"*64},
                    {"tokenizerSha256": "0"*64}, {"languages": ["en", "de"]}, {"license": "unknown"}]:
            with self.subTest(bad=bad):
                self.bundle("de", override=bad)
                with self.assertRaises(ValueError):
                    self.update("v4")
                self.assertEqual(self.catalog.read_bytes(), original)
        self.bundle("de", extra="unrelated.bin")
        with self.assertRaisesRegex(ValueError, "unexpected files"):
            self.update("v4")
        self.bundle("de", weights=b"new weights")
        with self.assertRaisesRegex(ValueError, "published release"):
            self.update("v3")
        self.assertEqual(self.catalog.read_bytes(), original)

    def test_checksums_size_and_release_namespace(self):
        path, _ = self.bundle("pl")
        assets = self.assets("v3")
        item = assets[0]
        for edit in [{"size": 0}, {"size": um.MODEL_LIMIT + 1}, {"size": path.stat().st_size - 1},
                     {"browser_download_url": "https://example.com/plektra_lm_pl_en.zip"},
                     {"name": "plektra_lm_pl_en_v1.zip"}, {"sidecar": None}]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.update("v3", [dict(item, **edit)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.update("v3", [item, item])
        Path(str(path) + ".sha256").write_text("0" * 64 + "  " + path.name)
        with self.assertRaisesRegex(ValueError, "Checksum"):
            self.update("v3")
        self.assertFalse(self.catalog.exists())

    def test_invalid_catalog_is_never_reinitialized(self):
        self.bundle("fr")
        self.catalog.write_text("{")
        with self.assertRaises(ValueError):
            self.update("v3")
        self.assertEqual(self.catalog.read_text(), "{")

    def test_v3_requires_the_full_set_before_writing(self):
        for name in um.V3_MODELS:
            self.bundle(name.split("_")[2])
        assets = um.load_local_assets(self.bundle_dir, "pkb-rocks", "plektra-dict", "v3")
        self.assertEqual(len(um.model_assets_with_checksums(assets, "v3")), 8)
        for incomplete in ([], assets[1:], assets[:-2]):
            with self.assertRaisesRegex(ValueError, "exactly eight"):
                um.model_assets_with_checksums(incomplete, "v3")
        self.assertEqual(len(um.model_assets_with_checksums(assets[:-2], "v4")), 7)

    def test_v3_requires_exact_evaluated_archives_and_new_de_fr_runs(self):
        for lang in ("de", "fr"):
            item = lang + "_en"
            report = {"regressionSha256": "r", "models": {item: {"sha256": "zip", "heldoutSha256": "h"}}}
            meta = {
                "correspondingSource": {"script": "tools/lm_training/train_refined_lm.py"},
                "onnxSha256": "o", "tokenizerSha256": "t",
                "training": {"languages": [lang, "en"], "exclusion_version": 2, "tokenizer_sha256": "t",
                             "eval_exclusions": ["r", "h"]},
                "metrics": {"onnx_contract_valid": True, "onnx_leak_count": 0, "onnx_sha256": "o",
                            "onnx_parity": {"passed": True, "corrections": {
                                "multi_token_pairs": 24, "strong_reversals": 0}}},
            }
            um.check_v3_report(item, "zip", meta, report)
            with self.assertRaisesRegex(ValueError, "differs from"):
                um.check_v3_report(item, "other-zip", meta, report)
            for section, field, invalid in [
                ("training", "eval_exclusions", ["r"]), ("training", "eval_exclusions", ["h"]),
                ("training", "languages", ["en", lang]), ("training", "tokenizer_sha256", "other"),
                ("metrics", "onnx_sha256", "other"), ("metrics", "onnx_parity", {"passed": False}),
                ("correspondingSource", "script", "tools/lm_training/train_multilang_lm.py")
            ]:
                bad = {**meta, section: {**meta[section], field: invalid}}
                with self.subTest(section=section, field=field), self.assertRaisesRegex(ValueError, "evidence"):
                    um.check_v3_report(item, "zip", bad, report)

    def test_missing_source_and_incompatible_logits_block_updates(self):
        self.bundle("de")
        self.source.return_value = "c" * 64
        with self.assertRaisesRegex(ValueError, "training source mismatch"):
            self.update("v3")
        self.inference.assert_not_called()
        self.source.return_value = "b" * 64
        self.inference.side_effect = ValueError("Incompatible stateless logits")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.update("v3")
        self.inference.assert_called_once_with(b"onnx", {})
        self.assertFalse(self.catalog.exists())

    def test_source_modules_are_pinned_to_the_training_run(self):
        ref = {"repository": "https://github.com/pkb-rocks/plektra", "gitRevision": "a" * 40,
               "script": "tools/lm_training/train_multilang_lm.py", "scriptSha256": "b" * 64,
               "moduleSha256": {"training_loop.py": "b" * 64}}
        self.bundle("fr", override={"correspondingSource": ref, "training": {"source": ref}})
        self.source.side_effect = lambda repo, revision, name: ("c" if name.endswith("/training_loop.py") else "b") * 64
        with self.assertRaisesRegex(ValueError, "training module mismatch"):
            self.update("v3")
        self.source.side_effect = None
        self.bundle("fr", override={"correspondingSource": ref, "training": {"source": {}}})
        with self.assertRaisesRegex(ValueError, "sources disagree"):
            self.update("v3")
        self.assertFalse(self.catalog.exists())
        self.bundle("fr", override={"correspondingSource": ref, "training": {"source": ref}})
        self.update("v3")
        self.assertTrue(self.catalog.exists())

    def test_dictionary_manifest_no_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            dict_path = os.path.join(tmp, "de_base.dict")
            with open(dict_path, "wb") as f:
                f.write(b"dict-bytes")
            manifest_path = os.path.join(tmp, "dicts-manifest.json")
            assets = um.load_local_assets(tmp, "pkb-rocks", "plektra-dict", "v2")
            dict_assets = [a for a in assets if a["name"].endswith(".dict")]
            um.update_manifest(
                manifest_path,
                "dictionary",
                "v2",
                dict_assets,
                ".dict",
                {"de_base": {"name": "German", "shortDescription": "DE", "languageTag": "de"}},
            )
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(len(manifest["items"]), 1)
            self.assertEqual(manifest["items"][0]["id"], "de_base")
            self.assertEqual(manifest["items"][0]["name"], "German")


if __name__ == "__main__":
    unittest.main()
