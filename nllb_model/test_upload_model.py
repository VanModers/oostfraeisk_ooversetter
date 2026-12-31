"""Exercise publication without credentials, network or GPU."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import upload_model as gate
from tatoeba_alignment import english_target


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.folder = self.run_dir / "model"
        self.folder.mkdir()
        for name in ("config.json", "generation_config.json", "tokenizer.json",
                     "tokenizer_config.json", "model.safetensors", "training_args.bin"):
            (self.folder / name).write_bytes(b"test")
        self.rev = "a" * 40
        self.api = Mock()
        self.api.model_info.return_value = SimpleNamespace(
            sha=self.rev, siblings=[SimpleNamespace(rfilename=n) for n in
                                    ("README.md", "pytorch_model.bin", "other/file")])
        self.api.create_commit.return_value.commit_url = "mock-url"
        self.hub = SimpleNamespace(HfApi=Mock(return_value=self.api),
                                   CommitOperationAdd=SimpleNamespace,
                                   CommitOperationDelete=SimpleNamespace)
        self.old = self.report(gate.REPO)
        self.new = self.report(str(self.folder))
        self.new["export_sha256"] = gate.fingerprint(self.folder)

    def report(self, model):
        import hashlib
        report = {"arguments": {"model_path": model, "revision": self.rev,
                                "num_beams": 1, "batch_size": 8},
                  "model_revision": self.rev, "dtype": "torch.bfloat16", "versions": {},
                  "directions": {}, "benchmark_sha256": {}}
        columns = []
        for name in ("german.txt", "eastfrisian.txt"):
            data = (gate.BENCHMARK / name).read_bytes().replace(b"\r\n", b"\n")
            report["benchmark_sha256"][name] = hashlib.sha256(data).hexdigest()
            columns.append([s.strip() for s in data.decode().splitlines()])
        for direction in gate.DIRECTIONS:
            report["directions"][direction] = {
                "chrf": 85, "bleu": 70, "chrf_signature": "chrF", "bleu_signature": "BLEU",
                "samples": [dict(pair_index=i, source=s, reference=t, prediction=t)
                            for i, (s, t) in enumerate(zip(*columns))]}
            columns.reverse()
        return report

    def execute(self, *args):
        for name, report in (("baseline", self.old), ("candidate", self.new)):
            (self.run_dir / (name + ".json")).write_text(json.dumps(report), encoding="utf-8")
        with patch.dict(sys.modules, {"huggingface_hub": self.hub}), \
                patch.object(sys, "argv", ["gate", str(self.run_dir), *args]):
            gate.main()

    def test_small_drop_publishes_inference_files_and_aggregate_scores(self):
        self.new["directions"]["de-frs"].update(chrf=84.5, bleu=69)
        self.execute("--publish")
        args = self.api.create_commit.call_args.kwargs
        self.assertEqual(args["parent_commit"], self.rev)
        self.assertEqual(args["revision"], "main")
        self.assertEqual({op.path_in_repo for op in args["operations"]},
                         set(self.new["export_sha256"]) | {"pytorch_model.bin", "benchmark_results.json"})
        self.assertIn("de-frs | 69.00 (-1.00) | 84.50 (-0.50)", args["commit_description"])
        self.assertIn("frs-de | 70.00 (+0.00) | 85.00 (+0.00)", args["commit_description"])
        summary = next(op.path_or_fileobj for op in args["operations"]
                       if op.path_in_repo == "benchmark_results.json")
        report = json.loads(summary)
        self.assertEqual(report["scores"]["candidate"]["de-frs"], {"bleu": 69, "chrf": 84.5})
        self.assertEqual(report["scores"]["baseline"]["frs-de"], {"bleu": 70, "chrf": 85})
        self.assertEqual(report["pairs"], 300)
        self.assertEqual(report["benchmark_sha256"], self.new["benchmark_sha256"])
        for private in (b"samples", b"prediction", b"model_path", b"arguments"):
            self.assertNotIn(private, summary)

    def test_dry_run_and_regressions_never_upload(self):
        self.execute()
        for direction in gate.DIRECTIONS:
            for metric, limit in gate.LIMITS.items():
                scores = self.new["directions"][direction]
                scores[metric] -= limit + 0.01
                self.execute("--publish")
                scores[metric] = self.old["directions"][direction][metric]
        self.hub.HfApi.assert_not_called()

    def test_incomplete_nonfinite_or_incompatible_reports(self):
        scores = self.new["directions"]["de-frs"]
        for updates in ({"bleu": float("nan")}, {"chrf": float("inf")},
                        {"samples": scores["samples"][:-1]}, {"bleu_signature": "changed"}):
            with patch.dict(scores, updates), self.assertRaises(ValueError):
                gate.compare(self.old, self.new, self.folder)
        self.new["benchmark_sha256"]["german.txt"] = "changed"
        with self.assertRaises(ValueError):
            self.execute("--publish")
        self.api.create_commit.assert_not_called()

    def test_stale_revision_and_changed_weights(self):
        self.api.model_info.return_value.sha = "b" * 40
        with self.assertRaises(RuntimeError):
            self.execute("--publish")
        (self.folder / "model.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.execute("--publish")
        self.api.create_commit.assert_not_called()

    def test_names(self):
        self.assertEqual(english_target("I saw Tom.", "Ich sah Thomas.", "Ik sağ Thomas."), "Ik sağ Tom.")
        self.assertEqual(english_target("Tom and Thomas", "Tom und Thomas", "Tom un Thomas"), "Tom un Thomas")
        self.assertEqual(english_target("Thomas", "Thomas", "Thomas"), "Thomas")


if __name__ == "__main__":
    unittest.main()
