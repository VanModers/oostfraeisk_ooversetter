"""Compare a fresh pair of validator reports. Publishing requires --publish."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

REPO = "VanModers114/East_Frisian_NLLB_Model"
LIMITS = {"chrf": 0.5, "bleu": 1.0}
DIRECTIONS = ("de-frs", "frs-de")
BENCHMARK = Path(__file__).resolve().parents[1] / "validation data"
FILES = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "added_tokens.json", "special_tokens_map.json", "sentencepiece.bpe.model",
         "tokenizer.model", "model.safetensors", "model.safetensors.index.json"}
LEGACY = {"pytorch_model.bin", "pytorch_model.bin.index.json"}


def inference_file(name):
    return name in FILES or bool(re.fullmatch(r"model-\d+-of-\d+\.safetensors", name))


def fingerprint(folder):
    files = {}
    for path in sorted(folder.iterdir()):
        if inference_file(path.name):
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Invalid export file {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[path.name] = digest.hexdigest()
    required = {"config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"}
    if not required.issubset(files):
        raise ValueError(f"Incomplete export: {required.difference(files)}")
    shards = {name for name in files if name.startswith("model-")}
    if "model.safetensors.index.json" in files:
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        if not shards or shards != set(index["weight_map"].values()) or "model.safetensors" in files:
            raise ValueError("Invalid safetensors shard set")
    elif shards or "model.safetensors" not in files:
        raise ValueError("Missing or ambiguous safetensors weights")
    return files


def compare(baseline, candidate, folder):
    revision = baseline["model_revision"]
    if (baseline["arguments"]["model_path"] != REPO or not re.fullmatch("[0-9a-f]{40}", revision)
            or baseline["arguments"]["revision"] != revision):
        raise ValueError("Expected the pinned published model")
    if Path(candidate["arguments"]["model_path"]).resolve() != folder.resolve():
        raise ValueError("Wrong candidate path")
    for key in ("versions", "dtype"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Different {key}")
    columns = {}
    for name in ("german.txt", "eastfrisian.txt"):
        data = (BENCHMARK / name).read_bytes().replace(b"\r\n", b"\n")
        columns[name] = [s.strip() for s in data.decode().splitlines()]
        for report in (baseline, candidate):
            if report["benchmark_sha256"][name] != hashlib.sha256(data).hexdigest():
                raise ValueError("Benchmark changed")
    pairs = list(zip(*columns.values(), strict=True))
    if len(pairs) != 300 or not all(a and b for a, b in pairs):
        raise ValueError("Expected 300 complete benchmark pairs")
    deltas = {}
    for direction in DIRECTIONS:
        old, new = (r["directions"][direction] for r in (baseline, candidate))
        for report, scores in ((baseline, old), (candidate, new)):
            args = report["arguments"]
            if args["num_beams"] != 1 or args["batch_size"] != baseline["arguments"]["batch_size"]:
                raise ValueError("Incompatible generation settings")
            for i, (sample, pair) in enumerate(zip(scores["samples"], pairs, strict=True)):
                expected = pair if direction == "de-frs" else pair[::-1]
                if (sample["pair_index"] != i or (sample["source"], sample["reference"]) != expected
                        or not isinstance(sample["prediction"], str)):
                    raise ValueError(f"Invalid {direction} sample {i}")
        deltas[direction] = {}
        for metric in LIMITS:
            if old[metric + "_signature"] != new[metric + "_signature"]:
                raise ValueError("Scoring settings changed")
            for value in (old[metric], new[metric]):
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 100:
                    raise ValueError(f"Invalid {metric} score")
            deltas[direction][metric] = new[metric] - old[metric]
    passed = all(scores[key] >= -limit for scores in deltas.values() for key, limit in LIMITS.items())
    scores = {
        label: {direction: {metric: report["directions"][direction][metric] for metric in LIMITS}
                for direction in DIRECTIONS}
        for label, report in (("baseline", baseline), ("candidate", candidate))
    }
    return {
        "passed": passed, "delta": deltas, "max_drop": LIMITS, "baseline": revision,
        "scores": scores, "pairs": len(pairs), "benchmark_sha256": candidate["benchmark_sha256"],
        "num_beams": candidate["arguments"]["num_beams"], "dtype": candidate["dtype"],
        "versions": candidate["versions"],
        "signatures": {metric: candidate["directions"]["de-frs"][metric + "_signature"]
                       for metric in LIMITS},
    }


def commit_description(decision):
    lines = [
        f"Reviewed benchmark, {decision['pairs']} pairs per direction, greedy decoding",
        f"Compared with {decision['baseline']}",
        "",
        "Direction | BLEU (change) | chrF (change)",
        "--- | --- | ---",
    ]
    for direction in DIRECTIONS:
        scores = decision["scores"]["candidate"][direction]
        delta = decision["delta"][direction]
        lines.append(f"{direction} | {scores['bleu']:.2f} ({delta['bleu']:+.2f}) | "
                     f"{scores['chrf']:.2f} ({delta['chrf']:+.2f})")
    return "\n".join(lines)


def publish(api, folder, expected_files, decision):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    if not decision["passed"] or fingerprint(folder) != expected_files:
        raise ValueError("Rejected or changed candidate")
    revision = decision["baseline"]
    info = api.model_info(REPO, revision="main")
    if info.sha != revision:
        raise RuntimeError("Published model changed during training. Re-evaluate against main.")
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name))
                  for name in expected_files]
    operations.append(CommitOperationAdd(
        path_in_repo="benchmark_results.json",
        path_or_fileobj=(json.dumps(decision, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    ))
    for item in info.siblings:
        name = item.rfilename
        if name not in expected_files and (inference_file(name) or name in LEGACY
                                            or re.fullmatch(r"pytorch_model-\d+-of-\d+\.bin", name)):
            operations.append(CommitOperationDelete(path_in_repo=name))
    result = api.create_commit(repo_id=REPO, revision="main", parent_commit=revision,
                               operations=operations, commit_message="Update benchmarked East Frisian NLLB model",
                               commit_description=commit_description(decision))
    return result.commit_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    folder = args.run / "model"
    baseline, candidate = [json.loads((args.run / name).read_text(encoding="utf-8"))
                           for name in ("baseline.json", "candidate.json")]
    decision = compare(baseline, candidate, folder)
    destination = args.run / "decision.json"
    destination.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not decision["passed"]:
        print("Rejected. Keeping the published model unchanged.")
    elif args.publish:
        from huggingface_hub import HfApi
        decision["published"] = publish(HfApi(token=True), folder, candidate["export_sha256"], decision)
        destination.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
        print("Published", decision["published"])
    else:
        print("Passed. Dry run, no upload requested.")


if __name__ == "__main__":
    main()
