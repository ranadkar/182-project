"""Run the published trainer with experiment-local data and output routing."""

import argparse
import math
import random
from unittest.mock import patch

import torch

from build import DIRECT, FREEZE, HERE, MANIFEST, read, verify_freeze
from wta import train as trainer
from wta.common import (
    CFG,
    DATA,
    MODEL,
    RAW,
    RESULTS,
    ROOT,
    encode,
    read_rows,
    selected,
    write_json,
)
from wta.fetch import sha
from wta.model import load_model, metadata_for


def name(seed):
    return f"non50-direct10-seed{seed}"


def training_rows():
    merged = {r["id"]: r for r in selected("train-50") + read_rows(DIRECT)}
    return [merged[r["id"]] for r in read_rows(MANIFEST)]


def preflight():
    verify_freeze()
    old = read(RESULTS / "non50-seed182/training.json")
    current = metadata_for("direct-answer-preflight")
    for field in [
        "config",
        "packages",
        "cuda_runtime",
        "gpu",
        "lock_sha256",
        "template_sha256",
        "tokenizer_sha256",
    ]:
        assert current[field] == old[field], field
    for f in ("train.py", "model.py", "common.py", "evaluate.py", "decisions.py"):
        assert current["implementation"][f] == old["implementation"][f], f
    for base, manifest in [(MODEL, "model_hashes.json"), (RAW, "upstream_hashes.json")]:
        assert all(sha(base / n) == v for n, v in read(DATA / manifest).items())
    examples = training_rows()
    for entry, row in zip(read_rows(MANIFEST), examples, strict=True):
        ids, b = encode(row)
        assert 0 < b < len(ids) <= CFG["max_train_tokens"]
        assert (len(ids), len(ids) - b, len(row["tools"]), row["label"]) == (
            entry["n_tokens"],
            entry["assistant_tokens"],
            entry["n_tools"],
            entry["label"],
        )
    # Compare the trainer's logits slice with independent next-token CE and a prompt mask.
    row = next(r for r in examples if r["label"] == "direct")
    ids, b = encode(row)
    x = torch.tensor([ids], device="cuda")
    model = load_model().eval()
    assert model.is_loaded_in_4bit
    with torch.no_grad():
        actual = trainer.loss_on(model, (ids, b)).item()
        logits = model(input_ids=x[:, :-1], use_cache=False).logits.float()
        labels = x[:, 1:].clone()
        labels[:, : b - 1] = -100
        check = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), labels.flatten()
        ).item()
    assert math.isclose(actual, check, abs_tol=0.02), (actual, check)
    write_json(
        HERE / "preflight.json",
        dict(
            checked_rows=len(examples),
            train_source_sha256=current["implementation"]["train.py"],
            model_revision=CFG["model_revision"],
            gpu=current["gpu"],
            cuda_runtime=current["cuda_runtime"],
            driver=current["driver"],
            original_driver=old["driver"],
            same_packages=True,
            verified_backbone_and_upstream=True,
            sample_id=row["id"],
            suffix_ce=actual,
            independent_masked_ce=check,
            supervised_tokens=len(ids) - b,
        ),
    )
    print("Verified all 1,000 examples and masked CUDA loss", actual, check)


def verify_fit(seed):
    folder = HERE / name(seed)
    meta = read(folder / "training.json")
    assert read(folder / "training-inputs.json")["freeze_sha256"] == sha(FREEZE)
    orig = read(RESULTS / f"non50-seed{seed}/training.json")
    assert meta["examples"] == 1000 and meta["steps"] == 125 and meta["seed"] == seed
    assert meta["manifest_sha256"] == sha(MANIFEST)
    manifest = read_rows(MANIFEST)
    assert meta["assistant_tokens"] == sum(r["assistant_tokens"] for r in manifest)
    order = list(range(1000))
    random.Random(seed).shuffle(order)
    assert meta["training_order"] == [manifest[i]["id"] for i in order]
    original = read_rows(DATA / "train-50.jsonl")
    assert orig["training_order"] == [original[i]["id"] for i in order]
    logs = read_rows(folder / "loss.jsonl")
    assert [r["step"] for r in logs] == list(range(126))
    assert all(math.isfinite(v) for row in logs for v in row.values())
    assert [r.get("lr") for r in logs] == [
        r.get("lr") for r in read_rows(RESULTS / f"non50-seed{seed}/loss.jsonl")
    ]
    assert meta["adapter_sha256"] == sha(
        ROOT / "checkpoints" / name(seed) / "adapter_model.safetensors"
    )
    assert meta["trainable_parameters"] == orig["trainable_parameters"]
    print(
        name(seed), meta["steps"], "updates,", meta["elapsed_s"], "seconds", flush=True
    )


def fit(seed):
    verify_freeze()
    assert read(HERE / "preflight.json")["checked_rows"] == 1000
    if seed == 183:
        verify_fit(182)
    if (HERE / name(seed)).exists() or (ROOT / "checkpoints" / name(seed)).exists():
        raise FileExistsError(name(seed))
    # Only route data, run name and output paths. Dev selection, serialization, loss,
    # optimizer, shuffle order, checkpoints and trainer metadata use the released code.
    folder = HERE / name(seed)
    folder.mkdir(exist_ok=False)
    write_json(
        folder / "training-inputs.json",
        {
            "freeze_sha256": sha(FREEZE),
            "direct_sha256": sha(DIRECT),
            "manifest_sha256": sha(MANIFEST),
            "trainer_wrapper_sha256": sha(HERE / "fit.py"),
        },
    )
    rows = training_rows()

    def select(split):
        if split == "train-50":
            return rows.copy()
        assert split == "dev"
        return selected(split)

    with (
        patch.object(trainer, "RESULTS", HERE),
        patch.object(trainer, "DATA", HERE),
        patch.object(trainer, "selected", select),
        patch.object(trainer, "run_name", lambda percent, s: name(s)),
    ):
        trainer.train(50, seed)
    verify_fit(seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["preflight", "182", "183"])
    action = p.parse_args().action
    preflight() if action == "preflight" else fit(int(action))
