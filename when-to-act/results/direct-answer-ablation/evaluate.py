"""Replay the published evaluations on a local adapter, loading the backbone once."""

import argparse
import json
import os
import time

import torch
from peft import PeftModel

from build import HERE, read, verify_freeze
from fit import name, verify_fit
from wta.common import CFG, DATA, ROOT, read_rows, render, write_json, write_rows
from wta.evaluate import generate, mcq
from wta.fetch import sha
from wta.followup import CORE, CTRL, DESIGN, EXP, digest, fingerprints
from wta.model import load_model, metadata_for


def batches(rows, protocol):
    groups = [rows]
    if protocol == "generate":
        by_id = {r["id"]: r for r in rows}
        first = [by_id[r["id"]] for r in read_rows(DATA / "official-generate.jsonl")]
        groups = [first, [r for r in rows if not r["original72"]]]
        assert len(first) == 72 and all(r["original72"] for r in first)
        assert len(groups[1]) == 228
    size = 1 if protocol == "mcq" else CFG["eval_batch_size"]
    for group in groups:
        ordered = sorted(group, key=lambda r: len(render(r["question"], r["tools"])))
        for i in range(0, len(ordered), size):
            yield ordered[i : i + size]


def infer(model, pack, protocol):
    try:
        return [mcq(model, pack[0])] if protocol == "mcq" else generate(model, pack)
    except torch.OutOfMemoryError:
        if len(pack) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(pack) // 2
    return infer(model, pack[:mid], protocol) + infer(model, pack[mid:], protocol)


def run(seed):
    freeze = verify_freeze()
    for s in CFG["seeds"]:
        verify_fit(s)
    run_name = name(seed)
    folder = HERE / run_name
    ckpt = ROOT / "checkpoints" / run_name
    training = read(folder / "training.json")
    model = PeftModel.from_pretrained(load_model(), ckpt).eval()
    assert model.is_loaded_in_4bit
    meta = metadata_for(run_name)
    audit = read(EXP / "audit.json")
    assert all(
        meta["implementation"][f] == audit["original_source_hashes"][f] for f in CORE
    )
    for protocol in ["control", "generate", "mcq"]:
        official = protocol != "control"
        manifest = DESIGN / ("official.jsonl" if official else "direct-families.jsonl")
        h = sha(manifest)
        assert (
            h == (audit if official else read(CTRL / "audit.json"))["manifest_sha256"]
        )
        rows = read_rows(manifest)
        for r in rows:
            if official and protocol == "mcq":
                assert fingerprints(r) == (r["prompt_sha256"], r["candidates_sha256"])
            else:
                assert digest(render(r["question"], r["tools"])) == r["prompt_sha256"]
        identity = dict(
            seed=seed,
            run=run_name,
            protocol=protocol,
            manifest_sha256=h,
            training_manifest_sha256=freeze["files"]["train-50.jsonl"],
            direct_sha256=freeze["files"]["direct.jsonl"],
            adapter_sha256=training["adapter_sha256"],
            config_sha256=sha(ckpt / "adapter_config.json"),
            backbone=CFG["model_revision"],
            template=meta["template_sha256"],
            lock=meta["lock_sha256"],
            core=audit["original_source_hashes"],
            evaluation_script=sha(HERE / "evaluate.py"),
        )
        output = folder / f"{protocol}.jsonl"
        metadata = folder / f"{protocol}-metadata.json"
        if output.exists():
            saved = read(metadata)
            assert (
                saved["identity"] == identity
                and sha(output) == saved["prediction_sha256"]
            )
            continue
        part = output.with_suffix(".incomplete")
        marker = output.with_suffix(".resume.json")
        if part.exists():
            assert read(marker) == identity
        else:
            write_json(marker, identity)
        done = {p["id"]: p for p in read_rows(part)} if part.exists() else {}
        start = time.monotonic()
        with part.open("a") as f:
            for pack in batches(rows, protocol):
                if all(r["id"] in done for r in pack):
                    continue
                # Replay the entire batch on restart to preserve its original padding.
                for p in infer(model, pack, protocol):
                    if p["id"] not in done:
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")
                    done[p["id"]] = p
                f.flush()
                if len(done) % 48 == 0:
                    print(run_name, protocol, len(done), flush=True)
        assert len(done) == len(rows)
        tmp = output.with_suffix(".complete.tmp")
        write_rows(tmp, [done[r["id"]] for r in rows])
        write_json(
            metadata,
            dict(
                identity=identity,
                rows=len(rows),
                elapsed_s=time.monotonic() - start,
                prediction_sha256=sha(tmp),
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            ),
        )
        os.replace(tmp, output)
        part.unlink()
        marker.unlink()
        print(run_name, protocol, len(done), "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=CFG["seeds"])
    run(p.parse_args().seed)
