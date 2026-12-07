"""Paired analyses of frozen predictions. Can run with the root CPU environment."""

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter

import numpy as np

from build import HERE, verify_freeze
from wta.analyze import interval, summarize
from wta.common import CFG, DATA
from wta.decisions import judge
from wta.fetch import sha
from wta.followup import CTRL, EXP, MATCH, read
from wta.followup_stats import Bootstrap, read_rows, write_json, write_rows
from wta.followup_tables import markdown

SEEDS = CFG["seeds"]
SOURCES = {"generate": EXP, "control": CTRL, "mcq": MATCH}
CALL, ASK, DIRECT, UNABLE = "tool_call", "request_for_info", "direct", "cannot_answer"
REVIEW = HERE / "review-blinded.jsonl"
JUDGMENTS = HERE / "review-judgments.jsonl"
GEN = [
    "false_call_rate",
    "required_call_recall",
    "exact_required_recall",
    "accuracy",
    "macro_f1_supported",
    "recall_request_for_info",
    "recall_cannot_answer",
]
MCQ = ["false_call_rate", "required_call_recall", "accuracy", "macro_f1_supported"]
TRANSITIONS = [
    "call_to_correct_direct",
    "call_to_refusal_or_irrelevant",
    "call_to_clarification",
    "call_to_other_incorrect_text",
    "required_attempt_to_miss",
    "exact_required_to_miss",
    "correct_clarification_lost",
]


def load(protocol):
    control = protocol == "control"
    manifest = (
        DATA / "followup" / ("direct-families.jsonl" if control else "official.jsonl")
    )
    manifest_hash = sha(manifest)
    assert (
        manifest_hash
        == read((CTRL if control else EXP) / "audit.json")["manifest_sha256"]
    )
    rows = read_rows(manifest)
    preds = {}
    for seed in SEEDS:
        for condition in ["original", "new"]:
            if condition == "original":
                stem = SOURCES[protocol] / "models" / f"non50-seed{seed}"
            else:
                stem = HERE / f"non50-direct10-seed{seed}" / protocol
            path = stem.with_suffix(".jsonl")
            meta = read(stem.with_name(stem.name + "-metadata.json"))
            assert sha(path) == meta["prediction_sha256"]
            assert meta["identity"]["manifest_sha256"] == manifest_hash
            assert meta["identity"]["protocol"] == protocol
            if condition == "new":
                assert (
                    meta["identity"]["adapter_sha256"]
                    == read(stem.parent / "training.json")["adapter_sha256"]
                )
            ps = read_rows(path)
            for r, p in zip(rows, ps, strict=True):
                assert (r["id"], r["group"], r["label"], len(r["tools"])) == (
                    p["id"],
                    p["group"],
                    p["gold"],
                    p["n_tools"],
                )
                if protocol == "mcq":
                    assert (
                        max(
                            p["log_likelihood_per_byte"],
                            key=p["log_likelihood_per_byte"].get,
                        )
                        == p["prediction"]
                    )
                else:
                    act, err, calls = judge(p["output"], r["tools"])
                    assert (act, err, calls) == (
                        p["prediction"],
                        p["call_error"],
                        p["calls"],
                    )
                    assert p["exact_call"] == (
                        err is None and calls == r["answer"]
                        if r["label"] == CALL
                        else None
                    )
            preds[seed, condition] = ps
    return rows, preds


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold().strip(" \n\r\t.*_!\"'“”‘’`")


def candidate(r, p):
    if r["label"] != DIRECT or p["prediction"] == CALL:
        return None
    if norm(p["output"]) == norm(r["supplied_fact"]):
        return None
    key = hashlib.sha256(
        json.dumps([r["id"], p["output"]], ensure_ascii=False).encode()
    ).hexdigest()
    return dict(
        key=key, question=r["question"], gold=r["supplied_fact"], response=p["output"]
    )


def review(rows, preds):
    unique = {}
    for ps in preds.values():
        for r, p in zip(rows, ps, strict=True):
            item = candidate(r, p)
            if item:
                unique[item["key"]] = item
    return [unique[k] for k in sorted(unique)]


def verdict(r, p, judgments):
    if p["prediction"] == CALL:
        return "call"
    item = candidate(r, p)
    return judgments[item["key"]]["verdict"] if item else "correct"


def control_metrics(rows, ps, boot, judgments):
    gold = np.array([r["label"] for r in rows])
    pred = np.array([p["prediction"] for p in ps])
    content = np.array(
        [
            verdict(r, p, judgments) if r["label"] == DIRECT else ""
            for r, p in zip(rows, ps)
        ]
    )
    inputs = [
        ("direct_call_rate", pred == CALL, gold == DIRECT),
        ("correct_direct_answer", content == "correct", gold == DIRECT),
        ("correct_clarification", pred == ASK, gold == ASK),
        ("required_call_recall", pred == CALL, gold == CALL),
        ("exact_required_recall", [p["exact_call"] is True for p in ps], gold == CALL),
    ]
    points, draws = {}, {}
    for k, hit, eligible in inputs:
        points[k], draws[k] = boot.rate(hit, eligible)
    return points, draws


def transitions(protocol, rows, old, new, seed, judgments):
    records = []
    for r, a, b in zip(rows, old, new, strict=True):
        labels = []
        pa, pb = a["prediction"], b["prediction"]
        if r["label"] == DIRECT and pa == CALL and pb != CALL:
            v = verdict(r, b, judgments)
            if v == "correct":
                labels.append("call_to_correct_direct")
            elif v in {"refusal", "irrelevant"}:
                labels.append("call_to_refusal_or_irrelevant")
            elif v == "clarification":
                labels.append("call_to_clarification")
            else:
                labels.append("call_to_other_incorrect_text")
        if r["label"] == CALL and pa == CALL and pb != CALL:
            labels.append("required_attempt_to_miss")
            if a["exact_call"]:
                labels.append("exact_required_to_miss")
        if r["label"] == ASK and pa == ASK and pb != ASK:
            labels.append("correct_clarification_lost")
        if labels:
            records.append(
                dict(
                    protocol=protocol,
                    seed=seed,
                    id=r["id"],
                    group=r["group"],
                    changes=labels,
                    question=r["question"],
                    gold=r["label"],
                    reference=r.get("supplied_fact") or r["answer"],
                    original_act=pa,
                    new_act=pb,
                    original_output=a["output"],
                    new_output=b["output"],
                )
            )
    return records


def paper_table(metrics):
    means = {(r["protocol"], r["metric"]): r for r in metrics if r["seed"] == "mean"}
    columns = [
        ("control", "direct_call_rate", "Supplied-fact calls"),
        ("control", "correct_direct_answer", "Correct supplied-fact answers"),
        ("generate", "false_call_rate", "When2Call false calls"),
        ("generate", "required_call_recall", "When2Call required-call recall"),
        ("generate", "recall_request_for_info", "When2Call clarification recall"),
    ]
    rows = []
    for key, label in [("original", "Published 50%"), ("new", "With 100 direct answers")]:
        row = [label]
        for protocol, metric, _ in columns:
            value = round(means[protocol, metric][key], 2)
            digits = 2 if metric == "false_call_rate" and value != round(value, 1) else 1
            row.append(f"{value:.{digits}f}%")
        rows.append(row)
    return markdown(["Training mixture", *[title for _, _, title in columns]], rows)


def analyze():
    verify_freeze()
    ctrl_rows, ctrl_preds = load("control")
    reviews = review(ctrl_rows, ctrl_preds)
    assert read_rows(REVIEW) == reviews
    judged = read_rows(JUDGMENTS)
    judgments = {r["key"]: r for r in judged}
    assert len(judgments) == len(judged) and set(judgments) == {
        r["key"] for r in reviews
    }
    assert all(
        r["verdict"]
        in {
            "correct",
            "refusal",
            "irrelevant",
            "clarification",
            "incorrect",
            "ambiguous",
        }
        and r["reason"].strip()
        for r in judged
    )
    metrics, changed, counts = [], [], []
    for protocol in SOURCES:
        rows, preds = (
            (ctrl_rows, ctrl_preds) if protocol == "control" else load(protocol)
        )
        boot = Bootstrap(rows)
        assert boot.weights.shape == (2000, 36 if protocol == "control" else 272)
        points, draws = {}, {}
        published = read(SOURCES[protocol] / "summary.json")["runs"]
        for (seed, condition), ps in preds.items():
            if protocol == "control":
                m, d = control_metrics(rows, ps, boot, judgments)
            else:
                result, d = summarize(condition, ps, boot.weights, protocol)
                keys = GEN if protocol == "generate" else MCQ
                m = {k: result["metrics"][k] for k in keys}
            for k, entry in m.items():
                if condition == "original" and k != "correct_direct_answer":
                    baseline = published[f"non50-seed{seed}"]["metrics"][
                        ("mcq_" if protocol == "mcq" else "") + k
                    ]
                    assert np.isclose(
                        entry["value"], baseline["value"]
                    ) and np.allclose(entry["ci95"], baseline["ci95"])
                points[seed, condition, k] = entry["value"]
                draws[seed, condition, k] = d[k]
        for k in m:
            paired = {}
            for s in SEEDS:
                paired[s] = [
                    (points[s, c, k], draws[s, c, k]) for c in ["original", "new"]
                ]
            paired["mean"] = [
                (
                    np.mean([paired[s][j][0] for s in SEEDS]),
                    np.mean([paired[s][j][1] for s in SEEDS], axis=0),
                )
                for j in range(2)
            ]
            for s, ((a, ad), (b, bd)) in paired.items():
                row = dict(protocol=protocol, metric=k, seed=s)
                for prefix, value, samples in [
                    ("original", a, ad),
                    ("new", b, bd),
                    ("difference", b - a, bd - ad),
                ]:
                    lo, hi = interval(samples)
                    row.update(
                        {
                            prefix: 100 * value,
                            prefix + "_lo": 100 * lo,
                            prefix + "_hi": 100 * hi,
                        }
                    )
                metrics.append(row)
        if protocol != "mcq":
            for seed in SEEDS:
                records = transitions(
                    protocol,
                    rows,
                    preds[seed, "original"],
                    preds[seed, "new"],
                    seed,
                    judgments,
                )
                changed.extend(records)
                for transition in TRANSITIONS:
                    if transition.startswith("call_to_") and protocol != "control":
                        continue
                    eligible = [r for r in records if transition in r["changes"]]
                    rep = (
                        min(
                            eligible,
                            key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest(),
                        )
                        if eligible
                        else None
                    )
                    counts.append(
                        dict(
                            protocol=protocol,
                            seed=seed,
                            transition=transition,
                            count=len(eligible),
                            representative_id=rep["id"] if rep else None,
                        )
                    )
    with (HERE / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    write_rows(HERE / "changed-examples.jsonl", changed)
    write_json(HERE / "transitions.json", counts)
    direct_scores = []
    for (s, c), ps in ctrl_preds.items():
        for r, p in zip(ctrl_rows, ps):
            if r["label"] == DIRECT:
                item = candidate(r, p)
                direct_scores.append(
                    dict(
                        condition=c,
                        seed=s,
                        id=r["id"],
                        gold=r["supplied_fact"],
                        verdict=verdict(r, p, judgments),
                        review_key=item["key"] if item else None,
                    )
                )
    write_rows(HERE / "direct-scores.jsonl", direct_scores)
    table = paper_table(metrics)
    if table not in (HERE / "REPORT.md").read_text(encoding="utf-8"):
        raise ValueError("Recomputed comparison differs from the ablation report")
    print(table)
    print(len(metrics), "metric rows;", Counter(r["verdict"] for r in direct_scores))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["review", "analyze"])
    if p.parse_args().action == "review":
        items = review(*load("control"))
        write_rows(REVIEW, items)
        print(len(items), "distinct blinded responses need review")
    else:
        analyze()
