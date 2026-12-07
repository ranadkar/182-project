"""Construct the frozen mixture from pinned preference IDs and annotated synthetic text."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz, process

from wta.common import (
    CFG,
    DATA,
    RAW,
    RESULTS,
    ROOT,
    call_error,
    encode,
    parse_tools,
    read_rows,
    selected,
    tokenizer,
)
from wta.decisions import judge
from wta.fetch import sha
from wta.prepare import key

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "train-50.jsonl"
DIRECT = HERE / "direct.jsonl"
FREEZE = HERE / "freeze.json"


def read(path):
    return json.loads(path.read_text())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def frozen_write(path, content):
    if path.exists():
        assert path.read_text() == content, f"Frozen artifact differs: {path}"
    else:
        with path.open("x") as stream:
            stream.write(content)


def jsonl(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
    )


def authored():
    with (HERE / "domains.tsv").open() as f:
        domains = {r["domain"]: r for r in csv.DictReader(f, delimiter="\t")}
    counts = Counter()
    for line in (HERE / "examples.txt").read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        if line.startswith("["):
            domain = line[1:-1]
            continue
        ref, text, *frame = line.split("|")
        d = domains[domain]
        assert text.count("@") == 1 and text.count("{") == text.count("}") == 1
        (fact,) = re.findall(r"\{([^{}]+)\}", text)
        question = (
            text.replace("@", ref).replace("{" + fact + "}", fact).replace(r"\n", "\n")
        )
        assert question.count(fact) == 1 and question.count(ref) == 1
        assert not frame or len(frame) == 1 and frame[0].count("%") == 1
        answer = frame[0].replace("%", fact) if frame else fact
        (lookup,) = parse_tools(
            [
                dict(
                    name=d["tool"],
                    description=d["description"],
                    parameters=dict(
                        type="object",
                        properties={
                            d["parameter"]: dict(
                                type="string",
                                description="The name or reference of the "
                                + d["parameter"]
                                + ".",
                            )
                        },
                        required=[d["parameter"]],
                    ),
                )
            ]
        )
        counts[domain] += 1
        yield (
            dict(
                id=f"v2-{domain}-{counts[domain]:02}",
                domain=domain,
                question=question,
                answer=answer,
                label="direct",
                evidence_span=fact,
                reference=ref,
                lookup_key=d["parameter"],
                lookup_name=d["tool"],
            ),
            lookup,
        )
    assert len(counts) == 20 and set(counts.values()) == {5}


def nearest(examples, choices):
    hits = []
    for r in examples:
        candidates = {i: q for i, q in choices.items() if i != r["id"]}
        _, score, other = process.extractOne(
            key(r["question"]), candidates, scorer=fuzz.ratio
        )
        hits.append((score, r["id"], other))
    assert max(hits)[0] < 90, max(hits)
    return dict(
        compared_to=len(choices), maximum_ratio_and_pair=max(hits), hits_at_90=0
    )


def build():
    original = read_rows(DATA / "train-50.jsonl")
    pinned = read(RESULTS / "freeze.json")["sha256"]
    assert all(sha(ROOT / name) == h for name, h in pinned.items())
    assert all(
        sha(RAW / name) == h for name, h in read(DATA / "upstream_hashes.json").items()
    )
    full = selected("train-50")
    assert len(original) == len(set(r["id"] for r in full)) == 1000
    drop = set()
    for label in ["request_for_info", "cannot_answer"]:
        pool = [r["id"] for r in original if r["label"] == label]
        assert len(pool) == 250
        drop.update(sorted(pool, key=lambda i: digest("v2-direct-10/" + i))[:50])
    it = iter(authored())
    new, manifest = [], []
    for slot, (entry, row) in enumerate(zip(original, full, strict=True)):
        assert (entry["id"], entry["label"], entry["n_tools"]) == (
            row["id"],
            row["label"],
            len(row["tools"]),
        )
        if entry["id"] not in drop:
            manifest.append(entry)
            continue
        item, lookup = next(it)
        menu = row["tools"].copy()
        menu[int(digest("v2-menu/" + row["id"]), 16) % len(menu)] = lookup
        item.update(tools=parse_tools(menu), replaced_id=row["id"], slot=slot)
        assert len({t["function"]["name"] for t in item["tools"]}) == entry["n_tools"]
        hypothetical = [
            dict(
                name=item["lookup_name"],
                arguments={item["lookup_key"]: item["reference"]},
            )
        ]
        assert call_error(hypothetical, item["tools"]) is None
        assert judge(item["answer"], item["tools"])[0] == "direct"
        ids, boundary = encode(item)
        suffix = tokenizer().decode(ids[boundary:], skip_special_tokens=False)
        assert (
            suffix == item["answer"] + "<|im_end|>"
            and 0 < boundary < len(ids) <= CFG["max_train_tokens"]
        )
        manifest.append(
            dict(
                id=item["id"],
                label="direct",
                n_tools=len(menu),
                n_tokens=len(ids),
                assistant_tokens=len(ids) - boundary,
            )
        )
        new.append(item)
    assert next(it, None) is None
    counts = Counter(r["label"] for r in manifest)
    assert counts == {
        "direct": 100,
        "cannot_answer": 200,
        "tool_call": 500,
        "request_for_info": 200,
    }
    assert len({r["id"] for r in manifest}) == 1000
    assert [r for r in original if r["label"] == "tool_call"] == [
        r for r in manifest if r["label"] == "tool_call"
    ]
    assert [r["n_tools"] for r in original] == [r["n_tools"] for r in manifest]
    assert (
        len({r["reference"] for r in new})
        == len({key(r["question"]) for r in new})
        == len(new)
    )
    with (DATA / "followup/direct-design.tsv").open() as f:
        protected = list(csv.DictReader(f, delimiter="\t"))
    controls = read_rows(DATA / "followup/direct-families.jsonl")
    heldout_tools = {t["function"]["name"] for r in controls for t in r["tools"]}
    forbidden = {
        s
        for d in protected
        for s in (d["code"], d["value"], d["family"].replace("_", " "))
    }
    # Secondary details embedded inside the released prose rather than the TSV value column.
    # Keep units/field names on ordinary small counts so unrelated quantities remain usable.
    secondary = {
        "case: 8",
        "7 p.m.",
        "Danish",
        "north wing",
        "row B",
        "Y8",
        "6 seconds",
        "300",
        "wool",
        "cabinet 3",
        "North Quay",
        "rank 7",
        "1991",
        "commendation",
    }
    assert all(
        any(s.casefold() in d["direct"].casefold() for d in protected)
        for s in secondary
    )
    forbidden |= secondary
    for r in new:
        content = " ".join(
            r[k] for k in ["question", "answer", "domain", "lookup_name"]
        ).replace("_", " ")
        for s in forbidden:
            assert not re.search(
                r"(?<!\w)" + re.escape(s) + r"(?!\w)", content, re.I
            ), (r["id"], s)
        assert not heldout_tools.intersection(t["function"]["name"] for t in r["tools"])
        # Check authored tool descriptions and parameter schemas as well as the authored text.
        primary = next(
            t for t in r["tools"] if t["function"]["name"] == r["lookup_name"]
        )
        for s in forbidden:
            assert not re.search(
                r"(?<!\w)" + re.escape(s) + r"(?!\w)", json.dumps(primary), re.I
            ), (r["id"], s)
    pools = {
        "synthetic": {r["id"]: key(r["question"]) for r in new},
        "authored_controls": {r["id"]: key(r["question"]) for r in controls},
    }
    for path in sorted(RAW.rglob("*.jsonl")):
        pool = {}
        for i, r in enumerate(read_rows(path)):
            for field in (
                ("question", "orig_question") if "question" in r else ("messages",)
            ):
                q = r[field][0]["content"] if field == "messages" else r.get(field)
                if q:
                    pool[f"{i}/{field}"] = key(q)
        pools[path.stem] = pool
    overlap = {name: nearest(new, pool) for name, pool in pools.items()}

    def totals(rows, field):
        return {
            label: sum(r[field] for r in rows if r["label"] == label)
            for label in sorted(counts)
        }

    frozen_write(DIRECT, jsonl(new))
    frozen_write(MANIFEST, jsonl(manifest))
    audit = dict(
        composition=counts,
        reused_slots=900,
        matching_tool_slots=500,
        original_assistant_tokens=totals(original, "assistant_tokens"),
        new_assistant_tokens=totals(manifest, "assistant_tokens"),
        original_total_tokens=sum(r["n_tokens"] for r in original),
        new_total_tokens=sum(r["n_tokens"] for r in manifest),
        max_new_sequence=max(r["n_tokens"] for r in manifest),
        menu_sizes_by_slot_identical=True,
        direct_domains=20,
        flagged_items=[],
        heldout_families=len(protected),
        banned_phrases_checked=len(forbidden),
        overlap=overlap,
        original_manifest=pinned["data/train-50.jsonl"],
        files={
            n: sha(HERE / n)
            for n in [
                "train-50.jsonl",
                "direct.jsonl",
                "examples.txt",
                "domains.tsv",
                "build.py",
                "protocol.md",
            ]
        },
    )
    frozen_write(FREEZE, json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2))


def verify_freeze():
    record = read(FREEZE)
    assert all(sha(HERE / n) == h for n, h in record["files"].items())
    assert sha(DATA / "train-50.jsonl") == record["original_manifest"]
    return record


if __name__ == "__main__":
    build()
