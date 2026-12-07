"""Regenerate the CS 182 evaluation results from the frozen prediction files."""

import base64
import hashlib
import io
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1] / "when-to-act"


def svg_contents(data):
    """Compare the drawing, including pixels, across Matplotlib's native backends."""
    root = ET.fromstring(data)
    href = "{http://www.w3.org/1999/xlink}href"
    for node in root.iter():
        if node.tag == "{http://www.w3.org/2000/svg}path" and "d" in node.attrib:
            node.set("d", re.sub(r"(?<!\S)-0(?=\s|$)", "0", node.attrib["d"]))
        elif node.tag == "{http://www.w3.org/2000/svg}image":
            prefix, payload = node.attrib[href].split(",", 1)
            if prefix != "data:image/png;base64":
                raise ValueError("Expected embedded PNG in manuscript SVG")
            with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
                pixels = hashlib.sha256(im.convert("RGBA").tobytes()).hexdigest()
                node.set(href, f"{im.width}x{im.height}/{pixels}")
    # Content-derived marker and image IDs change with their serialization.
    ids = {}
    return re.sub(
        r"\b(?:m|image)[0-9a-f]{10}\b",
        lambda m: ids.setdefault(m[0], f"asset{len(ids)}"),
        ET.tostring(root, encoding="unicode"),
    )


def verify(manifest):
    for line in (PROJECT / manifest).read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = PROJECT / name
        # PDF rendering can depend on the platform's font libraries.
        if path.suffix == ".pdf":
            if not path.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Missing or invalid figure: {name}")
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected and path.suffix == ".svg":
            # Use a checksum-verified reference even when regenerating a deleted figure.
            reference = subprocess.check_output(
                ["git", "show", f"HEAD:when-to-act/{name}"], cwd=PROJECT
            )
            if (
                hashlib.sha256(reference).hexdigest() == expected
                and svg_contents(reference) == svg_contents(path.read_bytes())
            ):
                continue
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name} (expected {expected}, got {actual})")


def main():
    if os.name == "nt" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=str(PROJECT / "src"),
        MPLCONFIGDIR=str(PROJECT.parent / ".cache/matplotlib"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=PROJECT, env=env, check=True)

    verify("results/prediction-and-loss.sha256")
    for phase in ("expanded", "matched"):
        print(f"Rebuilding {phase} estimates and figures...", flush=True)
        for module in ("stats", "tables", "figures"):
            run("-m", f"wta.followup_{module}", phase)
    print("Rebuilding the authored control...", flush=True)
    run("-m", "wta.followup_control_stats")
    run("paper/build_figures.py")
    verify("data/followup/outputs.sha256")

    print("Rebuilding the direct-answer ablation from both fitted seeds...", flush=True)
    ablation = "results/direct-answer-ablation"
    run(f"{ablation}/analyze.py", "analyze")
    verify(f"{ablation}/reproduction.sha256")

    tables = PROJECT / "results/expanded-generation/tables.md"
    print(tables.read_text(encoding="utf-8").partition("### Per-model counts")[0].strip())
    print("\nV1 and V2 numerical results, paired intervals and manuscript figures verified.")
    print("Ablation table: when-to-act/results/direct-answer-ablation/metrics.csv")


if __name__ == "__main__":
    main()
