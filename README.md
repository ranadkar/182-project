# The Cost of Restraint

**How Fine-Tuning Mixtures Shape Tool Use in Qwen3.5-4B** · UC Berkeley CS 182

How often does a model still call a tool when it should answer in text, and how many legitimate calls does it miss as it learns to abstain? We fine-tuned Qwen3.5-4B with rank-16 QLoRA. Each mixture contains 1,000 demonstrations. We replaced 0%, 10%, 25% or 50% of the tool-call targets with clarification or inability responses and trained two adapters per mixture.

## Results

Greedy generation on all 300 When2Call judge prompts. False calls are measured on the 200 text-response cases. Required-call recall counts attempts on the 100 tool-required cases. Exact recall also requires valid function names and arguments matching the reference. Adapter rows average seeds 182 and 183.

| Non-tool share | False calls | Required-call recall | Exact recall |
|---|---:|---:|---:|
| Unmodified base (NF4) | 47.5% | 99.0% | 61.0% |
| 0% | 91.5% | 100.0% | 64.5% |
| 10% | 37.8% | 96.0% | 64.5% |
| 25% | 18.8% | 83.0% | 58.5% |
| 50% | 10.0% | 67.0% | 50.5% |

On required prompts, the original 50% adapters selected the supplied call in MCQ 99.0% of the time and generated a call 67.0% of the time.

**V2 direct-answer ablation.** We kept the same 500 tool calls and trained on 200 clarifications, 200 inability responses and 100 context-grounded direct answers. Across 36 held-out lookup families and two seeds, correct direct answers rose from 0/72 to 71/72 and redundant calls fell from 71/72 to zero. When2Call required-call recall rose to 72.5%, false calls rose to 14.25%, and clarification recall fell from 87.5% to 75.5%. [Experiment report and paired intervals](when-to-act/results/direct-answer-ablation/REPORT.md)

## Paper and models

The [paper](when-to-act/paper/paper.pdf) and its [Typst source](when-to-act/paper/main.typ) cover the original mixtures and the direct-answer ablation. All ten adapters are in the same gated Hugging Face repository. Sign in to request automatic access. [Model card](https://huggingface.co/rajnadkarni/when-to-act-qwen35-adapters) · [V2 seed 182](https://huggingface.co/rajnadkarni/when-to-act-qwen35-adapters/tree/98f927703e508dad1056eb21540fc55700a4e81e/non50-direct10-seed182) · [V2 seed 183](https://huggingface.co/rajnadkarni/when-to-act-qwen35-adapters/tree/98f927703e508dad1056eb21540fc55700a4e81e/non50-direct10-seed183)

## Reproduce the results

From a shell with Git and [uv](https://github.com/astral-sh/uv), run

```bash
git clone --branch main https://github.com/ranadkar/182-project.git
cd 182-project
uv sync --locked
uv run --locked python scripts/reproduce.py
```

Both `uv` commands run from the repository root. Once dependencies are installed, the CPU analysis runs offline with Python 3.12. It verifies the frozen predictions, regenerates the paper’s table data and figures, and recomputes the ablation’s 48 metric rows with 2,000 paired bootstrap draws. Use the generator on `main` for the 10% − 0% and 50% − 0% contrasts in Table 7. [Generation](when-to-act/results/expanded-generation/tables.md) · [Matched MCQ](when-to-act/results/matched-protocols/tables.md) · [Lookup controls](when-to-act/results/direct-answer-controls/tables.md) · [V2 estimates](when-to-act/results/direct-answer-ablation/metrics.csv)

## Training and inference

The [reproduction guide](docs/reproducibility.md) covers data filtering, the frozen CUDA environment, loading an adapter, retraining and evaluating all three protocols. Under `when-to-act/`, [configs](when-to-act/configs/) fixes the experiment, [data](when-to-act/data/) holds manifests, [src/wta](when-to-act/src/wta/) implements it and [results](when-to-act/results/) contains predictions, run metadata and statistical estimates.

## Data and attribution

We used chosen responses from the When2Call preference split and the released judge and MCQ test records. The dataset is CC BY 4.0. This repository supplies filtered manifests, normalized evaluation inputs and derived predictions. [Ross et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.174/) · [NVIDIA dataset](https://huggingface.co/datasets/nvidia/When2Call) · [upstream code](https://github.com/NVIDIA/When2Call)

The Qwen team released the base checkpoint under Apache 2.0. TeX Gyre Termes carries its own font license. A separate license for this project's original code has yet to be selected. [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [font notices](when-to-act/paper/fonts/)
