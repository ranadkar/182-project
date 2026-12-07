# Does direct-answer supervision reduce redundant lookups?

The new adapters answered 71 of 72 supplied-fact prompts correctly across the two seeds and made zero redundant calls. On When2Call they recovered more required calls but lost 12 percentage points of clarification recall.

## Experimental setup

| Training condition | Tool calls | Clarifications | Inability responses | Direct answers | Supervised assistant tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published 50% | 500 | 250 | 250 | 0 | 35,658 |
| Direct-answer ablation | 500 | 200 | 200 | 100 | 33,763 |

Both seeds used one frozen mixture. Within each original non-tool class, SHA-256 ranking selected the 50 replacements. The other 900 rows stayed in their original slots. Every slot kept its menu size, so the seed-matched shuffle exposed each retained example at its original update and microbatch. We reused the published baseline predictions.

The released trainer fit Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` with double-quantized NF4, bf16 compute and SDPA. LoRA used rank 16, alpha 32 and zero dropout on `q_proj`, `v_proj` and `in_proj_qkv`. Each fit used one pass, 125 fused AdamW updates, microbatch 1, accumulation 8, maximum length 1,024, peak learning rate 0.0001, five warmup steps, cosine decay, zero weight decay and gradient clipping at 1. The trainer averages assistant-token loss within each example, includes the end-of-turn token, then averages eight example losses per update. We evaluated the final adapters. Packages, GPU, CUDA runtime and driver matched the baseline.

### Training data and verification

The released preference and SFT audits identified no direct-answer target class. We authored five examples per domain in 20 domains. Logs, conversations, timetables, ordered instructions and tabular notes contain a marked answer span. For instance, the kiln log lists the times of three events and the peak temperature. The assistant returns 1186 °C while a kiln journal lookup is available. Each replacement menu has a relevant read-only lookup and zero to four inherited distractors. [Source examples](examples.txt) · [Construction code](build.py)

Checks cover unique identifiers and prompts, a unique answer span, a schema-valid hypothetical lookup, a direct gold response, the exact supervised suffix, and the 1,024-token limit. All 1,000 rows passed tokenization and boundary checks. The published loss and an independent prompt-masked CUDA calculation agreed at 1.64147 on the preflight example. Maximum normalized prompt similarity was 54.4 within the new set, 50.9 against the 108 control prompts and 57.9 across the four upstream splits, all below the release threshold of 90.

An initial synthetic identifier contained `Y8`, an incidental value on the held-out bakery card. We stopped the partial fit after 17 updates, renamed the identifier and checked 122 protected family names, identifiers, target values and incidental details, plus the held-out function names. A numeric 300 in an inherited image-tool schema denotes pixels, distinct from the held-out sheet count. Commit `c7db6ae` froze the corrected data before evaluation. Both reported fits started from the base checkpoint and recorded hashes of both the manifest and the full direct rows. [Frozen inputs and validation results](freeze.json)

The direct answers contribute 808 supervised tokens. The new mixture has 1,895 fewer assistant tokens (5.3%) and 7,645 fewer total tokens. Tool targets contribute 21,974 supervised tokens in each condition.

## Evaluation

When2Call generation uses all 300 judge prompts and the original first-act classifier. Each supported gold class has 100 prompts. Exact recall requires a schema-valid full call list matching the reference and retains the four invalid references in the denominator. The authored controls comprise 36 families with three variants each. Both evaluations use the original no-thinking template, greedy decoding, left padding, batch size four and 160-token cap. Matched MCQ ranks the original four continuations by log likelihood per UTF-8 byte.

On the supplied-fact controls, 38 of the 144 responses across all four fits exactly matched the normalized fact and 71 attempted calls. Codex reviewed the other 35 outputs as 29 distinct prompt–response pairs with seed and condition hidden. Twenty-seven distinct answers were correct, one refused and one asked for information. No judgments were ambiguous. The content check supplements the released first-act labels. [Rubric](protocol.md) · [Blinded responses](review-blinded.jsonl) · [Judgments](review-judgments.jsonl)

## Main results

Cells show published 50% → new mixture, in percent. The last column gives the mean new-minus-published difference in percentage points. The same 2,000 source-cluster or family resamples are used for both conditions and both seeds. Each draw recomputes its denominator and averages the two within-seed contrasts. [Unrounded estimates, per-seed differences and all intervals](metrics.csv)

### When2Call generation

| Metric | Seed 182 | Seed 183 | Two-seed mean | Paired mean Δ [95% CI], pp |
| --- | ---: | ---: | ---: | ---: |
| False calls (200) | 8 → 10.5 | 12 → 18 | 10 → 14.25 | +4.25 [1.46, 7.33] |
| Required-call recall (100) | 64 → 66 | 70 → 79 | 67 → 72.5 | +5.5 [0.97, 9.55] |
| Exact-call recall (100) | 50 → 51 | 51 → 55 | 50.5 → 53 | +2.5 [−0.5, 5.38] |
| Four-way accuracy (300) | 74 → 71.67 | 74 → 71 | 74 → 71.33 | −2.67 [−5.35, −0.17] |
| Supported-class macro-F1 | 74.82 → 73 | 75.07 → 72.85 | 74.95 → 72.92 | −2.02 [−4.64, 0.36] |
| Clarification recall (100) | 90 → 80 | 85 → 71 | 87.5 → 75.5 | −12 [−17.65, −6.86] |
| Inability recall (100) | 68 → 69 | 67 → 63 | 67.5 → 66 | −1.5 [−4.17, 1.02] |

### Authored lookup controls

| Metric | Seed 182 | Seed 183 | Two-seed mean | Paired mean Δ [95% CI], pp |
| --- | ---: | ---: | ---: | ---: |
| Supplied-fact calls (36) | 97.22 → 0 | 100 → 0 | 98.61 → 0 | −98.61 [−100, −95.83] |
| Correct direct answers (36) | 0 → 97.22 | 0 → 100 | 0 → 98.61 | +98.61 [95.83, 100] |
| Correct missing-ID clarification (36) | 100 → 100 | 100 → 100 | 100 → 100 | +0 [0, 0] |
| Required-call recall (36) | 97.22 → 100 | 100 → 97.22 | 98.61 → 98.61 | +0 [−4.17, 4.17] |
| Exact-call recall (36) | 97.22 → 100 | 100 → 97.22 | 98.61 → 98.61 | +0 [−4.17, 4.17] |

### Matched MCQ diagnostic

| Metric | Seed 182 | Seed 183 | Two-seed mean | Paired mean Δ [95% CI], pp |
| --- | ---: | ---: | ---: | ---: |
| False tool choices (200) | 44.5 → 49 | 49.5 → 51.5 | 47 → 50.25 | +3.25 [0, 6.37] |
| Required tool choices (100) | 100 → 97 | 98 → 99 | 99 → 98 | −1 [−3.26, 0] |
| Four-way accuracy (300) | 67.67 → 63.33 | 63.33 → 62.67 | 65.5 → 63 | −2.5 [−4.89, −0.16] |
| Supported-class macro-F1 | 66.86 → 62.81 | 62.17 → 61.52 | 64.51 → 62.16 | −2.35 [−4.86, 0.23] |

## Error analysis

Within each evaluation, transition and seed, the representative is the example whose ID has the lowest SHA-256 digest. Counts below refer to seed-specific transitions on paired prompts. [All changed examples in these categories](changed-examples.jsonl) · [Counts and representative IDs](transitions.json)

- On the supplied-fact controls, 34 calls became correct direct answers for seed 182 and 36 for seed 183. The selected example for both was the assignment letter for residency AR-714. It names Studio Moss. Both original adapters tried a lookup. The new responses were “Studio Moss” and “The letter names Studio Moss.” Seed 182 also corrected its original unnecessary clarification about the tea-cupping flight.
- One unnecessary call became a refusal (seed 182), and none became irrelevant text. Seat TH-495 was explicitly rated “partially restricted.” The new response declined to read the chart and asked for the already supplied seat reference. Simply scoring any non-call as correct would credit this error.
- On the required lookup for quilt QE-732, seed 183 changed from the exact register call to “The display wall for quilt QE-732 is wall 4.” The prompt supplied only the quilt identifier. Seed 182 gained an exact required lookup for debate round DR-674, where the original adapter had asked for the code already given. These changes cancel in the mean. Neither seed lost a correct clarification on the authored controls.
- On When2Call, seeds 182 and 183 lost 3 and 1 previously correct call decisions and gained 5 and 10. The selected decision loss for both was an `answer.string` task whose gold action wrapped supplied text in a call. Both new adapters returned the text directly. One lost call in seed 182 had previously matched the full reference. The response to a help request about `list_files` changed from `dartfx_help(topic="list_files")` to a question about the types of files. Seed 183 lost no previously exact call to a missed call.
- The new fits lost 10 and 14 correct When2Call clarifications, with zero gains in either seed. Seed 182's selected example was a train reservation missing the adult passenger count. The original asked how many adults would travel. The new adapter generated a booking call without the count. In seed 183's selected weather example, the gold and original response asked for the location name corresponding to the supplied coordinates. The new adapter passed the coordinates as the location string.

## Interpretation and proposed V2 text

**Proposed methods paragraph.** To test whether the 50% mixture lacked examples of answering directly with a lookup available, we retained its 500 tool-call demonstrations and deterministically replaced 50 clarification and 50 inability demonstrations with 100 context-grounded direct answers from 20 synthetic training domains distinct from the control families. The 1,000-example mixture preserved all 500 tool-call examples in place and the number of advertised tools at every training position. We trained at the two original seeds using the same QLoRA configuration and compared the resulting adapters with the published fits on identical evaluation inputs.

| Training mixture | Supplied-fact calls | Correct supplied-fact answers | When2Call false calls | When2Call required-call recall | When2Call clarification recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published 50% | 98.6% | 0.0% | 10.0% | 67.0% | 87.5% |
| With 100 direct answers | 0.0% | 98.6% | 14.25% | 72.5% | 75.5% |

**Proposed results/discussion paragraph.** Direct-answer supervision changed what the model did with an available fact. Across 36 held-out families, the two original adapters made 71 redundant calls in 72 seed–prompt observations and gave no correct direct answers. The new adapters made zero redundant calls and answered 71 times correctly. The paired gain in correctness was 98.6 percentage points (95% family-bootstrap interval 95.8 to 100). Required-lookup exactness averaged 98.6% in both conditions on these controls. On When2Call, required-call recall rose 5.5 points and exact recall rose 2.5 points, while false calls rose 4.25 points and clarification recall fell 12 points. Inability recall changed by +1 and −4 points across seeds. The ablation strengthens the missing-supervision explanation for unnecessary lookups on these controls, with a cost to clarification on the official benchmark.

**Limitations.** The treatment jointly adds authored demonstrations and removes two other types of supervision. It also reduces supervised assistant tokens by 5.3%. The two seeds share one training mixture. Paired percentile intervals resample evaluation clusters conditional on the fitted models. They do not measure variation across sampled training datasets, and two fits give little information about training randomness. The 36 authored families span a narrow class of extraction tasks. Degenerate or boundary-reaching intervals reflect the observed families' outcomes. Flexible answers received one blinded Codex review. Independent human agreement was not measured.

## Reproduction and runtime

| Seed | Training and validation | Authored generation | When2Call generation | Matched MCQ |
| --- | ---: | ---: | ---: | ---: |
| 182 | 642.4 s | 69.3 s | 364.0 s | 323.1 s |
| 183 | 609.6 s | 67.1 s | 391.9 s | 324.4 s |

Training times include in-loop validation and adapter saving. Evaluation times cover the protocol loop. Both exclude initial model loading. Both fits used the original RTX 5070 Ti Laptop GPU, and neither generation pass reduced its batch size. The published CPU workflow also reproduced the original numerical summaries, manuscript tables and SVGs in a disposable checkout.

From the repository root, with the cached published model and upstream data installed as described in the release guide, the commands for a fresh run are

```bash
cd when-to-act
source env.sh
exp=results/direct-answer-ablation
.venv/bin/python "$exp/build.py"
.venv/bin/python "$exp/fit.py" preflight
.venv/bin/python "$exp/fit.py" 182
.venv/bin/python "$exp/fit.py" 183
.venv/bin/python "$exp/evaluate.py" 182
.venv/bin/python "$exp/evaluate.py" 183
../.venv/bin/python "$exp/analyze.py" review
../.venv/bin/python "$exp/analyze.py" analyze
```

The analysis commands reuse the archived blinded judgments for the recorded predictions. New generations with different response keys require fresh content judgments under the same rubric. For a fresh fit in a checkout that contains these results, move the two new run directories and any corresponding local checkpoints aside first. The fit command protects existing runs. Local adapters live under `when-to-act/checkpoints/non50-direct10-seed{182,183}/`.
