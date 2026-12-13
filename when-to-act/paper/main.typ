#let title = [The Cost of Restraint: How Fine-Tuning Mixtures Shape Tool Use in Qwen3.5-4B]

#let repository-url = "https://github.com/ranadkar/182-project"
#let release-revision = "3257b7ebf7fabe62bc959250c30f0df516a67c52"
#let adapter-revision = "98f927703e508dad1056eb21540fc55700a4e81e"
#let adapter-url = "https://huggingface.co/rajnadkarni/when-to-act-qwen35-adapters"
#set document(
  title: title,
  author: (
    "Raj Nadkarni",
    "Ashton Liu",
    "Ritesh Sakthivelu",
    "Lucas Li",
  ),
  date: none,
)
#let ruler = context {
  let first = 54 * (counter(page).get().first() - 1)
  align(top + left, block(width: 100%, height: 100%)[
    #for n in range(54) {
      let number = str(first + n)
      place(top + left, dx: 58pt, dy: 73pt + n * 12pt, text(
        font: "DejaVu Sans Mono",
        size: 7pt,
        fill: luma(68%),
        "0" * calc.max(0, 3 - number.len()) + number,
      ))
    }
  ])
}
#set page(
  background: if sys.inputs.at("ruler", default: "false") == "true" { pdf.artifact(ruler) },
  paper: "us-letter",
  margin: (x: 1.5in, y: 1in),
  numbering: "1",
  number-align: center,
)
#set text(font: "TeX Gyre Termes", size: 10pt, lang: "en", top-edge: 0.7em, bottom-edge: 0.2em)
#set par(justify: true, leading: 4pt, spacing: 9.5pt, first-line-indent: 0pt)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): set text(size: 12pt)
#show heading.where(level: 2): set text(size: 10pt)
#show heading: set block(above: 10pt, below: 5pt)
#show raw: set text(font: "DejaVu Sans Mono", size: .88em)
#set figure(gap: 4pt)
#show figure: set block(above: 9pt, below: 9pt)
#show figure.caption: set text(size: 9pt)
#show figure.caption: set align(left)
#show figure.caption: set par(justify: true, leading: 3.2pt)
#show figure.where(kind: table): set figure.caption(position: top)
#let tabledata = json("tables.json")
#let tab(headers, data, alignments: none, widths: none) = {
  set text(size: 9pt)
  let cols = headers.len()
  table(
    columns: if widths == none { cols } else { widths }, align: if alignments == none {
      (left, ..range(cols - 1).map(i => right))
    } else { alignments },
    stroke: none, inset: (x: 4.5pt, y: 2.8pt),
    table.hline(stroke: 0.75pt), table.header(..headers.map(h => strong(h))), table.hline(stroke: 0.4pt),
    ..data.flatten(), table.hline(stroke: 0.75pt)
  )
}
#let pic(file, desc) = image("figures/" + file + ".svg", width: 100%, alt: desc)

#align(center)[
  #block(width: 100%, height: 4pt, fill: black)
  #v(11pt)
  #set par(leading: 7pt)
  #text(size: 17pt, weight: "bold", hyphenate: false)[
    The Cost of Restraint: How Fine-Tuning Mixtures \
    Shape Tool Use in Qwen3.5-4B
  ]
  #v(11pt)
  #block(width: 100%, height: 1pt, fill: black)
  #v(10pt)
  Raj Nadkarni #h(1em)
  Ashton Liu #h(1em)
  Ritesh Sakthivelu #h(1em)
  Lucas Li \
  UC Berkeley CS 182 · Fall 2026
]

#v(7pt)
#align(center)[*Abstract*]
#pad(x: .5in)[
  We fine-tune Qwen3.5-4B on four fixed-size mixtures of tool calls, clarification requests and inability responses, using two seeds per mixture. On 300 When2Call questions, replacing 10% of tool-call demonstrations reduces the unnecessary-call rate from 91.5% with tool-only fine-tuning to 37.8%, while required-call recall falls from 100% to 96%. Larger replacements reduce unnecessary calls further but suppress more required calls. On the same questions, ranking supplied responses hides many calls the model fails to generate. An exploratory follow-up on 36 authored lookup families finds that replacing some non-tool demonstrations with direct answers eliminates redundant calls on supplied-fact tasks, though clarification recall falls on When2Call. The results show why tool-use training should be evaluated on both unnecessary and missed calls, as well as on different forms of non-tool behavior.
]

= Introduction
A user asks for the weather on a particular date but omits the city. The unadapted model in our evaluation assumes San Francisco and calls the weather tool. Both 50% non-tool adapters instead ask which city the user means. On a different request, however, one of those models declines a legitimate database lookup for which the unadapted model generates the correct call. Avoiding a call is not always the right outcome.

We measure two first-response errors. _Overcalling_ means attempting a tool call when the annotated next response should be text; _undercalling_ means producing text when a call is required. We measure both errors using When2Call, a benchmark that specifies whether the appropriate response to each user request is a tool call, a clarification request, or an acknowledgment of inability. On the 200 prompts requiring a text response, the unadapted model attempts a call 47.5% of the time. This rate rises to 91.5% after tool-only fine-tuning, our baseline for comparing mixtures. We ask how replacing tool-call demonstrations with non-tool responses changes both unnecessary-call rate and required-call recall. We expected that adding clarification and inability examples would reduce unnecessary tool calls, and wanted to test whether this would also make the model less likely to call tools when needed.

Our work extends When2Call, which studied training mixtures and compared candidate ranking with generated responses @when2call. We build on these findings by systematically varying the proportion of non-tool examples while keeping the model and training budget fixed. We then compare tool-call decisions and exact-call correctness under both evaluation methods, using the same prompts. Finally, we investigate a case not covered by the official benchmark: requests where the answer is already provided and no tool call is needed. The goal is to better understand the trade-offs introduced by non-tool supervision.


= Background and related work

== Learning to use a tool and learning when to wait

Toolformer retains model-proposed API calls whose outputs improve prediction of subsequent tokens @toolformer. That training signal rewards useful external information; it need not distinguish a warranted call from one that guesses a missing argument. A weather tool may be relevant but still unusable when the user has not supplied a city. To address this, our non-tool examples include requests for which asking a question is preferable to inventing a parameter.

ReAct interleaves reasoning, actions and observations, allowing later steps to correct earlier mistakes @react. 
Final task success can therefore conceal an unnecessary first lookup. Conversely, a correct initial call can still be followed by a bad answer. Our evaluation stops at the first assistant response, where the choice to call or wait is observable.

APIGen generates function-calling examples checked for syntax and successful execution @apigen. These positive examples teach a model how to call, not necessarily when to refrain. A dataset in which an advertised function nearly always appears in a successful call may teach that the function's presence is itself a cue to act. Our tool-only condition tests that effect.

== Evaluating when to call a tool

Most function-calling benchmarks focus on whether a model selects the right function and arguments. The Berkeley Function Calling Leaderboard (BFCL), for example, checks generated calls against reference functions and supports tasks involving multiple calls or irrelevant tools @bfcl. Other benchmarks, such as τ-bench, evaluate agents over complete interactions by checking whether they reach a desired final state @taubench.

These evaluations capture different aspects of tool use, but do not isolate the first-response decision we study: should the model call a tool in the first place? For example, a model might generate a valid weather lookup while guessing a city the user never supplied. The call could be syntactically correct but still be the wrong response. In that situation, asking for clarification would be more appropriate.

When2Call addresses this distinction by constructing examples where the correct next response is either a tool call, a clarification request, or an acknowledgment that the available tools cannot complete the task @when2call. Its authors start with BFCL v2 Live questions and modify the request or the set of available tools. For example, removing a required argument turns a valid lookup into a clarification case, while removing a necessary function makes the request impossible to fulfill. The benchmark also includes a direct-answer option in its multiple-choice evaluation. However, because its questions originate from tasks requiring external information, direct answers are never the correct choice. This leaves out cases where the user has already provided the information needed to answer.

When2Call evaluates models in two ways: ranking four supplied responses by their conditional log likelihood, and generating a response whose action is classified by a judge @when2call @harness. These procedures test related but different abilities. Ranking supplies the model with complete function names and arguments, while generation requires the model to produce them. We compare both procedures on the same questions and separately check whether generated calls use the correct functions and arguments.

We also measure unnecessary calls more broadly than When2Call's tool-hallucination diagnostic. That diagnostic focuses on calls made when no functions are available @harness. Our false-call rate includes calls made when functions are available but the correct response is to ask for clarification or report inability.

Beyond evaluation, Ross et al. also study how training mixtures affect tool-use decisions. Their supervised experiments find that a roughly two-to-one ratio of tool calls to clarification and inability examples performs well in their training blend @when2call. However, their 4B model loses some BFCL Live function-calling accuracy relative to a tool-calling baseline. We extend this work by systematically replacing tool-call demonstrations with non-tool responses under a fixed training budget, measuring both unnecessary and missed calls, and evaluating direct-answer behavior that the official benchmark does not cover. Because the models and training data differ, our absolute scores are not directly comparable.

== Learning when not to call

Other research has examined how training data affects tool-use behavior. ToolACE uses verified synthetic examples to improve function-calling performance @toolace. Chen et al. find that adding non-call examples improves a model's ability to recognize when a function is relevant, although function-calling accuracy can decline slightly @chenfunc. Together, these findings motivate measuring both unnecessary calls and missed required calls rather than relying on a single accuracy score.

An alternative is to make the call decision separately from the language model. Wu et al., for example, estimate whether an available tool is likely to provide useful information @wu. We instead train the model itself to produce the appropriate response, then evaluate its outputs without a separate decision gate.

An authorized tool call can still be unnecessary. OverAct studies whether agents exceed the permissions users grant them @overact, while we ask whether the model should call a tool at all. Our experiments do not execute tools or check permissions.

== What non-tool examples actually teach

Suppressing one error can introduce another. In safety tuning, for example, training models to refuse harmful requests can also increase refusals on benign ones @bianchi. XSTest evaluates this problem using benign requests that resemble unsafe ones @xstest. The same risk arises in tool use, where a model trained to avoid unnecessary calls may also skip required ones.

The kind of non-tool response matters as well. If a user asks for tomorrow's weather without specifying a city, the model should ask for the city. If no weather tool is available, asking for a city would not solve the problem; the model should explain that it cannot complete the request. Both responses avoid calling a tool, but they serve different purposes. We therefore distinguish clarification from inability rather than treating every non-call response as equivalent.

A third option is to answer directly when the user has already supplied the requested fact. Since the official benchmark contains no correct direct-answer cases, we construct separate lookup tasks to test this behavior.

To compare training mixtures within our available compute budget, we use LoRA and QLoRA. LoRA trains small adapter matrices while keeping the pretrained model weights fixed @lora. QLoRA combines these adapters with a quantized backbone, reducing memory requirements @qlora. This allows us to train multiple configurations of the same 4B model.

We construct nested training mixtures with the same number of examples and match the number of available tools across replacement pairs. These controls reduce differences unrelated to the training target, but they do not eliminate every confound. Increasing the non-tool share necessarily removes tool-call demonstrations, and matched examples can still differ in wording, tool schemas, and response length. Our results therefore describe the effect of replacing one kind of training example with another, rather than isolating the benefit of non-tool supervision alone.


= Methodology

== Constructing the four training mixtures

We construct four training mixtures from NVIDIA's When2Call dataset @release, varying the proportion of non-tool responses while keeping the training size fixed at 1,000 examples. The mixtures contain 0%, 10%, 25%, or 50% non-tool responses, divided equally between clarification and inability examples, with the remaining examples consisting of tool calls.

The release provides a supervised fine-tuning (SFT) file with 15,000 conversations and a preference file with 9,000 user turns, each containing a chosen and rejected response. Because the SFT file contains no explicit tool-call targets, mixing it with tool-call examples from the preference file could allow the model to use formatting differences as a cue for when to call a tool. We therefore use only the preference file's chosen responses, including 3,000 explicit tool calls, and train with supervised fine-tuning rather than a preference-based objective.

We identify clarification and inability responses using textual patterns, validate tool calls against their advertised schemas, and normalize tool definitions across examples. After removing overlength examples and near-duplicate questions (RapidFuzz similarity at least 90), including matches against the official evaluation questions, we retain 2,124 tool calls, 2,389 clarifications, and 1,605 inability responses. We reserve 48 development examples, evenly divided across the three classes, to monitor training loss. Official evaluation questions are used only to prevent overlap, and the training configuration and scoring rules were fixed before the initial evaluation.

#figure(
  tab(([Non-tool], [Calls], [Clarify], [Unable], [Input + target], [Target tokens]), tabledata.design),
  caption: [Training composition per adapter. Each condition contains 1,000 unique examples; the last two columns report rendered and supervised assistant tokens. Both seeds use the same manifest.],
) <design>

To construct matched mixtures, we first pair 500 non-tool examples with 500 replaceable tool calls, then select another 500 calls to retain across all conditions. Matching preserves the number of available tools and favors overlap between tool schemas. The 0% mixture contains all 1,000 calls, while the 10%, 25%, and 50% mixtures replace the first 100, 250, or 500 replaceable calls with their matched non-tool responses. These replacements are nested, so examples replaced at lower proportions remain replaced at higher ones. We use a common slot permutation before seed-specific shuffling and refer to the 50% mixture as the _balanced_ condition.

Matching tool counts does not guarantee identical menus: 116 of the 500 replacement pairs have identical tool menus, while 238 share at least one schema. A five-fold text-feature classifier achieved 50.0% balanced accuracy using tool count, 56.4% using schema text, and 55.7% using question text, suggesting that tool descriptions retain some information about the target response. Although the design controls training size and tool count, examples still differ in content, schemas, and response length. Increasing non-tool supervision also removes tool-call examples, so the experiment measures the effect of replacing demonstrations rather than adding non-tool examples in isolation.


== Checkpoint and training objective
We adapt the text backbone of Qwen3.5-4B @qwen with QLoRA @qlora. The same 4-bit NF4 checkpoint, using double quantization and bfloat16 computation, serves as the unadapted baseline for every fit. All runs use the checkpoint's native chat template with thinking disabled. We mask the user prompt, tools, assistant preamble and empty thinking block from the loss, supervising only the assistant target and end-of-turn token.

Let $N=1000$ denote the examples per adapter, $x_i$ the fully rendered input prompt, $y_i$ the supervised response of length $T_i$, $W$ the frozen quantized backbone and $phi$ the adapter parameters. We minimize the equally weighted per-example token-averaged cross entropy
$ cal(L)(phi) = -1/N sum_(i=1)^N 1/T_i sum_(t=1)^(T_i) log p_(W,phi)(y_(i,t) | x_i, y_(i,<t)). $ <objective>
This gives each example equal weight, but calls generally contain more target tokens than clarification responses. Equal example counts consequently do not imply equal supervised-token counts (@design).

Qwen3.5-4B interleaves three Gated DeltaNet linear-attention layers with one full-attention layer @qwen. We place adapters on the query/value projections (`q_proj` and `v_proj`) in full-attention layers and on the combined query/key/value projection (`in_proj_qkv`) in linear-attention layers (5,963,776 trainable parameters). This covers both attention mechanisms without updating the backbone.

== Hyperparameter selection
We adopted LoRA rank 16, alpha 32, a peak learning rate of $10^(-4)$ and cosine decay from ToolACE and Chen et al. @toolace @chenfunc. Both studies fine-tuned models for function calling, which made their settings a useful starting point despite differences in backbone, batch size and training duration. We held these values fixed across mixtures without a hyperparameter sweep.

To fit our 12 GB RTX 5070 Ti Laptop GPU, we used NF4 weights, gradient checkpointing and one sequence per microbatch. The 1,024-token cap excluded 698 overlength candidates. Accumulating gradients over eight microbatches (effective batch size 8) yielded 125 optimizer updates in a single epoch over 1,000 examples. Seeds 182 and 183 varied initialization and example order. We used the final checkpoint for every fit (@loss, @params). We used fused AdamW, zero LoRA dropout and weight decay, a five-update linear warmup, and gradient clipping at norm 1 to limit the influence of unusually large gradients.


== Evaluating decisions, calls and uncertainty

We evaluate our models on the 300 prompts in the released When2Call judge set, consisting of 100 required tool calls, 100 clarification requests, and 100 inability cases. We match each prompt to its original multiple-choice record using the question, tool menu, gold label, and candidate responses so that both evaluation protocols use identical inputs. We initially evaluated 72 prompts before extending the comparison to the remaining 228 with the same models and scoring rules. The later authored controls and direct-answer experiment were developed after inspecting earlier results, so these experiments are exploratory rather than preregistered.

For free generation, we use greedy decoding with a maximum of 160 new tokens. A deterministic parser identifies attempted tool calls, including recognizable malformed calls, and otherwise classifies responses as inability, clarification, or direct answers. For multiple-choice (MCQ) evaluation, we instead rank four complete candidate responses by their byte-normalized conditional log likelihood. Given prompt $x$, candidate tokens $c_1, dots, c_T$, and serialized UTF-8 byte length $B(c)$, the score is

$ S(c) = 1 / B(c) sum_(t=1)^T log p(c_t | x, c_(<t)). $ <mcq-score>

The sum excludes the end-of-turn token, and we also examine rankings without byte normalization. Unlike free generation, MCQ supplies the model with complete function names and arguments, allowing us to compare selecting a call with generating one.

We measure three aspects of generated tool use. Let $G$ contain prompts requiring a call and $U$ those requiring a text response, with $a_i$ indicating an attempted call and $e_i$ indicating a schema-valid call matching the reference function and arguments. We define

$
  "false-call rate" = (sum_(i in U) a_i)/(abs(U)), quad
  "required recall" = (sum_(i in G) a_i)/(abs(G)), quad
  "exact recall" = (sum_(i in G) e_i)/(abs(G)).
$ <metrics>


There are 200 non-tool prompts and 100 required-call prompts. Malformed calls count as attempts but cannot receive exact-match credit. Four of the required-call questions also have invalid reference answers: three contain arguments that violate the tool schema, and one omits a required argument. We retain all 100 questions for consistency across metrics, although these four cases make the maximum possible exact-call recall 96%. Appendix B reports results excluding them, with the same overall trend. We also report four-way response-act accuracy and macro F1 over the three gold classes represented in When2Call, which contains no correct direct-answer cases. These metrics evaluate the model's initial response rather than the semantic correctness of its text.

To estimate uncertainty, we use 2,000 paired bootstrap samples over 272 clusters of related questions, identified using BFCL IDs and a near-duplicate similarity threshold of 92. We resample whole clusters because several questions can come from one task. Within each draw, we use the same clusters for all models and average the paired differences across the two seeds. The 2.5th and 97.5th percentiles of these averages form the 95% confidence interval. We also report per-seed results. These intervals capture variation across evaluation questions, but not variation from retraining the models or sampling new training data.

We also construct a separate evaluation to test whether models make unnecessary calls when the answer is already available. We author 36 lookup families, each with two read-only functions that require the same identifier but return different fields. Each family has three variants: a required lookup where the requested value is missing, a clarification case where the identifier is missing, and a direct-answer case where the requested value is already provided. All three variants share the same tool menu, with the correct function listed first in half the families and second in the other half. We check for overlap with training and official evaluation questions, use the same generation procedure, and resample entire families when estimating confidence intervals.

For the direct-answer cases, we count a response as correct only if it gives the value provided in the prompt without calling a tool. Exact or normalized matches are accepted automatically, while other responses are checked for semantic equivalence using model-assisted review blinded to the experimental condition. Of the 71 correct direct answers after the training intervention, 38 were accepted automatically and 33 through review. Across both conditions, 35 outputs required review, comprising 33 accepted and two rejected responses, or 29 distinct response–target pairs. A team member subsequently checked all 29 pairs and found no disagreements.



#pagebreak(weak: true)
= Results
== Training mixtures trade fewer unnecessary calls for more missed calls

Tool-only fine-tuning increased unnecessary calls compared with the unadapted NF4 model. Both 0% non-tool adapters attempted calls on 183 of 200 non-tool prompts (91.5%), compared with 95 (47.5%) for the unadapted model, while correctly attempting calls on all 100 required prompts. The only 17 non-tool prompts on which each adapter refrained from calling had empty tool menus (@scores).

#figure(
  tab(([Training], [False calls], [Required recall], [Exact recall], [Accuracy], [F1 (3 cls.)]), tabledata.primary),
  caption: [Greedy first responses on 300 When2Call prompts (percent). False calls are measured over 200 non-tool requests; both recall columns use 100 required calls. Adapter rows average seeds 182 and 183. Relative to the trained 0% condition, increasing the non-tool share reduces unnecessary calls but also lowers required-call recall. Macro F1 covers the three represented gold classes; paired intervals appear in @deltas.],
) <scores>

Replacing just 10% of tool-call demonstrations with clarification and inability responses reduced the false-call rate from 91.5% to 37.8% (−53.8 percentage points; 95% paired interval −60.0 to −47.5), while required-call recall fell only from 100% to 96% (−4.0 points; −7.5 to −1.0). Mean exact-call recall remained at 64.5% in both conditions. Increasing the non-tool share to 25% and 50% further reduced unnecessary calls, but also caused progressively larger absolute losses in required-call recall.

#figure(
  pic("tradeoff", "False-call rate versus required-call recall for the base and four training mixtures."),
  caption: [The measured trade-off in greedy first responses on 300 When2Call prompts. Moving from the trained 0% to 50% mixture lowers false-call rate from 91.5% to 10% but required-call recall from 100% to 67%; the unadapted checkpoint is shown separately. Upper left means fewer false calls and more required calls. Adapter points are two-seed means; pointwise 95% intervals resample 272 source-question clusters conditional on these fits. Linear axes show percentage-point differences; the recall axis begins at 40% to resolve the observed range.],
) <trade>

At 50% non-tool training, false calls fell to 10%, but the adapters attempted only 64 and 70 of the 100 required calls. Most of these missed calls became clarification responses (30/36 and 27/30, respectively), suggesting that the models increasingly asked for information even when a call was appropriate. Relative to the trained 0% condition, the full replacement reduced false calls by 81.5 points (95% interval −86.6 to −76.4) at the cost of 33.0 points of required-call recall (−41.8 to −23.8).

#figure(
  pic("response", "False-call rate and required recall against the share of non-tool examples."),
  caption: [Greedy call rates as the training mixture changes. False calls and required-call recall both decline with the share of non-tool demonstrations; gains against false calls become smaller at higher shares. Lines join only measured two-seed means, open circles are individual seeds, dashed lines mark the NF4 base, and error bars are pointwise 95% source-cluster bootstrap intervals conditional on the fits. Linear axes express changes in percentage points.],
) <response>


== Exact-call recall falls at higher non-tool shares
Required-call recall measures whether the model attempts a call, while exact-call recall also requires the correct function and arguments. At 10% non-tool training, the models attempted 96% of required calls but generated exact matches for only 64.5%, the same average exact-call recall as the 0% adapters. Exact-call recall then declined to 58.5% at 25% and 50.5% at 50% (@scores). Appendix B provides per-seed results and an analysis excluding invalid reference calls.


== Candidate ranking masks missed generated calls

At 50% non-tool training, the models selected a tool-call candidate on 99.0% of required prompts but generated a call on only 67.0%, a difference of 32.0 percentage points (95% paired interval +23.0 to +40.7). For example, when asked about a dashboard named "dashing," both balanced models requested its identifier during generation, despite selecting the supplied tool call in MCQ. This illustrates how a model can recognize an appropriate call when given the complete response but fail to generate it.

#figure(
  pic(
    "matched",
    "Matched generation and multiple-choice call rates on required and non-tool requests for each model mixture.",
  ),
  caption: [Scoring supplied candidates is not the same as generating a call. On the same prompts and tool menus, the 50% adapters select the call candidate on 99.0% of required cases but generate one on 67.0%; they select a call on 47.0% of non-tool cases but generate one on 10.0%. Points are baseline or two-seed means, with pointwise 95% intervals over 272 source clusters. The vertical axis is linear so differences correspond to percentage points.],
) <matched>

The difference also appears on non-tool prompts: the balanced models selected a call candidate 47.0% of the time but generated one only 10.0% of the time (+37.0 points; 95% interval +29.4 to +44.2). MCQ four-way accuracy was lower than generation accuracy (65.5% versus 74.0%). The gap persisted without byte normalization (Appendix B), although the comparison does not isolate whether it comes from supplied responses, scoring, or decoding.


#pagebreak(weak: true)
== Models clarify missing identifiers but still call on supplied facts

On our authored lookup tasks, the 50% adapters consistently asked for clarification when the required identifier was missing, but almost always called a tool even when the requested answer was already provided (@controls). Across the 36 supplied-fact requests, the two adapters made 35 and 36 unnecessary calls, compared with 20 for the unadapted model. Neither adapter produced a correct direct answer. At the same time, they generated exact calls on 35 and 36 of the corresponding required lookups.

#figure(
  tab(([Training], [Call on supplied fact], [Clarify missing ID], [Exact required call]), tabledata.controls),
  caption: [Greedy first responses on the exploratory lookup tasks (percent). Each column covers one prompt from each of 36 families. Adapter rows average seeds 182 and 183. The 50% adapters always asked for clarification when the identifier was missing but almost always called a tool when the answer was supplied.],
) <controls>

For example, one record card explicitly listed the display wall of quilt QE-732 as "Willow Wall." When asked which wall the card named, the unadapted model answered directly, while both 50% adapters called the display-wall lookup despite having the answer in the prompt. When the exhibit identifier was missing instead, both adapters asked for it. Thus, although the models learned to ask for missing information, they still relied on tools when the requested information was already available.



== Replacing non-tool targets improves direct answers on authored controls

To address the redundant lookups observed in Section 4.4, we replaced 50 clarification and 50 inability examples in the balanced mixture with 100 direct-answer demonstrations from 20 authored domains. We kept the 500 tool-call examples, total training size, optimizer, and seeds unchanged. The 36 evaluation families were held out from these new examples.

#figure(
  tab(
    ([Measure], [Original 50%], [With direct answers]),
    (
      ([Controls: correct direct answers], [0.0%], [98.6%]),
      ([Controls: exact required calls], [98.6%], [98.6%]),
      ([Controls: missing-ID clarification], [100.0%], [100.0%]),
      ([When2Call: false calls], [10.0%], [14.3%]),
      ([When2Call: required-call recall], [67.0%], [72.5%]),
      ([When2Call: clarification recall], [87.5%], [75.5%]),
      ([When2Call: four-way accuracy], [74.0%], [71.3%]),
    ),
    alignments: (left, right, right),
    widths: (2.6fr, 1.15fr, 1.25fr),
  ),
  caption: [Replacing 100 clarification/inability targets with direct answers at the same 50% non-tool share. Correct direct answers rise on 36 held-out lookup families per seed, while clarification recall falls on the 100 When2Call clarification requests. Means average two seeds. Because examples are both added and removed, the comparison does not isolate either change. See @ablationdetail for per-seed counts and #ref(<direct-appendix>, supplement: [Appendix]) for paired confidence intervals.],
) <ablation>

We evaluated the same 36 supplied-fact prompts with both training seeds, yielding 72 responses per condition. Before replacement, the adapters attempted a tool call in 71 of 72 responses and gave no correct direct answers. After replacement, neither adapter made a redundant call, and 71 of 72 responses correctly answered from the provided information (98.6%; 95% paired interval for the improvement +95.8 to +100 percentage points). The remaining response was a refusal. Exact required-call recall remained at 98.6%, and both adapters still clarified every missing-identifier request.

On When2Call, however, clarification recall fell from 87.5% to 75.5% (−12.0 points; 95% interval −17.6 to −6.9). Required-call recall improved slightly, while false calls also increased (@ablation). Because this experiment both added direct-answer examples and removed clarification and inability examples, we cannot attribute the changes to either factor independently.



#pagebreak(weak: true)
= Discussion

The first 10% replacement substantially reduced unnecessary calls with a relatively small decrease in required-call recall, while higher non-tool shares increasingly suppressed legitimate calls. Because each non-tool example replaced a tool-call demonstration, we cannot separate the effect of teaching the model when to refrain from the effect of giving it less practice making calls.

Our follow-up experiments show why different kinds of non-tool responses matter. The balanced adapters learned to ask for missing identifiers but still called tools when the requested information was already provided. Replacing some clarification and inability examples with direct-answer demonstrations eliminated these redundant lookups on the authored controls, although one response refused to answer and clarification recall declined on When2Call. Since the replacement both added and removed examples, we cannot isolate which change produced each effect. Nevertheless, the results suggest that training for restraint requires examples of the different situations in which a tool call is unnecessary, rather than treating all non-call responses as equivalent.

Which mixture is preferable depends on the application and the relative costs of unnecessary versus missed calls. An unnecessary read-only lookup, for example, has different consequences from an unauthorized transaction.

Because candidate ranking can mask missed calls, evaluating generated responses is important for detecting when a model has become too reluctant to use tools. The official When2Call evaluation also gives equal weight to clarification and inability cases and contains no correct direct-answer examples, so its overall metrics may not reflect the distribution of real requests. Our evaluation measures only the first response, without executing tools or observing whether the model eventually completes the task.

Several aspects of the experimental design limit generalization. The original training examples ultimately derive from APIGen, while the official evaluation comes from BFCL Live; our near-duplicate filtering reduces overlap but cannot rule out paraphrases or pretraining exposure. Although we match training size and tool counts, the mixtures still differ in question wording, tool schemas and supervised-token totals. The authored controls cover only 36 lookup families, and both training seeds use the same examples. Consequently, our bootstrap intervals capture variation across evaluation questions rather than uncertainty from independently sampled training sets. Strict exact matching can also penalize alternative arguments that a service might accept.


= Conclusion

Replacing 10% of tool-call demonstrations with clarification and inability examples reduced unnecessary calls by 53.8 percentage points while lowering required-call recall by 4.0 points. Larger replacements reduced unnecessary calls further but increasingly suppressed legitimate tool use. Ranking supplied responses can mask how often a model fails to generate a required tool call. Finally, our direct-answer experiment showed that avoiding unnecessary calls requires more than teaching clarification and inability: models also need examples of answering when the requested information is already available. We recommend evaluating tool-use models on both unnecessary and missed calls, with separate tests for clarification, inability, and direct answers.


#pagebreak()
#show bibliography: set par(spacing: 7.5pt)
#bibliography("references.bib", style: "ieee", title: [References])
#pagebreak()



#counter(heading).update(0)
#set heading(numbering: "A.1")
#set par(spacing: 7pt)





= Training and reproducibility

*Public source and reproduction instructions:* #link(repository-url)[#repository-url].

From the repository checkout, run `uv sync --locked` followed by `uv run --locked python scripts/reproduce.py` to regenerate the tables and figures from saved predictions and training logs. The original numerical workflow was verified on Linux and Windows with Python 3.12 at #link(repository-url + "/commit/" + release-revision)[revision #raw(release-revision.slice(0, 12))]. The generator accompanying this manuscript includes the additional comparisons in @deltas. Full reproduction instructions, including GPU training and PDF compilation, are provided in `docs/reproducibility.md`.

The eight original adapters and two direct-answer ablation adapters are available at #link(adapter-url + "/tree/" + adapter-revision)[Hugging Face revision #raw(adapter-revision.slice(0, 12))]. Training configurations, manifests, predictions and evaluation results are included in the repository. Checkpoint downloads require signing in and accepting the access conditions.

#figure(
  pic("loss", "Training and validation loss by optimizer step for both seeds of every mixture."),
  caption: [Assistant-token negative log likelihood over 125 optimizer updates, averaged per example. Training traces show trailing ten-update means; validation is measured on the same 48 held-out development examples at initialization and four later checkpoints. Solid lines are seed 182, dashed lines seed 183; panel ranges differ to make each loss trajectory visible.],
) <loss>

All eight original mixture runs completed 125 optimizer updates, with lower mean training loss over the final 25 updates than the first 25. Validation loss was measured on the same 48 held-out development examples to monitor training, but was not used for checkpoint selection. We evaluated the final checkpoint from every run. Because mixtures supervise different response targets, their validation losses are not directly comparable as measures of tool-use performance.

All ten adapter fits were trained on a 12 GB RTX 5070 Ti Laptop GPU, with the eight original mixture runs shown in @loss. The largest recorded PyTorch reserved-memory peak during training was 4,744 MiB.

#figure(
  tab(
    ([Setting], [Value and rationale]),
    (
      (
        [Checkpoint],
        [Qwen/Qwen3.5-4B, revision `851bf6e806ef`. All fits use the same starting weights.],
      ),
      (
        [Precision],
        [4-bit NF4 weights with double quantization and bfloat16 computation, used across all models.],
      ),
      (
        [LoRA],
        [Rank $r = 16$ and scaling parameter $alpha = 32$, consistent with function-calling studies @toolace @chenfunc. LoRA dropout fixed at 0.],
      ),
      (
        [Targets],
        [#raw("q_proj"), #raw("v_proj") and #raw("in_proj_qkv") cover full and linear attention with 5,963,776 trainable parameters.],
      ),
      (
        [Training budget],
        [One epoch over 1,000 examples, with the final checkpoint at optimizer update 125 used for every fit.],
      ),
      (
        [Batching],
        [Microbatch 1 and gradient checkpointing limit GPU memory use. Eight gradient accumulation steps give an effective batch size of 8.],
      ),
      (
        [Optimizer],
        [Fused AdamW with peak learning rate $10^(-4)$, consistent with @toolace @chenfunc. Weight decay fixed at 0.],
      ),
      (
        [Schedule],
        [Five linear warmup updates (4% of training), followed by cosine decay @toolace @chenfunc.],
      ),
      (
        [Gradient clipping],
        [Maximum gradient norm of 1.],
      ),
      (
        [Sequence cap],
        [1,024 tokens per training example, including the supervised assistant response.],
      ),
      (
        [Seeds],
        [182 and 183 vary initialization and example order on the same training data.],
      ),
      (
        [Model outputs],
        [Thinking disabled, greedy decoding, and a maximum of 160 new tokens per response (Appendix B).],
      ),
      (
        [Validation],
        [48 held-out development examples (16 per class), evaluated at initialization and four later checkpoints.],
      ),
      (
        [Paired intervals],
        [2,000 bootstrap samples over source-question clusters or lookup families, preserving related prompts.],
      ),
      (
        [When2Call dataset],
        [Hugging Face `nvidia/When2Call`, revision `0582f7749df6`.],
      ),
      (
        [When2Call code],
        [GitHub `NVIDIA/When2Call`, revision `ecc8d42388e9`.],
      ),
      (
        [Libraries],
        [PyTorch 2.10.0+cu128, Transformers 5.4.0, PEFT 0.18.1, bitsandbytes 0.49.2.],
      ),
    ),
    alignments: (left, left),
    widths: (1.2fr, 3.8fr),
  ),
  caption: [Training configuration, evaluation settings, and software revisions. Hyperparameters were held fixed across mixtures without a tuning sweep.],
) <params>


= Additional evaluation results

The per-seed generation results, including invalid tool calls, are reported in @seeds. Excluding the four schema-invalid reference answers discussed in Section 3.4 increases exact-call recall to 63.5% for the unadapted model, 60.9% for the 25% mixture, and 52.6% for the 50% mixture, without changing their relative ordering.

#figure(
  tab(
    ([Training], [Seed], [False / 200], [Called / 100], [Exact / 100], [Invalid / calls], [Unknown]),
    tabledata.seeds,
  ),
  caption: [Per-seed generation results on the 300 When2Call prompts. Invalid calls include attempts on non-tool requests; "Unknown" counts calls whose first validation error was an unrecognized function name.],
) <seeds>

Although the 0% and 10% mixtures had the same mean exact-call recall, they did not succeed on identical questions. At 10%, one previously exact call became a missed call in each seed, while newly correct calls offset these losses. This observation comes from a post hoc inspection of the saved predictions.

The 160-token generation limit was reached by 27 outputs from the unadapted model and four outputs per 50% adapter, potentially affecting their response classifications.

Paired changes in false-call rate, required-call recall, and exact-call recall appear in @deltas. Trained-mixture comparisons use the same seed pairs, while the unadapted NF4 model provides a separate reference.

#figure(
  tab(
    ([Contrast], [False-call change], [Required-recall change], [Exact-recall change]),
    tabledata.contrasts,
  ),
  caption: [Free-generation differences in percentage points on the 300 official prompts. Trained-mixture comparisons use the same seed pairs; the NF4 base is shown separately. Brackets are pointwise 95% intervals from paired bootstrap resampling of 272 source clusters.],
) <deltas>

The MCQ results vary with score normalization. For the 50% adapters, unnormalized log likelihood selected calls on 94.5% of required prompts and 33.5% of non-tool prompts, compared with 99.0% and 47.0% under byte normalization. The gap between MCQ ranking and free generation therefore persists under both scoring methods. Restricting the required-call comparison to the 96 schema-valid references also leaves a 31.3 percentage-point difference (95% interval +22.1 to +40.2).

#figure(
  pic(
    "confusion",
    "Four-by-four confusion matrices for all nine models. Rows are gold acts and columns are predicted acts.",
  ),
  caption: [Free-generation counts on the same 300 official prompts, shown separately for every fit. Rows are gold acts and columns are predictions. Within each supported row, darker shading indicates a larger fraction of the 100 cases. The gray direct-answer row has zero gold support. "Ask" denotes clarification, "Unable" denotes inability, and each panel identifies its model and seed. At the 50% mixture, missed required calls most often become clarifications.],
) <conf>

#pagebreak()
= Direct-answer ablation details <direct-appendix>

The original balanced mixture contains 500 tool calls, 250 clarifications, and 250 inability examples. For the follow-up, deterministic SHA-256 ranking removed 50 examples from each textual class and inserted 100 authored direct-answer demonstrations from 20 domains. All 500 tool calls remained in their original training slots. The revised mixture contains 33,763 supervised assistant tokens, compared with 35,658 in the original mixture (5.3% fewer). Both new adapters were trained from the base checkpoint using the same 125-update QLoRA configuration. The 36 evaluation families were excluded from training.

#figure(
  tab(
    ([Evaluation / metric], [Original 182 → New 182], [Original 183 → New 183]),
    (
      ([Controls: correct direct answer], [0/36 → 35/36], [0/36 → 36/36]),
      ([Controls: unnecessary call], [35/36 → 0/36], [36/36 → 0/36]),
      ([Controls: exact required call], [35/36 → 36/36], [36/36 → 35/36]),
      ([Controls: missing-ID clarification], [36/36 → 36/36], [36/36 → 36/36]),
      ([When2Call: false calls], [16/200 → 21/200], [24/200 → 36/200]),
      ([When2Call: required calls], [64/100 → 66/100], [70/100 → 79/100]),
      ([When2Call: exact calls], [50/100 → 51/100], [51/100 → 55/100]),
      ([When2Call: clarifications], [90/100 → 80/100], [85/100 → 71/100]),
      ([When2Call: inability], [68/100 → 69/100], [67/100 → 63/100]),
    ),
    alignments: (left, right, right),
    widths: (2.1fr, 1.45fr, 1.45fr),
  ),
  caption: [Ablation by seed: the original balanced fit and its paired direct-answer replacement. Controls contribute 36 families per response type; When2Call contributes 200 non-tool, 100 required-call, 100 clarification, and 100 inability requests. The reported effects use paired bootstrap resampling over source clusters or families, conditional on the fitted adapters.],
) <ablationdetail>

On When2Call, the two-seed mean changes were +4.25 points for false calls (95% interval +1.46 to +7.33), +5.5 for required-call recall (+0.97 to +9.55), +2.5 for exact-call recall (−0.50 to +5.38), and −12.0 for clarification recall (−17.65 to −6.86). Four-way accuracy decreased by 2.67 points (−5.35 to −0.17), while inability recall changed by −1.5 points (−4.17 to +1.02). On the authored controls, direct-answer accuracy improved by 98.61 points (+95.83 to +100), while exact required-call recall changed by 0 points (−4.17 to +4.17). These intervals resample evaluation tasks, not new training sets.

The matched MCQ diagnostic used the same 300 prompts and four candidate continuations. After the ablation, required-tool selection was 98.0%, compared with 99.0% before, while false tool selection was 50.25%, compared with 47.0%. The improvement in generated required calls therefore did not appear in candidate selection.

We also checked the reliability of the evaluation judgments. In a model-assisted review of 54 generated outputs, the judgments agreed with the deterministic parser on all 54 binary call decisions and 52 of 54 four-way classifications. Of the 71 correct direct answers after the intervention, 38 were credited automatically and 33 after model-assisted review. Across the original and ablated conditions, 35 outputs required review (33 accepted and two rejected), representing 29 distinct response–target pairs. A team member subsequently checked all 29 pairs without finding scoring disagreements. The human check was retrospective; no separate blinded human annotation of the full evaluation set was collected.


= Generative AI use

*Codex.* We used OpenAI Codex to help write and debug experiment, evaluation and analysis scripts, check reproducibility, and plot results from saved model outputs and training logs. Codex also reviewed drafts and helped revise the text and Typst source.

*Parser check.* A deterministic parser assigned the response labels for When2Call. Codex classified 54 sampled responses using the question, available tool names and response text. We withheld the generating model’s identity, the reference label and the parser’s prediction from each review record. We then compared the two sets of labels.

*Direct-answer scoring.* For 29 distinct prompt–response pairs that required review, Codex saw the prompt, expected value and response. We withheld the training seed and mixture. Codex judged whether each response conveyed the supplied fact, and a team member later checked all 29 judgments (Section 3.4 and Appendix C).

We, the authors, selected the research questions, approved experimental and reporting decisions, checked the results, and take responsibility for the final manuscript.

