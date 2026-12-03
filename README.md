# Fine-tuning Granite 4.2 

IBM's [Granite family models](https://ibm.com/granite) are great bases for fine tuning specialized models, in particular thinking models. In this repo you find some guidance how to create models derivatives of Granite models, fine-tuning, quantization and so forth. 

It shows how to use different popular fine-tuning frameworks:

- [Axolotl](https://axolotl.ai)
- [LLaMA Factory](https://llamafactory.readthedocs.io/en/latest/)
- [Granite.build](https://github.com/ibm-granite/granite.build)

Each framework has its own strengths and weaknesses and needs to deal differently with particular features of IBM Granite models. This repo explains this in the course of a consistent example across all framework for illustrative purposes:  *QLoRA fine-tuning `ibm-granite/granite-4.2-3b` to emit
schema-constrained clinical triage decisions with visible reasoning.* 

Each framework directory is a complete, self-contained tutorial for this particular framework. Each framework deals differently with specific properties and behaviors of Granite 4.2 models. 

The **intended audience** for these tutorials are users who are familiar with fine-tuning models, have a preference with respect to their framework, and want to know specifics about fine-tuning Granite 4.2. Since this is how we work today, this might be a good directory to point your agent to as it helps you.



## Fine tuning frameworks

Users have their preferences of tools for different use cases. 

| Directory | Use it if | Preils and Pitfalls |
| --- | --- | --- |
| **[Axolotl/](axolotl/)** | You already have an Axolotl setup. You have a local GPU and want the shortest correct path. Granite 4.2 needs no custom template here. | The loss mask is derived by *diffing two renders*. It comes out right — by coincidence of two upstream behaviours, not by configuration. |
| **[Llama-factory/](llama-factory/)** | You already run LLaMA Factory, or you want the richest CLI. | **Both** stock ways of pointing it at Granite 4.2 are broken, and one fails *silently* — `enable_thinking` is simply ignored. And the more expensive one: a setting the config never named (`flash_attn`) defaulted to SDPA, whose backward pass NaNs on this checkpoint. |
| **[Granite.build/](granite-build/)** | You alrady have a [granite.build](https://github.com/ibm-granite/granite.build) setup. Compute lives on the cluster; your laptop only builds data and reads reports. | Masking is computed by *measuring render lengths*, which multi-turn Granite 4.2 data breaks silently. |

Each directory's `TUTORIAL.md` is the step-by-step walkthrough. Its `README.md` is
the reference. There are also framework-knowledge files in each directory (`TRAPS.md`) independent of this example. All
three follow that same three-file shape, so what you learn about navigating one transfers to
the others.

All tutorials are written for a reader who already uses the tool and wants the Granite
4.2 delta, and each is organised around its own command surface: axolotl's around
`axolotl train`/`preprocess`, llama-factory's around `llamafactory-cli`, granite-build's
around `gb` and two checked-in build YAMLs. None of them teach the framework itself.

## Commonalities and differences between the different framework tutorials

**The task, held fixed on purpose.** `schema.py` and `metrics.py` are **byte-identical** in all
three directories, and `data_engine.py` differs only in its last function — the record layout
each framework wants on disk (`messages` for Axolotl and granite.build, ShareGPT for LLaMA
Factory). The vignettes, labels, system prompt and grading are the same code. So a difference
between two directories is a difference in the *framework*, never in the problem.

**The corpus is synthetic and deliberately easy.** `build_dataset.py` generates the 
*from* the label with fixed templates, so gold labels are correct by construction and the
eval split shares its generator with the training split. This makes the pipeline verifiable
without a data license. It also means the headline accuracies are a format result, not a
clinical one.The adapter learns a label-to-pattern mapping, which is what a final training
loss on the order of 1e-05 and an `eval_ppl` of 1.0 are reporting.

**Framework dependency.** Granite 4.2 *prefills*
the opening think tag — the prompt ends `<|im_start|>assistant\n<think>\n`. So the model
never generates `<think>`, and a naive `re.search(r"<think>(.*?)</think>")` over completions
scores **0% reasoning presence even for perfect outputs**. All three handle it the same way,
via a `think_prefilled` flag in `metrics.extract_reasoning`. If you take one thing from this
repo into your own work, take that.

Each tutorial proves the loss mask is right *before*
booking a GPU, because all three frameworks can silently train on the wrong tokens and
produce an adapter that looks fine.

## Running the tests

Each framework's suite runs from its own directory — they are deliberately not collected
together, since all three ship a `src.triage` package and a `tests/test_offline.py`:

```bash
cd axolotl       && pytest -q    # 90 passed
cd llama-factory && pytest -q    # 92 passed
cd granite-build && pytest -q    # 105 passed
```

Repo-level tests — which check that the tutorials' commands, paths and links actually
resolve — run from the root:

```bash
pytest -q
```

## Running example: clinical triage
We use a common example for all fine-tuning frameworks. We want to create a model for clinical triage. It reads a patient presentation prompt and assigns one of three dispositions, the affected system, recommended action and the specialty in JSON format. It also needs to outline its chain of thought.

**Example Input** — a description of history and vitals:

> A 72-year-old woman presents with crushing substernal chest pressure for the past 40 minutes,
> radiating to the left arm and jaw. Background: type 2 diabetes and a father who had a
> myocardial infarction at 52. Also reported: pain unrelieved by rest. Observations: BP 92/60,
> HR 118, RR 24, SpO2 93% on room air.

**Example Output** — four numbered reasoning steps inside a `<think>` block, then one fenced JSON object
and nothing else:

````
<think>
1. Salient findings: crushing substernal chest pressure radiating to the left arm and jaw,
   with BP 92/60, HR 118, RR 24, SpO2 93% on room air.
2. System involved: the presentation localises to the cardiovascular system ...
3. Red-flag review: pain unrelieved by rest ...
4. Disposition: this maps to CRITICAL_EMERGENCY. URGENT_CARE is unsafe here because an
   evolving myocardial infarction is time-critical and needs an ECG within minutes, not hours.
</think>

```json
{
  "triage_level": "CRITICAL_EMERGENCY",
  "primary_system": "Cardiovascular",
  "recommended_action": "Call emergency services now; chew aspirin if not allergic and do not drive yourself.",
  "specialty": "Emergency Medicine"
}
```
````

Step 4 is what stops this being keyword-matching: the reasoning has to say why the *adjacent*
disposition is wrong, not just which one is right.

**Format.** `triage_level` must be exactly one of
`CRITICAL_EMERGENCY`, `URGENT_CARE`, `ROUTINE_VISIT`. The three free-text fields carry length
bounds and reject placeholders — a model answering `"specialty": "N/A"` has not done the task.
And `extra="forbid"` means an invented `"confidence": 0.9` is a *failure*, not a tolerated
extra. Grading is a total function: `parse_triage_payload` never raises, and classifies every
generation as `OK`, `EMPTY_OUTPUT`, `NO_JSON_OBJECT`, `JSON_DECODE_ERROR` or
`SCHEMA_VIOLATION` — so "ignored the format" and "right shape, wrong enum" are different
numbers instead of one crash.

**Why this task, for a fine-tuning tutorial.** It makes the two genuinely hard parts of
training a reasoning model measurable rather than anecdotal: getting the reasoning *into the
loss* (all three frameworks can silently train on the wrong tokens), and keeping a machine
contract intact *while* the model reasons — an untuned Granite 4.2 given a thinking budget
tends to reason past its token cap and never emit a payload at all. The four benchmark arms,
`{base, tuned} × {thinking, suppressed}`, exist to separate those two effects. What they
measured is in [Status](#status) below.

## Data and licensing

The default corpus is synthetic, generated locally, and carries no third-party license. An
opt-in `--source medqa` path applies weak labels to
[MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options); its terms are
yours to check. No clinical dataset is vendored. Details in each directory's *Data and
licensing* section.

**None of this is a medical device or clinical decision support.** It is a worked example of
constraining a language model's output format.
