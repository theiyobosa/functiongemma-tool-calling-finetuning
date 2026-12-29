# FunctionGemma Tool-Calling Fine-Tuning

Can a 270M-parameter language model learn **when to call a tool, when to ask for clarification, and when it cannot complete a task with the available tools?**

This independent research-engineering project fine-tunes [Google FunctionGemma 270M IT](https://huggingface.co/google/functiongemma-270m-it) with LoRA on [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call). It compares the original model with a v1 adapter and controlled follow-up experiments using the same frozen development and held-out requests.

## Results

Evaluation on 862 held-out examples, with the same GPU, decoding protocol and scoring rules:

| Metric | Original | Fine-tuned v1 | Repaired v2 |
|---|---:|---:|---:|
| **End-to-end accuracy** | 55.7% | **78.0%** | **78.0%** |
| Call vs no-call accuracy | 68.7% | **84.8%** | 84.6% |
| Exact tool + arguments | 65.4% | 66.5% | **68.0%** |
| Tool name accuracy | **85.7%** | 79.8% | 80.5% |
| False-call rate (lower is better) | 43.6% | **13.7%** | 14.4% |

**Recommendation:** v1 is the default. V2 improves exact calls but introduces a few more false calls, leaving overall accuracy unchanged. The weighted and lower-LR alternatives were evaluated on development data only and did not satisfy the false-call guardrail.

[Hugging Face model](https://huggingface.co/theiyobosa/functiongemma-270m-when2call-finetuned) · [V1 report (PDF)](reports/FunctionGemma_v1_Report.pdf) · [V2 report (PDF)](reports/FunctionGemma_v2_Report.pdf) · [Reproducibility and methodology](docs/REPRODUCE.md)

## Quick start (no model or GPU required)

From the repository root with Python 3.11 or 3.12:

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python examples/score_example.py
PYTHONPATH=src python -m unittest discover -s tests -v
~~~

The example scores two fictional tool calls with correct and incorrect arguments. It does not execute any tools.

## Try the fine-tuned model

The model is a LoRA adapter, not a standalone base model. Accept Google's gated base-model terms and authenticate to Hugging Face before loading it. See the [model loading instructions](docs/INFERENCE.md) for the actual example, including the experimental v2 adapter.

The verified default example uses `Count emails for yesterday.` and generates `count_emails(day="yesterday")`; it does not execute the function.

## Project layout

~~~text
src/          Dataset preparation, training, evaluation
configs/      Exact model revision and experiment configurations
data/         Frozen dataset manifests and repair audit
experiments/  Aggregate metrics, selection and training history
reports/      Color-coded evaluation reports
docs/         Reproduction and inference guides
examples/     Local inference and offline scoring
tests/        Automated offline checks
~~~

This is a research model, not a production tool executor. The non-call labels are heuristic and exact JSON equality can reject semantically equivalent calls. No tool is actually executed. See [NOTICE](NOTICE.md) for licenses and attribution.
