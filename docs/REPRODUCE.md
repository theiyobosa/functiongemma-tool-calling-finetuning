# Reproduce the experiments

## Experimental question

Google FunctionGemma 270M IT emits native function-call syntax. We want it to handle the decision to call, clarify or say it cannot complete a request, while preserving correct tool names and arguments. The experiment is supervised fine-tuning on chosen responses in NVIDIA When2Call's preference split; it is not DPO or reinforcement learning.

### Dataset and frozen splits

| Stage | Train | Development | Held-out |
|---|---:|---:|---:|
| v1 | 6,977 | 851 | 862 |
| v2 | 7,000 | 851 | 862 |

Source preference rows: 9,000. V1 quarantines 298 problematic rows and removes 12 duplicate contexts, leaving 8,690. Schema types are normalized, only valid calls and unambiguous text labels are accepted, official-test question overlaps are excluded, and normalized questions are grouped before a deterministic hash split. The manifests record exact hashes.

V2 adds 23 individually reviewed, training-only contradictory examples (13 call, 9 clarify, 1 cannot), leaving development and held-out byte-for-byte unchanged. The audit records unresolved or evaluation-only groups. The official test is used only to exclude overlaps, never for training. Reported results use the project's own held-out split, not the official NVIDIA benchmark.

## Reconstruct both datasets

Run from the repository root. Python 3.11+ and pinned data-preparation dependencies:

~~~bash
pip install -r requirements-dev.txt
python src/fetch_dataset.py
python src/prepare_pref.py
python src/check_prepared.py
python src/repair_conflicts.py
python src/prepare_v2.py
python src/verify_data.py
~~~

The fetch script verifies SHA-256 against the exact pinned Parquet converter revision. The final command verifies every recorded file and both manifests. DVC pointers are included for both reconstructed directories; no external DVC remote is required. If you use DVC, install it from requirements.txt, run dvc add prepared_v1 prepared_v2 and compare the pointers.

## Model and training environment

Model: google/functiongemma-270m-it pinned to revision 39eccb091651513a5dfb56892d3714c1b5b8276c. The base files are fetched separately with an authorized HF read token and verified by SHA-256. No base weights or credentials are shipped in this repo.

GPU runs used a single RTX 4090, PyTorch 2.8.0+cu128, Transformers 4.57.3, PEFT 0.18.1, FP32 training, BF16 greedy evaluation. Install a suitable official PyTorch build and the other pinned requirements. CPU training is supported by the code but slower; the reported results were produced on CUDA.

~~~bash
# Tested Linux CUDA 12.8 environment
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python src/fetch_original.py
~~~

The download script reads HF_TOKEN from the environment or prompts without echoing it. Use a scoped token and accept the official base model terms. Never put a token in Git.

### V1 run

~~~bash
python src/train_lora.py --model-dir functiongemma_original --out runs/v1_train --device cuda --activation-checkpointing --checkpoint-interval 100
python src/eval_portable.py --model-dir functiongemma_original --adapter runs/v1_train/step-00437 --split dev --out runs/v1_dev_paired --device cuda
python src/eval_portable.py --model-dir functiongemma_original --split heldout --out runs/original_heldout_paired --device cuda
python src/eval_portable.py --model-dir functiongemma_original --adapter runs/v1_train/step-00437 --split heldout --out runs/v1_heldout_paired --device cuda
python src/compare_portable.py --original runs/original_heldout_paired --fine runs/v1_heldout_paired --out runs/paired_comparison.json
~~~

LoRA rank 8, alpha 16, dropout 0.05; 1,898,496 trainable parameters. AdamW, 1e-4 LR, microbatch 2, gradient accumulation 8, one epoch / 437 optimizer updates. Only assistant response tokens contribute to the training loss. Original v1 was resumed from a CPU run onto GPU; the published adapter is the verified completed checkpoint. A fresh CUDA training run reproduces the recipe, not necessarily bitwise-identical adapter weights.

### V2 controlled follow-up

Repeat a same-settings GPU control, 1.75x call-target weighting, lower LR (5e-5) with two weighted epochs, and training-only repair with matched settings. The exact configs are in configs/. The recorded selection is in experiments/selection/.

After v1 training and evaluation, run the sequential supervisor only if you have reserved sufficient compute time. It takes an absolute UNIX deadline and does **not** stop external compute billing.

~~~bash
# Example: three hours from now. Set your own runtime/budget.
deadline=$(python -c 'import time; print(int(time.time()+3*3600))')
python src/run_series.py "$deadline" functiongemma_original
~~~

The supervisor evaluates every candidate on development, selects only a candidate whose false-call rate is at most 3 percentage points above v1, breaks overall ties using exact calls and tool name, and evaluates only the selected candidate on the held-out set. Use a fresh checkout/output for repetitions. Do not tune against held-out outcomes.

### Metrics

- **End-to-end:** exact tool and argument match on tool-call rows, or matching heuristic clarify/cannot-answer route on a non-call row.
- **Call vs no-call:** predicted call decision matches expected call/no-call class.
- **Three-way route accuracy:** correct call, clarify or cannot-answer label.
- **Exact tool + arguments:** strict equality on required-call rows (272).
- **Tool name accuracy:** correct name over all required-call rows, including missed calls.
- **False-call rate:** unnecessary attempts including malformed calls on non-call rows (590).
- **Schema-valid predicted calls:** parser and schema checks, not actual execution.

Results are archived as aggregate JSON and per-row outcome flags. Raw prediction texts are not redistributed. The PDFs explain paired regressions and why v1 is recommended. See [tracking](TRACKING.md) and [inference](INFERENCE.md).
