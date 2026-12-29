# Inference and model loading

The recommended checkpoint is v1. The repaired v2 checkpoint is experimental.

1. Review and accept the [Google FunctionGemma model terms](https://huggingface.co/google/functiongemma-270m-it).
2. Install the appropriate PyTorch build and pinned requirements.txt dependencies.
3. Create a read token with access to the gated Google repository (and the adapter repository if private). Authenticate using `hf auth login`, set `HF_TOKEN`, or let the script prompt securely for a token. If you use separate tokens, set `BASE_HF_TOKEN` for Google and `HF_TOKEN` for the adapter. Do not commit or share either token.

~~~bash
python examples/predict.py --adapter theiyobosa/functiongemma-270m-when2call-finetuned
~~~

The default question is `Count emails for yesterday.` and was verified to generate `count_emails(day="yesterday")` on v1. The following exact question was also confirmed to call correctly:

~~~bash
python examples/predict.py --adapter theiyobosa/functiongemma-270m-when2call-finetuned --question "Count emails for today."
~~~

To compare the experimental model:

~~~bash
python examples/predict.py --adapter theiyobosa/functiongemma-270m-when2call-finetuned --subfolder experimental-v2
~~~

Pass a question with --question and choose CPU, CUDA or MPS with --device (hardware-specific performance is not established here). The example defines one fictional email-count tool and prints the predicted route, parsed calls and raw output. It performs no actual email or tool calls. Outputs are not guaranteed for novel prompts. For example, v1 incorrectly asks for clarification on `Count my emails for today.`, `Count my emails for yesterday.` and `How many emails did I receive today?`; v2 correctly called the tool for all three in local CPU smoke tests. These observations are separate from the held-out benchmark. To reproduce measurements see [Reproduce](REPRODUCE.md).

The adapter config refers to the original pinned Google model. Tensor bytes and SHA-256 are unchanged from the evaluated checkpoint; only portability metadata in adapter_config.json was changed. See the [adapter manifest](../experiments/adapter_manifest.json) for provenance.
