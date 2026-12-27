# Inference and model loading

The recommended checkpoint is v1. The repaired v2 checkpoint is experimental.

1. Review and accept the [Google FunctionGemma model terms](https://huggingface.co/google/functiongemma-270m-it).
2. Install the appropriate PyTorch build and pinned requirements.txt dependencies.
3. Authenticate to Hugging Face using hf auth login or an environment-provided read token. Do not commit or share the token.

~~~bash
python examples/predict.py --adapter theiyobosa/functiongemma-270m-when2call-finetuned
~~~

To compare the experimental model:

~~~bash
python examples/predict.py --adapter theiyobosa/functiongemma-270m-when2call-finetuned --subfolder experimental-v2
~~~

Pass a question with --question and choose CPU, CUDA or MPS with --device (hardware-specific performance is not established here). The example defines one fictional email-count tool and prints the predicted route, parsed calls and raw output. It performs no actual email or tool calls. Outputs are not guaranteed for novel prompts. To reproduce measurements see [Reproduce](REPRODUCE.md).

The adapter config refers to the original pinned Google model. Tensor bytes and SHA-256 are unchanged from the evaluated checkpoint; only portability metadata in adapter_config.json was changed. See the [adapter manifest](../experiments/adapter_manifest.json) for provenance.
