# Data and experiment tracking

~~~text
NVIDIA When2Call -> cleaning/repair -> frozen train/dev/heldout
                                         | DVC hashes + manifest
                                         v
Google FunctionGemma -> LoRA training -> adapter checkpoint
                             | MLflow run/config/loss/gradients
                             v
                     frozen evaluation -> metrics + report
~~~

DVC versions the prepared data directories; manifests provide independently verifiable SHA-256 hashes. DVC pointers are committed; raw/processed datasets and cache remain locally generated.

The evaluators and trainers create a local MLflow store at mlruns/, experiment name FunctionGemma-When2Call. Training logs loss, LR, gradient norm, timing, configuration and checkpoint snapshots; evaluation logs metrics and generated artifacts. To view your own rerun:

~~~bash
mlflow ui --backend-store-uri ./mlruns
~~~

The experiment JSON, selection and training logs in experiments/ are actual exported measurements. Raw model outputs, run-specific local artifact URIs, credentials, optimizer state and base weights are not in GitHub. Model adapters are stored separately on Hugging Face.
