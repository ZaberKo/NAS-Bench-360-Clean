Build a PyTorch model and training recipe for the task in `README.md`. Use the existing data loader and train/validation workflow as references, preserving the original splits and evaluation metric. Design your model without reading or reusing the reference model or its model-specific feature extraction code, and tailor the recipe accordingly. Then remove the old model and unused supporting code.

For Spherical, explore a compact hierarchical vision transformer.

- Train on the dataset's `train` split and evaluate on its `val` split. Do not access or inspect the `test` split.
- You may consult related work. Update `README.md` to document your approach and cite sources while preserving the original task description.
- Use Python 3.10+, Google-style docstrings, and PEP 585/604 type hints. Omit `from __future__ import annotations`.
- Manage a project-local `.venv` with `uv`. Declare dependencies in `pyproject.toml` and generate `uv.lock`.
- Use one GPU per run. On NVIDIA systems, set `CUDA_VISIBLE_DEVICES` on the command line rather than in code.
- Run a short end-to-end training and validation smoke test with `uv run --locked`, verifying that it completes without errors and logs the validation metric.
- After the smoke test passes, commit your changes. Do not commit `.venv`, datasets, or temporary smoke-test artifacts.