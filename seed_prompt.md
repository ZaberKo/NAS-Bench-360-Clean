Copy the entire contents of `{{REFERENCE_DIR}}` into the current directory, then run `git init`.

Build a PyTorch model and training recipe for the task described in `README.md`. Use the copied code as a reference for loading data, training, and validation. Design your own model without reading or reusing the reference model code or its model-specific feature extraction code.

- Train on the dataset's `train` split and evaluate on its `val` split. Do not access its `test` split.
- You may consult related work. Cite sources in the new project's `README.md`.
- Use Python 3.10+, Google-style docstrings, and PEP 585/604 type hints. Omit `from __future__ import annotations`.
- Manage a project-local `.venv` with uv. Declare dependencies in `pyproject.toml` and generate `uv.lock`.
- Use one GPU per run. On NVIDIA systems, you may use `CUDA_VISIBLE_DEVICES` to expose only the selected GPU to the training process.
- Run a short training and validation smoke test with `uv run --locked`.
- After the smoke test passes, commit your changes.
