Build a PyTorch model and training recipe for the task in the `README.md` under `{{REFERENCE_DIR}}`.

- Use the reference directory only for data loading and train/validation workflow. Leave it unchanged. Design your model independently without reading or reusing its model code, model-specific features, or checkpoints.
- Train on the dataset's `train` split and evaluate on its `val` split. Do not access its `test` split.
- You may consult related work. Cite sources in the new project's `README.md`.
- Use Python 3.10+, Google-style docstrings, and PEP 585/604 type hints. Omit `from __future__ import annotations`.
- Manage a project-local `.venv` with uv. Declare dependencies in `pyproject.toml` and keep `uv.lock`.
- Use one GPU per run. On NVIDIA systems, you may use `CUDA_VISIBLE_DEVICES` to expose only the selected GPU to the training process.
- After implementation, run a short training and validation smoke test with `uv run --locked`.
