Build a strong PyTorch model and training recipe for the task in `README.md`.

Use a single-stage 1D backbone whose blocks preserve the sequence length and feature width of the stem output.

Use the existing data loader and training workflow as references, preserving the original splits and evaluation metric. Do not read or reuse the reference model or its model-specific feature extraction code. Replace the reference model in this project with your own, adapt the training recipe to it, and remove unused code.

Implementation:
- Implement the model directly in standard PyTorch and train from scratch (no pretrained weights, opaque third-party model wrappers, or custom CUDA/Triton/C++ kernels).
- Train and evaluate in FP32 with PyTorch’s default precision settings. Do not add AMP support.
- Keep data loading, model definition, training, and evaluation cleanly separated. Save the best checkpoint and validation metrics.
- Train on the dataset's `train` split and validate on `val`. Reserve `test` for final evaluation only. Do not inspect the test split or use test results to guide model design or training decisions.
- At evaluation time, preprocessing and predictions must not depend on other examples or dataset order.
- You may consult related work. Update `README.md` to document your approach and cite sources while preserving the original task description.
- Use Google-style docstrings and PEP 585/604 type hints. Omit `from __future__ import annotations` and `TYPE_CHECKING` imports.

Environment:
- Use `uv` to manage a project-local `.venv` with Python 3.12 and `torch==2.15.0` from PyPI. Declare dependencies in `pyproject.toml` and generate `uv.lock`.
- Use one GPU per run. On NVIDIA systems, set `CUDA_VISIBLE_DEVICES` on the command line rather than in code.

Verification:
- Run only a short train/validation smoke test on real data with `uv run --locked` without leaving smoke-test code in the project.
- Use an independent read-only subagent to review the repository for bugs, mathematical correctness, data leakage, split and metric fidelity, and unused code. Fix any real issues, re-run the smoke test, and repeat the review until it passes.
- Once the review and smoke test pass, commit your changes. Do not commit `.venv`, datasets, or temporary artifacts.
