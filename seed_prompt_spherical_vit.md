Build a strong PyTorch model and training recipe for the task in `README.md`.

Explore a compact hierarchical vision transformer.

Use the existing data loader and train/validation workflow as references, preserving the original splits and evaluation metric. Design your model without reading or reusing the reference model or its model-specific feature extraction code, and tailor the recipe accordingly. Then remove the old model and unused supporting code.

- Implement the model directly in standard PyTorch and train from scratch (no pretrained weights, opaque third-party model wrappers, or custom CUDA/Triton/C++ kernels).
- Keep data loading, evaluation, model definition, and training cleanly separated; save the best checkpoint and validation metrics, and support checkpoint-only evaluation.
- Train on the dataset's `train` split and evaluate on its `val` split. Keep `test`-split loading intact for final evaluation, but do not access or inspect the `test` split.
- At evaluation time, preprocess and predict each example independently, without relying on its dataset index, order, or other examples. Preserve any required aggregation within an example.
- You may consult related work. Update `README.md` to document your approach and cite sources while preserving the original task description.
- Use Google-style docstrings and PEP 585/604 type hints. Omit `from __future__ import annotations` and `TYPE_CHECKING` imports.
- Use `uv` to manage a project-local `.venv` with Python 3.12 and `torch==2.15.0` from PyPI. Generate `uv.lock`.
- Train and evaluate in FP32 with PyTorch’s default precision settings. Do not add mixed precision or precision switches.
- Use one GPU per run. On NVIDIA systems, set `CUDA_VISIBLE_DEVICES` on the command line rather than in code.
- Run only a short smoke test on real data with `uv run --locked`. Verify the Python and PyTorch versions, training, validation metric logging, and checkpoint-only evaluation. Starting from raw inputs, verify that reordering a few validation examples or changing batch composition where supported leaves predictions unchanged within numerical tolerance.
- Use an independent read-only subagent to review the repository for bugs, logical and mathematical soundness, data leakage, split and metric fidelity, and unused leftover code. Fix any real issues yourself, re-run the smoke test, and repeat the review until no real issues remain.
- Once the review and smoke test pass, commit your changes. Do not commit `.venv`, datasets, or temporary smoke-test artifacts.
