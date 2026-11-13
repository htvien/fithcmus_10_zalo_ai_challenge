# Offline installation (no internet)

Three wheel bundles, built by `tools/build_wheelhouse.sh` from fully pinned lock files. Each lock file was resolved with `uv pip compile` for the target Python and manylinux x86_64.

| Bundle | For | Lock file | Contents | Size |
|---|---|---|---|---|
| `wheelhouse-kaggle-py313/` | Kaggle (Python 3.13, glibc 2.39, **torch 2.11.0+cu130 preinstalled**) | `requirements-kaggle-extra-py313.lock` | vLLM **0.26.0** + every dependency except the heavy torch/CUDA binaries (178 wheels, incl. numpy 2.4.6, setuptools 80.10.2); `python-calamine`, `openpyxl`, `pyyaml` | ≈ 1.2 GB |
| `wheelhouse-torch-cu130-py313/` | the same, only if the image has **no** torch 2.11 | `torch-stack-py313.lock` | torch 2.11.0, torchvision 0.26.0, torchaudio 2.11.0, triton 3.6.0, nvidia-* / cuda-* (CUDA 13), 22 wheels | ≈ 2.6 GB |
| `wheelhouse-docker-py312/` | the Docker image `vllm/vllm-openai:v0.10.1.1` (Python 3.12) | `requirements-docker-py312.lock` | pandas 2.2.3, python-calamine 0.3.1, openpyxl 3.1.5, pyyaml + deps, 10 wheels | ≈ 31 MB |

## Why vLLM 0.26.0 on Kaggle

- vLLM 0.10.1.1 (the organisers' image) does not support Python 3.13 (`Requires-Python <3.13`).
- vLLM 0.22.1 → 0.26.0 are the releases that pin **`torch==2.11.0`**. That is exactly the torch already on Kaggle (2.11.0+cu130).
- PyPI's torch 2.11.0 is a CUDA 13 build (`nvidia-*-cu13`, runtime 13.0.96), so the vLLM wheel and the preinstalled torch share one CUDA major version.
- Newer vLLM versions (0.27+) pin torch 2.13/2.14 and would replace torch.
- The code supports both APIs: `GuidedDecodingParams` (0.10.x) and `StructuredOutputsParams` (≥ 0.11). See `src/datamate/llm.py`.

## Install (Kaggle, internet OFF)

```bash
pip install --no-index --find-links /kaggle/input/<wheels>/wheelhouse-kaggle-py313 \
            [--find-links /kaggle/input/<wheels>/wheelhouse-torch-cu130-py313] \
            -r offline/requirements-kaggle.in
python -c "import vllm, torch, python_calamine; print(vllm.__version__, torch.__version__)"
```

- `requirements-kaggle.in` lists only the top-level packages. pip keeps any preinstalled package that already satisfies a requirement and installs the rest from the wheelhouse.
- `--no-index` guarantees no network access.
- **Install `python-calamine` or `openpyxl`.** Without either, every `.xlsx` business is lost. This caused 2,418 of 3,000 abstentions in the first Kaggle run. The loader now falls back to openpyxl automatically and reports file read errors in `logs/run_info.json`.

## Docker build offline

In the `Dockerfile`, replace the `pip install -r requirements.txt` line with:

```dockerfile
COPY offline/wheelhouse-docker-py312 /tmp/wheels
RUN pip install --no-index --find-links /tmp/wheels -r /code/requirements.txt && rm -rf /tmp/wheels
```

## Rebuilding the bundles (machine with internet)

```bash
uv pip compile offline/requirements-kaggle.in --python-version 3.13 --python-platform x86_64-manylinux_2_28 -o offline/requirements-kaggle-py313.lock
bash tools/build_wheelhouse.sh offline/requirements-kaggle-extra-py313.lock offline/wheelhouse-kaggle-py313 3.13
bash tools/build_wheelhouse.sh offline/torch-stack-py313.lock offline/wheelhouse-torch-cu130-py313 3.13
bash tools/build_wheelhouse.sh offline/requirements-docker-py312.lock offline/wheelhouse-docker-py312 3.12
```

`<bundle>/FAILED.txt` lists any requirement without a matching binary wheel. It is empty for all three bundles as built on 2026-11-10.

## Verification (2026-11-10)

| Bundle | Check | Result |
|---|---|---|
| Kaggle extra + torch | `pip install --dry-run --no-index` in a clean Python 3.13 venv | **200 packages resolve fully offline**: vllm 0.26.0, torch 2.11.0, transformers 5.22.2, xgrammar 0.2.7, flashinfer 0.6.14, numpy 2.4.6, setuptools 80.10.2 |
| Docker | real `pip install --no-index` in a clean Python 3.12 venv, then import | ok (pandas 2.2.3, python-calamine, openpyxl, pyyaml) |

Problems found and fixed while building:
- `uv pip compile` omits setuptools by default, but vLLM needs `setuptools<81`.
- Resolving the torch stack separately picked numpy 2.5.4, while numba needs `numpy<2.5`. Every version now comes from one resolution.
- Some NVIDIA wheels are tagged `manylinux_2_18` / `manylinux_2_25`. The script now accepts every `manylinux_2_5 … manylinux_2_39` tag.

**Not verified:** a real install with CUDA on a GPU. That happens in the notebook's install cell, which prints the import check.

**Upload tip:** put the bundle directories in one Kaggle dataset. The notebook passes every directory that contains `.whl` files to `--find-links`.
