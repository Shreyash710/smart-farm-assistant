# ML environment

## Before repair

- Python: 3.14.7
- PyTorch: 2.13.0+cpu
- TorchVision: 0.28.0
- TorchAudio: not installed
- CUDA runtime reported by PyTorch: `None`
- `torch.cuda.is_available()`: `False`
- NVIDIA driver: 610.88
- NVIDIA CUDA UMD: 13.3
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- VRAM: 4096 MiB

The CPU-only packages were installed in the user Python site-packages, not in
a project virtual environment. No global packages were uninstalled or
modified.

## Repair

A project-local `.venv` was created. Official Python 3.14 Windows wheels from
the PyTorch CUDA 13.0 index were installed:

```text
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0+cu130 torchvision==0.29.0+cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ultralytics
```

FastAPI's multipart upload path is declared through
`python-multipart>=0.0.9` in `requirements.txt`. The installed project
environment was verified with `python-multipart 0.0.32`.

The official index exposed `cp314-win_amd64` wheels for this exact stack.
TorchAudio was not installed because it is not a project dependency and no
matching 2.14.0 CUDA wheel was required.

## After repair

- Python: 3.14.7
- PyTorch: 2.14.0+cu130
- TorchVision: 0.29.0+cu130
- TorchAudio: not installed
- CUDA runtime reported by PyTorch: 13.0
- `torch.cuda.is_available()`: `True`
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- VRAM: 4096 MiB
- Ultralytics: recorded by `.venv\Scripts\python.exe -m pip show ultralytics`

Verification:

```text
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); x=torch.tensor([1.0,2.0],device='cuda'); print(x.sum().item())"
.\.venv\Scripts\python.exe -c "import torch; from ultralytics import YOLO; print('ultralytics import=OK')"
.\.venv\Scripts\python.exe -c "from fastapi import FastAPI, File, UploadFile; from api.app import app; print(any(route.path == '/scan' for route in app.routes)); print('multipart upload path=OK')"
```

Both commands completed successfully. The baseline checkpoint was loaded and
GPU inference was verified before training. The original checkpoint SHA256 was
`ACC068B32398D2AF4C6AD73D1114F1C12389486C8EE2774153FF5D35DE836C24`.
The public copy has relative training paths. Run `python scripts/pest_demo.py`
to verify the current hashes of both detectors.

## Compatibility notes

The active Python 3.14 interpreter is supported by the available official
`cp314` wheels. The project must use `.venv\Scripts\python.exe`; invoking the
global `python` continues to select the old CPU-only user-site installation.
