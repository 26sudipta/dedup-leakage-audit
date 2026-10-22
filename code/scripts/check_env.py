"""T05 check: print library versions and the GPU name seen by PyTorch.

Run on your machine and on Colab/Kaggle:  python code/scripts/check_env.py
"""
import importlib
import platform

LIBS = ["torch", "torchvision", "sklearn", "numpy", "pandas", "PIL",
        "h5py", "matplotlib", "transformers"]

print(f"Python {platform.python_version()} on {platform.platform()}")
missing = []
for name in LIBS:
    try:
        mod = importlib.import_module(name)
        print(f"  {name:<13} {getattr(mod, '__version__', '?')}")
    except ImportError:
        missing.append(name)
        print(f"  {name:<13} MISSING")

import torch  # noqa: E402

if torch.cuda.is_available():
    print(f"CUDA {torch.version.cuda}; GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No CUDA GPU visible to PyTorch (CPU-only build or no driver).")

if missing:
    raise SystemExit(f"Missing: {', '.join(missing)}")
