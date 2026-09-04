from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inventory_count.env import configure_runtime_env


def main() -> None:
    configure_runtime_env()

    import cv2
    import numpy as np
    import openpyxl
    import pandas as pd
    import torch
    import transformers
    import ultralytics

    print("python environment: ok")
    print("torch:", torch.__version__)
    print("torch cuda available:", torch.cuda.is_available())
    print("torch cuda:", torch.version.cuda)
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
    print("numpy:", np.__version__)
    print("opencv:", cv2.__version__)
    print("openpyxl:", openpyxl.__version__)
    print("pandas:", pd.__version__)
    print("ultralytics:", ultralytics.__version__)
    print("transformers:", transformers.__version__)

    try:
        import paddle

        print("paddle:", paddle.__version__)
        print("paddle cuda compiled:", paddle.device.is_compiled_with_cuda())
        print("paddle device:", paddle.get_device())
    except Exception as exc:
        print("paddle import failed:", repr(exc))

    try:
        import paddleocr

        print("paddleocr: import ok", getattr(paddleocr, "__version__", "unknown"))
    except Exception as exc:
        print("paddleocr import failed:", repr(exc))


if __name__ == "__main__":
    main()
