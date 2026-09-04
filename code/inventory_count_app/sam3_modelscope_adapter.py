from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inventory_count.env import configure_runtime_env, repo_root


class SAM3Adapter:
    """SAM3 box-prompt adapter backed by ModelScope-downloaded Transformers weights.

    Expected local files:
        models/sam3/facebook_sam3/config.json
        models/sam3/facebook_sam3/model.safetensors
        tokenizer/processor files
    """

    def __init__(self, model_dir: str = "", device: str | None = None, crop_pad_ratio: float = 0.12) -> None:
        configure_runtime_env()
        if not model_dir:
            model_dir = str(repo_root() / "models" / "sam3" / "facebook_sam3")
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        self.model_dir = Path(model_dir)
        if not (self.model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"SAM3 model.safetensors not found under {self.model_dir}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crop_pad_ratio = crop_pad_ratio
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = Sam3TrackerProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = Sam3TrackerModel.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

    def segment_box(self, image: np.ndarray, bbox: tuple[int, int, int, int], label: str) -> np.ndarray | None:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad = int(round(max(bw, bh) * self.crop_pad_ratio))
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(w, x2 + pad)
        cy2 = min(h, y2 + pad)
        crop = image[cy1:cy2, cx1:cx2]
        local_box = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.ndim == 3 else crop
        pil = Image.fromarray(rgb)
        box = [[list(map(float, local_box))]]
        inputs = self.processor(images=pil, input_boxes=box, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        if masks.numel() == 0:
            return None
        mask = masks[0]
        while mask.ndim > 2:
            mask = mask[0]
        mask_np = mask.detach().cpu().numpy()
        if mask_np.shape[:2] != crop.shape[:2]:
            mask_np = cv2.resize(mask_np.astype("float32"), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        full = np.zeros((h, w), dtype="uint8")
        full[cy1:cy2, cx1:cx2] = (mask_np > 0.5).astype("uint8")
        return full
