from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inventory_count.env import configure_runtime_env, repo_root


class SAM3ConceptAdapter:
    def __init__(self, model_dir: str = "", device: str | None = None) -> None:
        configure_runtime_env()
        if not model_dir:
            model_dir = str(repo_root() / "models" / "sam3" / "facebook_sam3")
        from transformers import Sam3Model, Sam3Processor

        self.model_dir = Path(model_dir)
        if not (self.model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"SAM3 model.safetensors not found under {self.model_dir}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Sam3Processor.from_pretrained(str(self.model_dir), local_files_only=True)
        # Use float32 for the concept model; current post-processing path does not accept bfloat16 outputs reliably.
        self.model = Sam3Model.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

    def to_device(self, device: str) -> "SAM3ConceptAdapter":
        target = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        if self.device != target:
            self.model.to(target)
            self.device = target
            if target == "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self

    def segment_text(
        self,
        image: np.ndarray,
        prompt: str,
        *,
        threshold: float = 0.25,
        mask_threshold: float = 0.5,
    ) -> list[dict]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
        pil = Image.fromarray(rgb)
        inputs = self.processor(images=pil, text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        masks = results["masks"].detach().cpu().numpy() if len(results["masks"]) else np.empty((0, *image.shape[:2]))
        boxes = results["boxes"].detach().cpu().numpy() if len(results["boxes"]) else np.empty((0, 4))
        scores = results["scores"].detach().cpu().float().numpy() if len(results["scores"]) else np.empty((0,))
        out = []
        h, w = image.shape[:2]
        for idx, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            out.append(
                {
                    "prompt": prompt,
                    "prompt_index": idx,
                    "score": float(score),
                    "bbox": (x1, y1, x2, y2),
                    "mask": (mask > 0).astype("uint8"),
                }
            )
        return out
