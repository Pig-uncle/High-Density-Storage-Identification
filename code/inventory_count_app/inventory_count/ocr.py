from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .env import configure_runtime_env


@dataclass(frozen=True)
class OCRToken:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int] | None = None


class OCRBackend(Protocol):
    name: str

    def recognize(self, image: np.ndarray) -> list[OCRToken]:
        ...


class MissingOCRBackend:
    name = "missing"

    def recognize(self, image: np.ndarray) -> list[OCRToken]:
        return []


class PaddleOCRBackend:
    name = "paddleocr"

    def __init__(self, use_gpu: bool = False) -> None:
        configure_runtime_env()
        try:
            import torch  # noqa: F401
        except Exception:
            pass
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except Exception as exc:
            raise RuntimeError("PaddleOCR is not installed. Install paddleocr to enable OCR.") from exc
        try:
            self.reader = PaddleOCR(
                lang="ch",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                text_rec_score_thresh=0.2,
                use_gpu=use_gpu,
                show_log=False,
            )
            self.api = "paddleocr3" if hasattr(self.reader, "predict") else "paddleocr2"
        except TypeError:
            self.reader = PaddleOCR(use_angle_cls=True, lang="ch", use_gpu=use_gpu, show_log=False)
            self.api = "paddleocr2"

    def recognize(self, image: np.ndarray) -> list[OCRToken]:
        if self.api == "paddleocr3":
            result = self.reader.predict(image, use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True)
            return _parse_paddleocr3(result)
        result = self.reader.ocr(image, cls=True)
        return _parse_paddleocr2(result)


def _parse_paddleocr2(result: object) -> list[OCRToken]:
        tokens: list[OCRToken] = []
        for page in result or []:
            for line in page or []:
                if len(line) < 2:
                    continue
                points, payload = line[0], line[1]
                text, confidence = payload[0], float(payload[1])
                xs = [int(p[0]) for p in points]
                ys = [int(p[1]) for p in points]
                tokens.append(OCRToken(text=str(text), confidence=confidence, bbox=(min(xs), min(ys), max(xs), max(ys))))
        return tokens


def _parse_paddleocr3(result: object) -> list[OCRToken]:
    tokens: list[OCRToken] = []
    pages = result if isinstance(result, list) else [result]
    for page in pages:
        data = page if isinstance(page, dict) else getattr(page, "json", None)
        if callable(data):
            data = data()
        if isinstance(data, dict) and "res" in data and isinstance(data["res"], dict):
            data = data["res"]
        if not isinstance(data, dict):
            continue
        texts = data.get("rec_texts") or data.get("texts") or []
        scores = data.get("rec_scores") or data.get("scores") or []
        boxes = data.get("rec_boxes") or data.get("dt_polys") or data.get("boxes") or []
        for idx, text in enumerate(texts):
            score = float(scores[idx]) if idx < len(scores) else 0.0
            bbox = None
            if idx < len(boxes):
                arr = np.asarray(boxes[idx]).astype(int)
                if arr.ndim == 1 and arr.size >= 4:
                    bbox = (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]))
                elif arr.ndim >= 2 and arr.shape[-1] >= 2:
                    xs = arr[:, 0]
                    ys = arr[:, 1]
                    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            tokens.append(OCRToken(text=str(text), confidence=score, bbox=bbox))
    return tokens


def build_ocr_backend(require_ocr: bool, use_gpu: bool = False) -> OCRBackend:
    try:
        return PaddleOCRBackend(use_gpu=use_gpu)
    except Exception:
        if require_ocr:
            raise
        return MissingOCRBackend()


def preprocess_variants(image: np.ndarray) -> list[np.ndarray]:
    variants = [image]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    variants.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR))
    sharp = cv2.GaussianBlur(clahe, (0, 0), 3)
    sharp = cv2.addWeighted(clahe, 1.6, sharp, -0.6, 0)
    variants.append(cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR))
    binary = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)
    variants.append(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))
    for angle in (90, 180, 270):
        flag = {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }[angle]
        variants.append(cv2.rotate(image, flag))
    return variants


def recognize_best_effort(backend: OCRBackend, image: np.ndarray, max_variants: int = 0) -> list[OCRToken]:
    best: list[OCRToken] = []
    best_score = -1.0
    variants = preprocess_variants(image)
    if max_variants > 0:
        variants = variants[:max_variants]
    for variant in variants:
        tokens = backend.recognize(variant)
        score = sum(token.confidence for token in tokens)
        if score > best_score:
            best = tokens
            best_score = score
    return best
