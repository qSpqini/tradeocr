from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

MODEL_ROOT = Path(os.getenv("OCR_MODEL_ROOT", Path(__file__).resolve().parent / "models"))
MODEL_ROOT.mkdir(parents=True, exist_ok=True)

_engine = None
_engine_error: str | None = None
_engine_lock = threading.Lock()
_inference_lock = threading.Lock()


def build_engine():
    global _engine, _engine_error

    if _engine is not None:
        return _engine

    with _engine_lock:
        if _engine is not None:
            return _engine

        try:
            from rapidocr import (
                EngineType,
                LangDet,
                LangRec,
                ModelType,
                OCRVersion,
                RapidOCR,
            )

            rec_lang_name = os.getenv("OCR_REC_LANG", "eslav").strip().lower()
            rec_lang_map = {
                "eslav": LangRec.ESLAV,
                "cyrillic": LangRec.CYRILLIC,
            }
            rec_lang = rec_lang_map.get(rec_lang_name, LangRec.ESLAV)

            params = {
                "Global.model_root_dir": str(MODEL_ROOT),
                "Global.use_det": True,
                "Global.use_cls": False,
                "Global.use_rec": True,
                "Global.text_score": float(os.getenv("OCR_TEXT_SCORE", "0.35")),
                "Global.log_level": os.getenv("OCR_LOG_LEVEL", "info"),

                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MOBILE,
                "Det.ocr_version": OCRVersion.PPOCRV5,

                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": rec_lang,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
            }

            _engine = RapidOCR(params=params)
            _engine_error = None
            return _engine
        except Exception as exc:
            _engine_error = f"{type(exc).__name__}: {exc}"
            raise


def get_engine_error() -> str | None:
    return _engine_error


def is_loaded() -> bool:
    return _engine is not None


def _box_to_list(box: Any) -> list[list[int]]:
    try:
        if hasattr(box, "tolist"):
            box = box.tolist()
        return [[int(round(float(p[0]))), int(round(float(p[1])))] for p in box[:4]]
    except Exception:
        return [[0, 0], [1, 0], [1, 1], [0, 1]]


def recognize(image_path: str) -> dict[str, Any]:
    engine = build_engine()

    with _inference_lock:
        result = engine(
            image_path,
            use_det=True,
            use_cls=False,
            use_rec=True,
        )

    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)

    if txts is None:
        txts = []
    if scores is None:
        scores = []
    if boxes is None:
        boxes = []

    items: list[dict[str, Any]] = []
    lines: list[str] = []

    for i, text in enumerate(txts):
        text = str(text).strip()
        if not text:
            continue

        try:
            confidence = float(scores[i]) if i < len(scores) else 1.0
        except Exception:
            confidence = 1.0

        try:
            box = _box_to_list(boxes[i]) if i < len(boxes) else [[0, 0], [1, 0], [1, 1], [0, 1]]
        except Exception:
            box = [[0, 0], [1, 0], [1, 1], [0, 1]]

        items.append({
            "box": box,
            "text": text,
            "confidence": confidence,
        })
        lines.append(text)

    return {
        "text": "\n".join(lines),
        "items": items,
        "elapsed": float(getattr(result, "elapse", 0.0) or 0.0),
    }
