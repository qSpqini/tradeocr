from __future__ import annotations

import hmac
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

APP_VERSION = "1.0.0"
OCR_API_KEY = os.getenv("OCR_API_KEY", "").strip()
OCR_LANG = os.getenv("OCR_LANG", "ru").strip() or "ru"
OCR_DEVICE = os.getenv("OCR_DEVICE", "cpu").strip() or "cpu"
OCR_VERSION = os.getenv("OCR_VERSION", "PP-OCRv5").strip() or "PP-OCRv5"
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(6 * 1024 * 1024)))
CPU_THREADS = int(os.getenv("OCR_CPU_THREADS", "2"))

app = FastAPI(
    title="TradeVision PP-OCRv5 API",
    version=APP_VERSION,
    docs_url="/docs",
)

_ocr = None
_ocr_error: str | None = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def authorize(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    if not OCR_API_KEY:
        return

    candidate = x_api_key or ""
    if authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    if not hmac.compare_digest(candidate, OCR_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


def get_ocr():
    global _ocr, _ocr_error
    if _ocr is not None:
        return _ocr

    with _model_lock:
        if _ocr is not None:
            return _ocr

        try:
            import paddle
            import paddleocr
            from paddleocr import PaddleOCR

            print(
                "Initializing OCR with "
                f"paddlepaddle={getattr(paddle, '__version__', '?')} "
                f"paddleocr={getattr(paddleocr, '__version__', '?')} "
                "enable_mkldnn=False",
                flush=True,
            )

            _ocr = PaddleOCR(
                lang=OCR_LANG,
                ocr_version=OCR_VERSION,
                device=OCR_DEVICE,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
                cpu_threads=CPU_THREADS,
            )
            _ocr_error = None
            return _ocr
        except Exception as exc:
            _ocr_error = f"{type(exc).__name__}: {exc}"
            raise


def to_python(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return value


def result_json(result: Any) -> dict[str, Any]:
    payload = getattr(result, "json", None)
    if callable(payload):
        payload = payload()

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {}

    if not isinstance(payload, dict):
        return {}

    nested = payload.get("res")
    if isinstance(nested, dict):
        return nested
    return payload


def box_to_quad(box: Any) -> list[list[int]]:
    box = to_python(box)
    if isinstance(box, list):
        if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            x1, y1, x2, y2 = box
            return [
                [int(x1), int(y1)],
                [int(x2), int(y1)],
                [int(x2), int(y2)],
                [int(x1), int(y2)],
            ]
        if len(box) >= 4 and all(isinstance(p, list) and len(p) >= 2 for p in box):
            return [[int(p[0]), int(p[1])] for p in box[:4]]
    return [[0, 0], [1, 0], [1, 1], [0, 1]]


def run_ocr(image_path: str) -> dict[str, Any]:
    ocr = get_ocr()

    with _inference_lock:
        output = ocr.predict(image_path)

        items: list[dict[str, Any]] = []
        all_text: list[str] = []

        for result in output:
            data = result_json(result)

            texts = to_python(data.get("rec_texts")) or []
            scores = to_python(data.get("rec_scores")) or []
            polys = to_python(data.get("rec_polys")) or []
            boxes = to_python(data.get("rec_boxes")) or []

            for index, text in enumerate(texts):
                text = str(text).strip()
                if not text:
                    continue

                score = 1.0
                if index < len(scores):
                    try:
                        score = float(scores[index])
                    except (TypeError, ValueError):
                        score = 1.0

                raw_box = None
                if index < len(polys):
                    raw_box = polys[index]
                elif index < len(boxes):
                    raw_box = boxes[index]

                quad = box_to_quad(raw_box)
                items.append(
                    {
                        "box": quad,
                        "text": text,
                        "confidence": score,
                    }
                )
                all_text.append(text)

        return {
            "text": "\n".join(all_text),
            "items": items,
        }


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "TradeVision PP-OCRv5 API",
        "version": APP_VERSION,
        "health": "/health",
        "ocr": "POST /ocr",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    paddle_version = None
    paddleocr_version = None
    try:
        import paddle
        paddle_version = getattr(paddle, "__version__", None)
    except Exception:
        pass
    try:
        import paddleocr
        paddleocr_version = getattr(paddleocr, "__version__", None)
    except Exception:
        pass

    return {
        "ok": True,
        "version": "1.0.2",
        "model": OCR_VERSION,
        "lang": OCR_LANG,
        "device": OCR_DEVICE,
        "model_loaded": _ocr is not None,
        "model_error": _ocr_error,
        "paddlepaddle_version": paddle_version,
        "paddleocr_version": paddleocr_version,
        "mkldnn_enabled": False,
    }


@app.post("/warmup", dependencies=[Depends(authorize)])
def warmup() -> dict[str, Any]:
    try:
        get_ocr()
        return {"ok": True, "model_loaded": True}
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"OCR initialization failed: {type(exc).__name__}: {exc}",
        ) from exc


@app.post("/ocr", dependencies=[Depends(authorize)])
async def ocr(image: UploadFile = File(...)) -> JSONResponse:
    content_type = (image.content_type or "").lower()
    if content_type and not content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only images are supported")

    data = await image.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty image")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large")

    suffix = Path(image.filename or "image.png").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        suffix = ".png"

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = tmp.name

        with Image.open(temp_path) as img:
            img.verify()

        try:
            result = run_ocr(temp_path)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"OCR failed: {type(exc).__name__}: {exc}",
            ) from exc

        return JSONResponse(
            {
                "ok": True,
                "text": result["text"],
                "items": result["items"],
            }
        )
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass
