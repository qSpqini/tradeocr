from __future__ import annotations

import hmac
import os
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from ocr_engine import MODEL_ROOT, build_engine, get_engine_error, is_loaded, recognize

APP_VERSION = "2.0.0"
OCR_API_KEY = os.getenv("OCR_API_KEY", "").strip()
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(6 * 1024 * 1024)))

app = FastAPI(
    title="TradeVision RapidOCR ONNX API",
    version=APP_VERSION,
    docs_url="/docs",
)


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


@app.get("/")
def root():
    return {
        "service": "TradeVision RapidOCR ONNX API",
        "version": APP_VERSION,
        "backend": "RapidOCR + ONNX Runtime",
        "ocr": "PP-OCRv5 mobile detector + East Slavic mobile recognizer",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    rapidocr_version = None
    ort_version = None
    try:
        import rapidocr
        rapidocr_version = getattr(rapidocr, "__version__", None)
    except Exception:
        pass
    try:
        import onnxruntime
        ort_version = getattr(onnxruntime, "__version__", None)
    except Exception:
        pass

    return {
        "ok": True,
        "version": APP_VERSION,
        "backend": "onnxruntime",
        "rapidocr_version": rapidocr_version,
        "onnxruntime_version": ort_version,
        "model_loaded": is_loaded(),
        "model_error": get_engine_error(),
        "model_root": str(MODEL_ROOT),
        "recognition_language": os.getenv("OCR_REC_LANG", "eslav"),
    }


@app.post("/warmup", dependencies=[Depends(authorize)])
def warmup():
    try:
        build_engine()
        return {"ok": True, "model_loaded": True}
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"OCR initialization failed: {type(exc).__name__}: {exc}",
        ) from exc


@app.post("/ocr", dependencies=[Depends(authorize)])
async def ocr(image: UploadFile = File(...)):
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

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = tmp.name
            tmp.write(data)

        with Image.open(temp_path) as img:
            img.verify()

        try:
            result = recognize(temp_path)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"OCR failed: {type(exc).__name__}: {exc}",
            ) from exc

        return JSONResponse({
            "ok": True,
            "text": result["text"],
            "items": result["items"],
            "elapsed": result["elapsed"],
        })
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass
