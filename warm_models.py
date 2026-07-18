from ocr_engine import MODEL_ROOT, build_engine

print(f"Preparing RapidOCR models in: {MODEL_ROOT}")
engine = build_engine()
print("RapidOCR ONNX models are ready.")
