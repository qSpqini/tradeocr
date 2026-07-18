# TradeVision RapidOCR + ONNX Runtime Server

Версия сервера без PaddlePaddle.

Используется:

- RapidOCR
- ONNX Runtime CPU
- PP-OCRv5 mobile detection
- PP-OCRv5 East Slavic (`eslav`) mobile recognition
- без text direction classifier для снижения RAM/CPU

API совместим с Trade Vision Bot Remote OCR:

- `GET /health`
- `POST /warmup`
- `POST /ocr`
- `GET /docs`

## Render

Замените старые файлы сервера файлами этого проекта.

Build Command:

```text
pip install -r requirements.txt && python warm_models.py
```

Start Command:

```text
uvicorn main:app --host 0.0.0.0 --port $PORT
```

Environment:

```text
PYTHON_VERSION=3.12.11
OCR_API_KEY=ВАШ_СЕКРЕТ
OCR_REC_LANG=eslav
OCR_TEXT_SCORE=0.35
OCR_LOG_LEVEL=info
```

После замены сделайте:

```text
Manual Deploy -> Clear build cache & deploy
```

Модели подготавливаются уже на этапе build через `warm_models.py`, чтобы runtime не пытался скачивать их при первом игровом OCR.

После деплоя:

1. `/health`
2. `/warmup`
3. тест `/ocr`
4. запуск бота

Текущий бот 2.8.3 менять не требуется: формат `/ocr` сохранён.


## 2.0.1 — RapidOCR Enum API fix
RapidOCR 3.x требует enum-значения при передаче параметров программно.
Исправлено:
- `EngineType.ONNXRUNTIME`
- `LangDet.CH`
- `LangRec.ESLAV` / `LangRec.CYRILLIC`
- `ModelType.MOBILE`
- `OCRVersion.PPOCRV5`

Также RapidOCR обновлён до `3.8.4`.
После загрузки файлов используйте **Clear build cache & deploy**.
