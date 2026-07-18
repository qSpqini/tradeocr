# TradeVision Render PP-OCRv5 Server

API для удалённого OCR игрового интерфейса.

## Render

Создайте GitHub-репозиторий и загрузите в корень:

- `main.py`
- `requirements.txt`
- `.python-version`
- `render.yaml`

В Render создайте **Web Service** из этого репозитория.

Если создаёте вручную:

- Runtime: `Python 3`
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Переменные окружения:

- `OCR_API_KEY` — длинный случайный секрет
- `OCR_LANG=ru`
- `OCR_VERSION=PP-OCRv5`
- `OCR_DEVICE=cpu`
- `OCR_CPU_THREADS=2`
- `PYTHON_VERSION=3.11.11`

После запуска:

- `GET /health`
- `POST /warmup`
- `POST /ocr`
- `GET /docs`

### Проверка

```bash
curl https://YOUR-SERVICE.onrender.com/health
```

```bash
curl -X POST https://YOUR-SERVICE.onrender.com/warmup   -H "Authorization: Bearer YOUR_SECRET"
```

```bash
curl -X POST https://YOUR-SERVICE.onrender.com/ocr   -H "Authorization: Bearer YOUR_SECRET"   -F "image=@crop.png"
```

Ответ `/ocr`:

```json
{
  "ok": true,
  "text": "Протоартефакт x10",
  "items": [
    {
      "box": [[10, 20], [200, 20], [200, 50], [10, 50]],
      "text": "Протоартефакт x10",
      "confidence": 0.97
    }
  ]
}
```

При первом `/warmup` или `/ocr` PaddleOCR может скачивать модели. На бесплатном CPU запуск и OCR могут быть медленными.


## Build fix
The service is pinned to Python 3.12.11 and PaddlePaddle 3.3.1.
This avoids Render's current Python 3.14 default, for which PaddlePaddle wheels are not available.


## 1.0.1 — oneDNN/PIR crash fix
- `enable_mkldnn=False` to bypass the CPU oneDNN path that triggers
  `ConvertPirAttribute2RuntimeAttribute ... ArrayAttribute<DoubleAttribute>`.
- Pinned `paddlepaddle==3.2.2` and `paddleocr==3.3.0`.
- After updating Render, use **Clear build cache & deploy**.


## 1.0.2 — exact compatibility pin
- Exact pins: `paddlepaddle==3.2.0`, `paddleocr==3.3.3`.
- `/health` now reports the actually installed PaddlePaddle/PaddleOCR versions.
- Runtime logs print package versions before OCR initialization.
- `enable_mkldnn=False` remains enabled.

Deploy with **Clear build cache & deploy**. After deploy, verify `/health` reports exactly:
`paddlepaddle_version: 3.2.0` and `paddleocr_version: 3.3.3`.
