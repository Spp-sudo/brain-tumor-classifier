# Brain Tumor MRI Classifier

A complete, runnable web demo that classifies brain MRI images into four
classes using two already-trained models:

- a small **custom CNN** trained from scratch in PyTorch, and
- a **fine-tuned SigLIP** image classifier from Hugging Face Transformers.

The app loads both models once at startup, serves a plain HTML/CSS/JS interface,
and exposes a small JSON API for single-model or side-by-side predictions.

> **For educational/demo purposes only. Not a medical device and not for diagnosis.
> Consult a qualified clinician.**

---

## Overview

| Feature | Details |
| --- | --- |
| Classes | Glioma, Meningioma, No Tumor, Pituitary (fixed order) |
| Models | Custom CNN (`cnn`) and SigLIP fine-tune (`siglip`) |
| Inference | PyTorch, `model.eval()` + `torch.inference_mode()` |
| Device | `cuda` when available, otherwise `cpu` (automatic) |
| Uploads | JPG, JPEG, PNG, BMP, WebP; 10 MB default limit; processed in memory |
| Web UI | Drag-and-drop, preview, model selector, probability bars, agreement check, dark mode |
| Backend | FastAPI + Uvicorn + Jinja2 |
| API docs | Interactive docs at `/docs` when the server is running |

The CNN and SigLIP preprocessing pipelines are intentionally kept separate:

- **CNN:** grayscale, 160 × 160, `Normalize([0.5], [0.5])`.
- **SigLIP:** RGB, 224 × 224, checkpoint's `AutoImageProcessor` with mean/std 0.5.

The CNN model code in `app/ml/cnn_model.py` is copied from the training code so
inference matches training exactly. Nothing was retrained for this app.

---

## Project structure

```text
brain-tumor-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes                # Git LFS rules for model weights
├── run.py                         # python run.py -> uvicorn
├── config.py                      # paths, device, upload limits, env overrides
├── models/
│   ├── cnn/
│   │   ├── cnn_model.pt           # custom CNN state_dict
│   │   └── labels.json            # ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
│   └── siglip/
│       ├── model.safetensors      # fine-tuned SigLIP weights
│       ├── config.json
│       └── preprocessor_config.json
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI app factory + lifespan model loading
│   ├── schemas.py                 # Pydantic response models
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py              # web UI + API routes
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── cnn_model.py           # unchanged training-time model definition
│   │   ├── cnn_predictor.py
│   │   ├── siglip_predictor.py
│   │   └── registry.py            # loads both models, tolerates one failure
│   └── utils/
│       ├── __init__.py
│       └── images.py              # upload validation + in-memory decoding
├── static/
│   ├── css/style.css
│   └── js/app.js
├── templates/
│   └── index.html
├── tests/
│   ├── conftest.py                # synthetic-image fixtures + TestClient
│   ├── test_api.py
│   ├── test_predictors.py
│   └── sample_images/             # placeholder for optional local samples
└── scripts/
    └── check_models.py            # CLI smoke test for both models
```

Model weight files are tracked with **Git LFS** (see `.gitattributes`), because
GitHub rejects normal Git files over 100 MB and the SigLIP checkpoint is about
371 MB. Install Git LFS before cloning so the weights download correctly:

```bash
git lfs install
git clone <repository-url>
cd brain-tumor-classifier
git lfs pull
```

If you publish a fork, keep the `.gitattributes` file so the weights stay in
LFS.

---

## Model details and metrics

Both models output the same four labels in the same order:

```text
0 = Glioma
1 = Meningioma
2 = No Tumor
3 = Pituitary
```

### Custom CNN

- Architecture: 5 double-conv blocks (32 → 64 → 128 → 256 → 256), batch norm,
  ReLU, max pooling, global average pool, dropout 0.4, linear head.
- Parameters: **2,354,340**
- Input: grayscale **160 × 160**, normalized with mean/std 0.5.
- Training: 30 epochs, AdamW, OneCycleLR, label smoothing 0.1, random crops,
  flips, rotation, color jitter.
- Training data: 5,040 train images, 560 internal validation images.
- Independent test set: 1,600 images.

CNN test results (from `Trainer/report/classification_report.txt`):

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Glioma | 0.9939 | 0.8200 | 0.8986 | 400 |
| Meningioma | 0.8831 | 0.9825 | 0.9302 | 400 |
| No Tumor | 0.9412 | 1.0000 | 0.9697 | 400 |
| Pituitary | 0.9850 | 0.9850 | 0.9850 | 400 |
| **Overall accuracy** | | | **0.9469** | **1,600** |

Macro F1 is **0.9459**. As shown above, the CNN has noticeably lower recall on
Glioma (~82%), so Glioma cases may be misclassified as Meningioma. The web UI
shows a reminder about this limitation.

### SigLIP fine-tune

- Architecture: `SiglipForImageClassification`, 12-layer SigLIP vision encoder.
- Input: RGB **224 × 224**, checkpoint `AutoImageProcessor`, mean/std 0.5.
- Weights: `models/siglip/model.safetensors`, about 371 MB.
- Labels: same four classes, same index order (`id2label` 0–3).

The checkpoint did not include a held-out evaluation report, so no SigLIP
accuracy number is claimed here. This app only loads and serves the provided
weights; it does not retrain or re-evaluate them.

---

## Setup

Requires **Python 3.10+**. The project was installed and verified with Python
3.14, PyTorch 2.15, Transformers 5.25, and FastAPI 0.165 on a machine with CUDA.

```bash
cd brain-tumor-classifier

python3 -m venv .venv
source .venv/bin/activate

# Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` contains minimum versions (`>=`), not hard pins. The default
PyPI PyTorch wheel is used. For a CPU-only install or a specific CUDA version,
install PyTorch from <https://pytorch.org/get-started/locally/> first if needed;
the app automatically falls back to CPU.

### Environment overrides

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `8000` | HTTP port |
| `MAX_UPLOAD_MB` | `10` | Maximum upload size in MB |
| `CORS_ORIGINS` | empty (disabled) | Comma-separated allowed origins |

Example:

```bash
HOST=0.0.0.0 PORT=9000 MAX_UPLOAD_MB=5 python run.py
```

---

## Run the app

From the project root:

```bash
python run.py
```

Then open <http://127.0.0.1:8000>.

The startup log reports the selected device and which models loaded. If one model
fails to load, the app starts in degraded mode and `/api/health` reports the
error; requests for the failed model return HTTP 503.

### Smoke-test both models without the server

```bash
python scripts/check_models.py
```

This loads both models, runs one synthetic grayscale image, and prints labels,
probabilities, and inference timings.

---

## API

Base URL: `http://127.0.0.1:8000`

### `GET /api/health`

```bash
curl -s http://127.0.0.1:8000/api/health | python -m json.tool
```

```json
{
  "status": "ok",
  "device": "cuda",
  "models_loaded": {"cnn": true, "siglip": true},
  "available_models": ["cnn", "siglip"],
  "errors": {}
}
```

### `GET /api/models`

```bash
curl -s http://127.0.0.1:8000/api/models | python -m json.tool
```

Returns each model's `name`, `display_name`, `input_size`, `labels`, and
`loaded` state.

### `POST /api/predict`

Multipart form fields:

- `file` — image upload (required)
- `model` — `cnn`, `siglip`, or `both` (default: `both`)

CNN only:

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@/path/to/mri.png" \
  -F "model=cnn" | python -m json.tool
```

SigLIP only:

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@/path/to/mri.png" \
  -F "model=siglip" | python -m json.tool
```

Both (default):

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@/path/to/mri.png" \
  -F "model=both" | python -m json.tool
```

Response shape:

```json
{
  "cnn": {
    "label": "Meningioma",
    "confidence": 0.931,
    "scores": {
      "Glioma": 0.0224,
      "Meningioma": 0.931,
      "No Tumor": 0.0281,
      "Pituitary": 0.0185
    },
    "inference_ms": 2.07
  },
  "siglip": {
    "label": "Meningioma",
    "confidence": 0.999,
    "scores": {
      "Glioma": 0.0001,
      "Meningioma": 0.999,
      "No Tumor": 0.0005,
      "Pituitary": 0.0004
    },
    "inference_ms": 20.79
  },
  "agreement": true,
  "note": null
}
```

When the models disagree, `agreement` is `false` and `note` explains the
disagreement. When only one model is requested, the other model field and
`agreement` are `null`.

### Errors

| Status | Meaning |
| --- | --- |
| `400` | Invalid image, corrupt file, unsupported extension/content type, empty file |
| `413` | Upload exceeds `MAX_UPLOAD_MB` |
| `422` | Bad or missing model name / malformed form |
| `503` | Requested model is not loaded |
| `500` | Unexpected inference failure |

---

## Tests

```bash
python -m pytest -q
```

The suite uses FastAPI's `TestClient` and loads the real models once. Synthetic
grayscale images are generated in fixtures (`tests/conftest.py`), so no real MRI
data is required. `tests/sample_images/` is available if you want to drop in
your own local samples.

Run the model smoke test as well:

```bash
python scripts/check_models.py
```

---

## Design notes

- Models load once in the FastAPI `lifespan` context, not per request.
- CNN weights are loaded with `map_location` so CPU-only machines work.
- The model registry catches load failures per model and lets the app start in
  degraded mode instead of crashing.
- Uploads are read in bounded chunks and decoded in memory. Nothing is written
  to permanent upload storage.
- CORS is disabled unless `CORS_ORIGINS` is set.
- The frontend has no build step and no external CDN dependencies.
- Results below 70% top confidence trigger a low-confidence warning.
- When "Both" is selected, the two predictions are shown side by side and
  disagreements are highlighted.

---

## Limitations

- This is a demo trained on one MRI dataset; performance on other scanners,
  populations, or acquisition protocols is unknown.
- The CNN has lower Glioma recall (~82%) than its overall accuracy suggests, so
  Glioma may be predicted as Meningioma.
- Softmax probabilities are not calibrated clinical risks.
- Model agreement does not guarantee a correct prediction.
- No Grad-CAM, external validation, or clinical evaluation is included.
- The test suite verifies plumbing and output validity, not diagnostic accuracy.

> **For educational/demo purposes only. Not a medical device and not for diagnosis.
> Consult a qualified clinician.**
