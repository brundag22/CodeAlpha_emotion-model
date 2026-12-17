# VoiceSense AI — local speech emotion recognition

VoiceSense AI is a fully local speech-emotion recognition project. It accepts WAV audio, extracts a deterministic 198-value acoustic feature vector, predicts one of six emotions, and exposes the result through a FastAPI service and a React dashboard.

The supported classes are `neutral`, `happy`, `sad`, `angry`, `fearful`, and `surprised`. Audio is decoded, converted to mono, resampled to 16 kHz, DC-corrected, silence-trimmed, peak-normalized, and padded to at least 0.5 seconds. Audio is not sent to a third-party service.

## Project layout

```text
backend/              FastAPI application
frontend/             React + Vite dashboard
data/raw/             Optional downloaded training corpus (ignored by Git)
data/samples/         Bundled WAV samples for the dashboard
ml/                   DSP, dataset loading, training, and committed artifacts
ml/artifacts/         Trained model, encoder, metrics, and feature statistics
tests/                Python unit and API tests
```

## Requirements

- Python 3.10 or newer
- Node.js 18 or newer and npm
- A modern browser

The checked-in artifacts let the API run immediately. A real RAVDESS or TESS corpus is optional; without one, training automatically creates a deterministic six-emotion synthetic demo corpus so the full pipeline remains runnable offline.

## Quick start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\\Scripts\\activate
python -m pip install -r ml/requirements.txt
python -m pip install -r backend/requirements.txt

cd frontend
npm install
cd ..
```

Start the API in one terminal:

```bash
source .venv/bin/activate
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the dashboard in a second terminal:

```bash
cd frontend
npm run dev
```

Open the Vite URL shown in the terminal, normally <http://localhost:5173>. The Vite development server proxies `/api` requests to `http://127.0.0.1:8000`.

## Train the model

Training is deterministic with seed 42 and performs the following steps:

1. Discover RAVDESS/TESS-style WAV files under `data/raw/`.
2. Fall back to a synthetic demo corpus when fewer than 20 labelled WAV files are available.
3. Split by speaker before augmentation to prevent speaker leakage.
4. Extract 198-dimensional acoustic features and two augmented variants per training clip.
5. Compare MLP, calibrated RBF SVM, Random Forest, and XGBoost models using grouped stratified cross-validation when possible.
6. Select the highest mean macro-F1 model and persist the artifacts used by the API.

Run:

```bash
source .venv/bin/activate
python ml/train.py
```

The command updates these files in `ml/artifacts/` and refreshes dashboard samples in `data/samples/`:

- `best_model.joblib` — selected fitted classifier pipeline
- `label_encoder.joblib` — class-to-index mapping
- `metrics.json` — cross-validation, held-out test, and split metrics
- `feature_stats.json` — corpus statistics used for explanation text

To use real data, download RAVDESS from <https://zenodo.org/record/1188976> or TESS from <https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess>, extract WAV files below `data/raw/`, and rerun training. The raw corpus is intentionally Git-ignored because of its size and licensing terms.

## API

With the backend running:

- `GET /api/health` — model readiness, classes, sample rate, and training mode
- `POST /api/predict` — score one WAV file using multipart field `file`
- `POST /api/batch-predict` — score multiple WAV files using repeated `files` fields
- `GET /api/metrics` — model comparison and held-out metrics
- `GET /api/samples` — list bundled demo clips
- `GET /api/samples/{filename}` — download a bundled demo clip

Example requests:

```bash
curl http://127.0.0.1:8000/api/health
curl -F "file=@data/samples/sample_happy.wav" http://127.0.0.1:8000/api/predict
curl -F "files=@data/samples/sample_happy.wav" \
     -F "files=@data/samples/sample_sad.wav" \
     http://127.0.0.1:8000/api/batch-predict
```

`/api/predict` returns the predicted emotion, normalized class probabilities, confidence percentage, duration, waveform envelope, 32×40 normalized Mel spectrogram, five acoustic metrics, and three corpus-relative explanation items. Uploads are limited to 15 MB and must be RIFF/WAVE files.

## Deploy frontend and backend together

GitHub Pages is suitable for the compiled React frontend only. It does not execute Python, FastAPI, or other server-side languages, so it cannot host the `/api/*` backend. Do not point the production frontend at a GitHub Pages URL unless the API is hosted separately.

This repository now includes a root [`Dockerfile`](./Dockerfile) that builds the frontend and runs FastAPI in one container. The backend serves `frontend/dist` from the same origin when that build is present, so the browser can use relative `/api/*` requests without CORS configuration. The optional [`render.yaml`](./render.yaml) configures the same container for Render, and the container also works on Railway, Fly.io, or any Docker-capable host.

To build and run it locally:

```bash
docker build -t voicesense-emotion-model .
docker run --rm -p 8000:8000 voicesense-emotion-model
```

Open <http://localhost:8000>. The API health check is at <http://localhost:8000/api/health>. For Render, create a new Blueprint from this repository; Render will read `render.yaml`, build the root Dockerfile, and use `/api/health` as the health check.

## Testing and production build

Run the Python suite:

```bash
source .venv/bin/activate
python -m pytest -q
```

Build the frontend:

```bash
cd frontend
npm run build
```

For a split production deployment, serve the generated `frontend/dist` directory from a static server and run Uvicorn behind a reverse proxy. For the combined deployment described above, use the root Dockerfile instead. Restrict CORS and bind addresses to your deployment environment rather than exposing the development defaults publicly.

## Important limitations

This project is a research/demo application, not a clinical or employment decision system. Emotion labels are probabilistic and depend on the training corpus, speaker, language, recording conditions, and performance style. The synthetic fallback is useful for demonstrating the pipeline but should not be treated as a substitute for evaluation on representative real speech. The model only accepts WAV audio; other formats must be converted before upload.

## License and data

No external training corpus is bundled. Check the license and usage terms of any corpus downloaded into `data/raw/` before redistribution or commercial use. The repository's application code and committed demo artifacts should be reviewed under the repository owner's chosen license before publication.
