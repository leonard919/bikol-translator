# Bikol Translator: Phase 3 (API + Web App)

Translates between **Virac (Southern Catanduanes) Bikol**, **English** and **Tagalog** using
`facebook/nllb-200-distilled-600M` fine-tuned with LoRA (Phase 2). A FastAPI service wraps the model and
serves a Bootstrap 5 web page.

## Project layout

```
main.py            FastAPI routes, input validation, SQLite feedback log
translator.py      Loads base model + LoRA adapter, merges them, translates, scores confidence
static/index.html  Side-by-side translation page (Bootstrap 5)
adapter/           Phase 2 output: adapter_model.safetensors, adapter_config.json, lang_config.json
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 (web app) or http://localhost:8000/docs (interactive API docs).
The first start downloads the base model (about 2.5 GB) and takes a minute to load.
A GPU is recommended: on CPU, expect latency above the 300 ms target.

| Environment variable | Default | Meaning |
|---|---|---|
| `ADAPTER_DIR` | `./adapter` | Folder with the three Phase 2 adapter files |
| `FEEDBACK_DB` | `./feedback.db` | SQLite file for "Report Inaccurate Translation" |
| `NUM_BEAMS` | `2` | Beam width (minimum 2). Lower = faster, higher = slightly better quality |

## API

### `POST /api/v1/translate`

```json
{ "source_text": "Anoha na? Hain ka maduman?", "source_lang": "bcl_South", "target_lang": "eng_Latn" }
```

```json
{ "status": "success", "translated_text": "...", "confidence_score": 0.89, "inference_latency_ms": 142 }
```

Language codes: `bcl_South` (Virac Bikol), `eng_Latn` (English), `tgl_Latn` (Tagalog).
Errors return `{"status": "error", "message": "..."}` with HTTP 400 (bad language or empty text) or 422 (invalid body).

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/languages` | Languages for the dropdowns |
| `GET /api/v1/health` | Device and beam setting |
| `POST /api/v1/feedback` | Log an inaccurate translation (optionally with the correct one) |
| `GET /api/v1/feedback?limit=50` | Read the logged reports (newest first), for retraining |

## Notes

- **Language tag:** NLLB-200 has no Bikol token, so Virac Bikol reuses the Cebuano tag (`ceb_Latn`) internally.
  The adapter was trained with this mapping (see `adapter/lang_config.json`); the API codes stay `bcl_South`.
- **Trained directions:** English <-> Bikol and Tagalog <-> Bikol. English <-> Tagalog was not fine-tuned and
  relies on the base model.
- **Confidence score:** geometric-mean token probability of the best beam (0-1), averaged over sentences.
  It is a heuristic signal, not a calibrated probability.
- **Long input:** the model was trained on single sentences, so text is split at `. ! ?` and translated
  sentence by sentence (up to 6 sentences, 600 characters).
- **peft version:** the adapter was saved with peft 0.22; older peft versions may fail to read `adapter_config.json`.
