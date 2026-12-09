# Cifaker / ProofLens — REST API Contract (`v1`)

Base URL (local development): `http://127.0.0.1:8000`

## Error Response Schema

All structured application errors return JSON without internal filesystem paths or stack traces:

```json
{
  "error_code": "MISSING_CHECKPOINT",
  "message": "Checkpoint artifact not installed locally.",
  "details": {}
}
```

| HTTP Status | `error_code` | Meaning |
|---|---|---|
| `400` | `CORRUPT_IMAGE` | Empty, truncated, or unreadable image payload |
| `404` | `UNKNOWN_MODEL` / `NOT_FOUND` | Unregistered `model_id` or missing saved `analysis_id` |
| `413` | `IMAGE_TOO_LARGE` | Exceeds byte size, dimension, or decompression-bomb pixel limit |
| `415` | `UNSUPPORTED_IMAGE` | Decoded image format outside `{JPEG, PNG, WEBP, BMP, TIFF}` |
| `422` | `INVALID_PARAMETER` | Invalid threshold or robustness parameter |
| `500` | `INFERENCE_FAILURE` / `STORAGE_FAILURE` | Execution or SQLite transaction failure |
| `503` | `MISSING_CHECKPOINT` / `INVALID_CHECKPOINT` / `MODEL_INIT_FAILURE` | Model artifact missing, checksum mismatch, or initialization error |

---

## Endpoints

### `GET /health`
Returns service health, active compute device (`cpu` or `cuda`), `demo_mode` flag, database connectivity, registered/available model counts, and currently cached model IDs.

### `GET /api/v1/models` and `GET /api/v1/models/{model_id}`
Lists all registered models (or fetches one by `model_id`) with architecture, experiment ID, seed, checkpoint epoch, SHA-256, verified preprocessing spec, default threshold, calibration flag, and real disk `availability` (`available`, `not_installed`, `invalid_artifact`, `unavailable`).

### `POST /api/v1/predict` (`multipart/form-data`)
- **`image`** *(file, required)*: Original unmodified image bytes.
- **`model_id`** *(string, required)*: Registered model ID (e.g., `resnet50-b00-seed42`).
- **`threshold`** *(float, optional)*: Custom operating threshold in `[0.0, 1.0]`.

Returns `analysis_id`, `persisted`, `is_demo`, `model` provenance, `prediction` (`label`, `display_label`, `raw_logit`, `ai_score`, `real_score`, `threshold`, `threshold_is_custom`, `calibrated`), `image` metadata (with SHA-256 of original bytes), `execution` timings (`model_load_time_ms`, `preprocess_time_ms`, `inference_time_ms`, `total_time_ms`, `cache_hit`), and scientific `disclaimer`.

### `POST /api/v1/compare` (`multipart/form-data`)
- **`image`** *(file, required)*: Original image bytes.
- **`model_ids`** *(string, optional)*: Comma-separated model IDs (defaults to one primary entry per architecture).
- **`threshold`** *(float, optional)*: Shared threshold override.

Runs each available model against the same original image and returns per-model status (`completed`, `unavailable`, `failed`) plus an observational `agreement` summary (explicitly noting agreement does not imply correctness and uncalibrated scores are not averaged).

### `POST /api/v1/robustness` (`multipart/form-data`)
- **`image`** *(file, required)*: Original image bytes.
- **`model_id`** *(string, required)*: Registered model ID.
- **`presets`** *(string, optional)*: Comma-separated M2 presets (`jpeg_q95,jpeg_q75,jpeg_q50,res_075,res_050,res_025`).
- **`jpeg_quality`** *(int, optional)*: `95`, `75`, or `50` (Pillow `subsampling=0, optimize=False, progressive=False`).
- **`resolution_scale`** *(float, optional)*: `0.75`, `0.50`, or `0.25` (`BILINEAR`, Python `round()`). Combining both parameters produces an explicitly tagged `is_experimental: true` `Resolution -> JPEG` condition.
- **`threshold`** *(float, optional)*: Operating threshold override.
- **`include_previews`** *(bool, default `true`)*: Return base64 PNG preview data URLs for transformed copies.

### `GET /api/v1/analyses`, `GET /api/v1/analyses/{analysis_id}`, `DELETE /api/v1/analyses/{analysis_id}`
Retrieves paginated saved real-model analyses (metadata and provenance only; opt-in demo outputs are excluded and never persisted), fetches full prediction/transformation details, or permanently deletes an analysis session with cascading child deletion.

### `GET /api/v1/research/overview` and `GET /api/v1/research/benchmarks`
Returns verified dataset protocol metadata (`genimage-120k-v1`), ResNet50 B00 multi-seed Dev metrics (Seeds 42/123/2026), M2 intervention sensitivity and metadata predictability tables, explicit `LOCKED` status for `seen_test`/`unseen_test`, and `UNAVAILABLE` status for untrained architectures.
