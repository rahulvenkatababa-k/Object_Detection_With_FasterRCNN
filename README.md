# Gun Detection with Faster R-CNN — End-to-End MLOps

[![CI](https://github.com/rahulvenkatababa-k/Object_Detection_With_FasterRCNN/actions/workflows/ci.yml/badge.svg)](https://github.com/rahulvenkatababa-k/Object_Detection_With_FasterRCNN/actions/workflows/ci.yml)
[![Images](https://github.com/rahulvenkatababa-k/Object_Detection_With_FasterRCNN/actions/workflows/images.yml/badge.svg)](https://github.com/rahulvenkatababa-k/Object_Detection_With_FasterRCNN/actions/workflows/images.yml)

A gun detector (torchvision Faster R-CNN) taken from a course notebook to a production-style system:
versioned data and pipeline, experiment tracking and a model registry with a promotion gate, a
containerised API and UI on Kubernetes, CI/CD with security scanning, full observability, and a
**drift → retrain → promote** loop that was exercised end to end on real data.

---

## The headline: drift caught a blind spot, retraining fixed it

| Step | What happened |
|---|---|
| **Detect** | Night-time traffic pushed the drift share to **0.67** (brightness, contrast, sharpness, detection count and scores all drifted). `GunModelDriftDetected` went to pending/firing. |
| **Diagnose** | The champion (v1) returned **0 detections on 30 / 30** real night images. A synthetic *dark slice* of the test set (brightness ×0.35, blur σ=2) confirmed it: dark mAP@0.5 **0.079**, 63 / 66 images with no detection. |
| **Retrain** | Added randomised low-light augmentation (brightness 0.25–0.8, optional blur, p=0.4) — a range, so the model is not trained on the exact test recipe. |
| **Gate** | v4: dark mAP@0.5 **0.700** (+0.62), normal mAP@0.5 0.863 (−0.038). The automatic gate rejected it: the normal slice dropped more than the allowed 0.03. |
| **Decide** | Promoted **manually** with a recorded reason (audit tags in the registry). Trade-off: v4 misses fewer guns overall once more than ~7.7 % of traffic is dark. |
| **Verify** | Same 30 real night images on v4: **26 / 30** now have detections (mean 1.3 per image), up from 0 / 30. |

| Model | Test mAP@0.5 | Test recall | Dark mAP@0.5 | Dark recall | Dark images with no detection | Real night images with detections |
|---|---|---|---|---|---|---|
| v1 (old champion) | **0.901** | 0.882 | 0.079 | 0.047 | 63 / 66 | 0 / 30 |
| v4 (champion) | 0.863 | 0.824 | **0.700** | **0.741** | **2 / 66** | **26 / 30** |

> Caveat, stated honestly: the 30 night images are unlabelled, so "has a detection" is not the same as
> "correct detection". Labelling them as a real evaluation slice is the next step (see *Next steps*).

---

## Architecture

```mermaid
flowchart LR
    subgraph Build["Train & register"]
        D[(Data<br/>DVC remote)] --> P[DVC pipeline<br/>dvc repro]
        P --> T[Training]
        T --> E[Evaluation<br/>normal + dark slice]
        E --> G{Promotion gate}
        G -->|pass| R[(MLflow registry<br/>@champion)]
        G -->|fail| M[Manual promotion<br/>with reason]
        M --> R
        E --> REF[(Reference features<br/>per model version)]
    end

    subgraph CI["CI/CD (GitHub Actions)"]
        R --> X[Export champion]
        X --> I[Build api / ui / drift images]
        I --> S[Trivy gate + SARIF]
        S --> K[E2E test on kind<br/>real prediction]
        K --> GH[(GHCR)]
    end

    subgraph Cluster["Kubernetes (kind) — Helm chart"]
        GH --> API[API pods]
        GH --> UI[UI pod]
        GW[Gateway] --> UI --> API
        API -->|/metrics| PR[Prometheus]
        API -->|JSON logs| AL[Alloy] --> LK[Loki]
        PR --> GF[Grafana]
        LK --> GF
        PR --> AM[Alertmanager]
        CJ[Drift CronJobs<br/>2h + 24h] -->|prediction records| LK
        CJ -->|metrics| PG[Pushgateway] --> PR
        CJ -->|reports| R
    end

    AM -.->|drift alert| T
```

---

## Tech stack

| Area | Tools |
|---|---|
| Model | PyTorch, torchvision Faster R-CNN, Albumentations |
| Project & env | `uv` (dependency groups: `dev`, `train`, `ui`, `monitoring`), `src/` layout, `config/` + `params.yaml` |
| Data & pipeline | DVC (versioned data, `dvc.yaml` stages, `dvc.lock`, remote storage) |
| Tracking & registry | MLflow on DagsHub — runs, metrics, artifacts, registered models, `champion` alias |
| Serving | FastAPI (`/health`, `/ready`, `/metrics`, `/v1/predict`), Gradio UI, structured JSON logging with request IDs |
| Containers | Multi-stage Dockerfiles, `python:3.12-slim-trixie`, CPU torch, non-root user (uid 10001), pinned base digests |
| Orchestration | kind, Helm chart `deploy/helm/gun-detector`, Gateway API, probes, resource requests/limits |
| CI/CD | GitHub Actions — lint + tests (`ci.yml`); export → build → Trivy scan → kind E2E → push to GHCR (`images.yml`) |
| Metrics & alerts | kube-prometheus-stack (Prometheus, Alertmanager, Grafana), ServiceMonitor, PrometheusRule, dashboard as code |
| Logs | Loki (monolithic, filesystem), Grafana Alloy |
| Drift | Evidently 0.7, Pushgateway, Kubernetes CronJobs, MLflow experiment `gun-detector-drift` |
| Quality | pytest (531 tests: unit + integration), Ruff |

---

## What was built, phase by phase

### 1–2. Reproducible project and pipeline
- Rebuilt the course notebook as a package: `src/object_detection_with_fasterrcnn/` with components, pipeline stages, entities and a configuration manager.
- DVC pipeline from data ingestion through **training** and **evaluation**; parameters live in `params.yaml`, so `dvc repro` re-runs only what changed.
- MLflow tracking on DagsHub; each evaluation registers a model version and the gate decides whether it becomes `@champion`.

### 3. API, metrics, logging, UI
- FastAPI service: `/v1/predict` (multipart image → boxes, scores, count), `/health` (liveness), `/ready` (model loaded), `/metrics` (Prometheus).
- Request counters and latency histograms; JSON logs carrying a request ID end to end (UI → API).
- Gradio UI that calls the API and logs `Prediction received` / `Prediction failed` with the same request ID.

### 4. Containers and Kubernetes
- Separate API and UI images; the champion model is exported from the registry and baked into the API image.
- Helm chart with Deployments, Services, ConfigMap, probes (startup / readiness / liveness), security contexts, rolling updates (`maxUnavailable: 0`) and a Gateway route (`http://gun.localhost:8080`).
- `deploy/kind/values-kind.yaml` sizes it for a laptop (1 API replica, 500m CPU request); production defaults stay in `values.yaml`.

### 5. CI/CD
- `ci.yml`: lint and the test suite on every PR.
- `images.yml`: exports the current champion from MLflow (the only step that sees the DagsHub token), builds **api / ui / drift** images, fails on fixable HIGH/CRITICAL CVEs (Trivy, results also uploaded as SARIF), deploys the chart to a throwaway kind cluster and makes a real prediction, then pushes to GHCR from `main` only.
- Tags: `sha-<commit>` for every image, plus `model-v<N>-sha-<commit>` for the API so the image says which model it serves.

### 6. Observability
- **Metrics:** ServiceMonitor → Prometheus; Grafana dashboard provisioned from JSON in the chart (request rate by status, p95/avg latency, error ratio, detections per prediction, API pods up).
- **Alerts (PrometheusRule):** `GunApiDown`, `GunApiHighServerErrors`, `GunApiSlowPredictions`, `GunApiNoDetections`, plus drift alerts below. Expressions use `or vector(0)` where "no series" must mean zero.
- **Logs:** Alloy ships pod logs to Loki with low-cardinality labels only (namespace, app, pod, container, level); `request_id` is parsed at query time, so one request can be traced across UI and API.

### 7. Drift monitoring and retraining
- **Prediction records:** every prediction logs one structured record (image size, brightness, contrast, sharpness, score threshold, detection count, max/mean score) — one shared definition (`monitoring/features.py`) used by both the API and the reference builder.
- **Reference per champion:** evaluation builds the same features on the test set and stores them as an MLflow artifact; the registry version points to it (`reference_run_id`), so drift is always measured against *the model that is serving*.
- **Drift job:** reads records from Loki, drops duplicates and test traffic, needs ≥ 30 rows, runs Evidently per column, and calls it drift when **≥ 50 %** of columns drift (one column alone is too noisy given multiple testing). Pushes gauges to the Pushgateway and archives the HTML report in MLflow.
- **Two CronJobs:** fast (2 h window, every 30 min) and daily (24 h window). Alerts: `GunModelDriftDetected` and a per-window `GunDriftCheckStale` (catches a job that silently stopped running).
- **Slim drift image:** only the `monitoring` dependency group; a build-time check fails if torch, torchvision or cv2 can be imported.
- **Two-slice promotion rule:** promote if the normal slice improves by the margin without the dark slice dropping more than `max_regression`, **or** the dark slice improves by `dark_promotion_margin` without the normal slice dropping more than `max_regression`.
- **Manual promotion:** for decisions the rule cannot make. Requires a reason and records `promotion=manual`, reason, user, time and the previous champion. Rollback is the same command.

---

## Repository layout

```
config/                       # pipeline configuration
params.yaml                   # hyperparameters, augmentation, registry thresholds
dvc.yaml, dvc.lock            # pipeline definition and lock
src/object_detection_with_fasterrcnn/
  components/                 # training, evaluation, ...
  pipeline/                   # DVC stage entry points
  api/                        # FastAPI service
  ui/                         # Gradio app
  inference/                  # predictor
  monitoring/                 # features, reference, Loki client, drift, metrics, drift job
  tracking/                   # registry, promotion rules, export, manual promotion, reference backfill
  utils/                      # transforms, low-light augmentation, image utils
docker/                       # api / ui / drift Dockerfiles
deploy/helm/gun-detector/     # Helm chart (templates, dashboard JSON, values)
deploy/kind/, deploy/ci/      # environment-specific values
deploy/monitoring/            # values for kube-prometheus-stack, Loki, Alloy, Pushgateway
.github/workflows/            # ci.yml, images.yml
tests/unit, tests/integration # pytest suites
docs/PORT_FORWARDING.md       # how to reach every UI locally
```

---

## Quickstart

### Prerequisites
Python 3.12, [uv](https://docs.astral.sh/uv/), DVC, Docker, kind, kubectl, Helm. A `.env` with
`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (never committed).

### Tests
```bash
uv sync
uv run ruff check .
uv run pytest -q
```

### Pipeline
```bash
dvc pull          # data and cached outputs
dvc repro         # re-runs only stages whose inputs changed
```

### Deploy to kind
```bash
kind create cluster --name gun-detection

# images (local tags)
uv run python -m object_detection_with_fasterrcnn.tracking.export   # champion → build/model
docker build -f docker/api.Dockerfile   -t gun-detector-api:<tag> .
docker build -f docker/ui.Dockerfile    -t gun-detector-ui:<tag> .
docker build -f docker/drift.Dockerfile -t gun-drift-check:<tag> .
kind load docker-image gun-detector-api:<tag> gun-detector-ui:<tag> gun-drift-check:<tag> --name gun-detection

# monitoring stack (namespace: monitoring)
#   kube-prometheus-stack 94.6.0      release kps          -f deploy/monitoring/kps-values.yaml
#   loki 21.6.7 (monolithic)          release loki         -f deploy/monitoring/loki-values.yaml
#   alloy 1.16.1                      release alloy        -f deploy/monitoring/alloy-values.yaml
#   prometheus-pushgateway 3.11.2     release pushgateway  -f deploy/monitoring/pushgateway-values.yaml

# MLflow credentials for the drift job, created from a temporary file that is deleted right after
grep '^MLFLOW_TRACKING_' .env > mlflow.env
kubectl create namespace gun-detection
kubectl create secret generic mlflow-credentials -n gun-detection --from-env-file=mlflow.env
rm mlflow.env

# the app
helm upgrade --install gun-detector deploy/helm/gun-detector -n gun-detection \
  -f deploy/kind/values-kind.yaml
kubectl rollout status deployment/gun-detector-api -n gun-detection
```

UI: <http://gun.localhost:8080> · Prometheus, Grafana, Alertmanager, Loki, Pushgateway, API: see
[`docs/PORT_FORWARDING.md`](docs/PORT_FORWARDING.md).

### Predict
```bash
curl -H "X-Request-ID: demo-1" -F "file=@image.jpg" http://localhost:18080/v1/predict
```

### Registry operations
```bash
# promote (or roll back) by hand, with a reason that is stored on the version
uv run python -m object_detection_with_fasterrcnn.tracking.manual_promotion \
  --model-name gun-detector --version 4 --reason "dark recall 0.05 -> 0.74; real night 0/30 -> 26/30"

# build the drift reference for a champion registered before references existed
uv run python -m object_detection_with_fasterrcnn.tracking.backfill_reference
```

---

## Design decisions

- **The gate is a rule, not a judgement.** It compares two slices with explicit margins. When a trade-off falls outside the rule (v4), a human decides — but the decision, the reason and the previous champion are written to the registry, and rollback is the same operation.
- **Drift measures data, not accuracy.** There are no labels in production, so drift is computed on input features and prediction statistics against the serving model's reference. v4 still shows input drift on night traffic — correctly: the data *did* change; the model now copes with it.
- **One feature definition.** The API and the reference builder call the same `record_features`, so a change to the record cannot make reference and production silently disagree.
- **Low-cardinality labels.** Request IDs are never Loki labels; they are parsed at query time.
- **Missing series ≠ zero.** Alerts and panels use `or vector(0)` / `absent()` so a dead job shows as stale, not as "fine".
- **Small images, scanned.** The drift job ships without torch (enforced at build time); every image passes Trivy before it can be pushed.
- **Secrets stay out of git.** DagsHub credentials live in GitHub Secrets and a Kubernetes Secret; only the export step in CI can read them.
- **No external alert receiver — on purpose.** Alerts are visible in Alertmanager. In production: `critical` (API down) → pager/chat with a 1 h repeat; `warning` (drift) → daily digest; inhibit API symptom alerts while `GunApiDown` fires; webhook URL stored as a Secret.
- **Laptop vs production values.** Replicas and CPU requests are reduced only in `values-kind.yaml`; limits and production defaults are unchanged.

---

## Lessons learned

- A missing image in kind looks like a registry auth error (`pull access denied`) — Docker's image store and the kind node's store are separate.
- Evidently 0.7 needs `pandas < 3`; pinning it in the `train` group kept the lock solvable.
- `mlflow.set_experiment` sets `MLFLOW_EXPERIMENT_ID` in the environment, which leaked between tests until the fixture cleared it.
- MLflow returns model versions as `int` from the local SQLite store and `str` from the REST API — normalise at the boundary.
- On Windows, a crashed CUDA evaluation can keep GPU memory held by its still-running parent process tree.
- Retraining with the same recipe gave test mAP 0.901 vs 0.823 — run-to-run variance is large, which matters when setting `max_regression`.

---

## Next steps

- Label the 30 real night images and make them a real evaluation slice, replacing (or complementing) the synthetic one.
- Measure retraining variance across seeds and re-set the promotion margins from it.
- Train a stronger challenger (lower `low_light_p`, more epochs) that passes the gate without an override.
- Add an alert receiver with severity-based routing.
- `values.schema.json` for the chart; warm-up inference to remove the ~20 s cold start.
