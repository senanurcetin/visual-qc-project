# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/). Release tags are not created automatically; `0.2.0` below is the state of `main` on 2026-09-29.

## [Unreleased]

### Added
- `cnn/benchmark_inference.py`: benchmarks the released ResNet-18 ONNX model on ONNX Runtime CPU, CUDA, TensorRT FP32 and TensorRT FP16, and checks top-1 agreement and logit difference against the CPU reference on every image. On an RTX 3060 Laptop GPU, TensorRT FP16 gave 3.3 ms p50 latency at batch 1 (CPU: 47.8 ms) and 1684 img/s at batch 32, with the same top-1 class as CPU on all 1800 NEU-CLS images. The results are in `docs/data/tensorrt-benchmark/benchmark.json`. Tests cover preprocessing parity and a CPU-only end-to-end run, and check that the README table matches the JSON.

### Documentation
- Corrected the `/rag` page, which still said every answer was generated locally. The published answers come from a hosted Nemotron model on NVIDIA NIM; the copy now follows the `provider` field of the selected generator.
- Corrected the review-queue description in the README, the case page and the review-queue chart: samples are ranked by top class probability (lowest first), not by prediction entropy. The published figures were always computed this way and do not change.
- Retired the obsolete 14 October release-acceptance checklist after its release gates were completed. The README, dated change history, tests and CI runs remain the source of current evidence.
- Removed legacy hiring-summary references from the research-metric documentation policy.


### Changed
- CI and the Docker image now run on Python 3.12, the version Vercel actually serves (`.python-version`); CI used 3.11 before, so the tests were not exercising the production interpreter. README badge updated.
- Dependabot no longer touches the `torch` / `torchvision` floors in `requirements-dl.txt` / `requirements-rag.txt`: they are loose on purpose so a machine's CUDA build is not replaced by pip.
- Dependabot runs monthly with grouped minor/patch updates, and skips `numpy` minor/major releases: `opencv-python-headless` 4.12 requires `numpy<2.3`.
- Dev tooling: `ruff` 0.9.10 -> 0.16.9 (requirements and pre-commit hook kept in step; the codebase lints clean).

## [0.2.0] - 2026-09-29

### Added
- Background reading for rejected units: the review queue's `i` button shows passages from the steel-QC knowledge base for the predicted defect (`/api/defect-knowledge`, TF-IDF over the published passage previews; encyclopaedic Wikipedia background, not plant procedures).
- Guard test for OpenCV: fails with an explanation if a release without `cv2.HOGDescriptor` (OpenCV 5.0) is installed.
- `analysis/update_docs_from_dl.py`: writes the real-data CNN table (with bootstrap intervals, ECE and a Random-Forest-vs-CNN verdict) into the README's marked block; refuses smoke-test summaries. `tests/test_docs_consistency.py` fails if the block drifts from `docs/data/neu-cls-dl/summary.json`.
- `run_dl_case_study.py --preflight`: checks GPU, disk, dataset layout / reachability, pretrained weights and output paths before a long run; exits 1 when the run cannot work.
- Abuse limits on the public write endpoints: per-visitor and total row quotas with retention pruning for review decisions (429 / 503), and per-client rate limits on `/api/review` and `/api/classify` (`Retry-After`). Client identity ignores spoofable forwarding headers.
- Operator review queue in the HMI: confirm or correct the predicted defect of rejected units; decisions persist per visitor (Postgres via `DATABASE_URL`, SQLite fallback) with versioned migrations.
- `/api/admin/corrections.csv` (quality-engineer export, `REVIEW_ADMIN_TOKEN` bearer token) and `/api/review/export.csv`.
- `/spc`: p-chart of the reject rate per batch with 3-sigma control limits.
- `POST /api/classify`: ONNX Runtime serving of the exported CNN (503 with a reason when unavailable).
- `analysis/run_dl_case_study.py`: ResNet18 / EfficientNet-B0 on the Random Forest's exact holdout, temperature scaling, ECE, bootstrap intervals, K-fold CV, Grad-CAM, ONNX export and a synthetic `--smoke-test`.
- `FrameSource` abstraction (simulator or looped video via `FRAME_SOURCE`) and `analysis/bench_frames.py` latency report.
- Dockerfile, `docker-compose.yml` (app + Postgres), `.env.example`.
- Tooling: ruff, mypy, coverage floor, pre-commit, Dependabot; CI runs a Postgres service and a CPU-torch smoke job.
- `docs/roadmap.md`; `tests/test_docs_consistency.py` keeps README research metrics in sync with `docs/data/`.

### Changed
- `main.py` split into `hmi_page`, `camera`, `report`, `line_session` modules (behaviour unchanged).
- `line_sim.snapshot`/`history` cache OK counts in blocks: a 7-day-old running line went from ~330 ms to ~0.4 ms per poll.

### Fixed
- Kept `opencv-python-headless` on 4.x and told Dependabot to skip its major releases: 5.0 removed `cv2.HOGDescriptor`, which the HOG features behind every Random Forest number need.
- Deploy failure caused by a `pyproject.toml` without a `[project]` table (tool config now lives in `ruff.toml` and `.coveragerc`).

[0.2.0]: https://github.com/senanurcetin/visual-qc-project/compare/29d37e8...main
