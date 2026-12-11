# Source Code Guide — Simple Explanation of the Whole Project

This guide maps the first-party code in this project so you can understand it and explain it to someone else. It describes **what each source file is for**, how the major pieces connect, and which commands start them.

## First: what does this project do?

The project has two related goals:

1. Explore Open Food Facts product and nutrition data with data analysis and dashboards.
2. Experiment with reading nutrition-label images using OCR (optical character recognition), extraction rules, and a pretrained BIO tagger.

A useful one-sentence introduction:

> “This project explores nutrition data and experiments with reading food-label images. It has dashboards for saved analysis, a general extraction package, and a separate image-processing pipeline called Part 2.”

**Important:** There are multiple workflows here. A dashboard that displays saved analysis is not the same thing as a script that runs OCR or a model. And the project does not train the Part 2 pretrained model.

## The folders at a glance

| Location | In simple terms |
|---|---|
| [app.py](app.py), [app_final.py](app_final.py), [app_html_viewer.py](app_html_viewer.py) | Three ways to view the project: the original interactive dashboard, a saved-data-only dashboard, and a saved HTML page viewer. |
| [src/nutrition_extraction/](src/nutrition_extraction/) | The general-purpose package: data acquisition, analysis, OCR, extraction, a generic LayoutLM training workflow, evaluation, and dashboard helpers. |
| [part2/](part2/) | A separate Open Food Facts image pipeline: bounded dataset loading, EasyOCR rules, and integration with an already-trained BIO model. |
| [scripts/](scripts/) | One-off analysis, data integration, full-cohort processing, dashboard export, and validation utilities. |
| [configs/](configs/) | YAML settings for the general-purpose package. |

## How the project flows

```mermaid
flowchart TD
    A[Open Food Facts export and saved analysis data] --> B[Original or final dashboard]
    A --> C[General package: acquire and EDA]
    C --> D[Optional annotation and group-aware splits]
    D --> E[Generic OCR and rule-based extraction]
    D --> F[Generic LayoutLM training and prediction]
    G[Hugging Face nutrition-image dataset] --> H[Part 2 bounded dataset loader]
    H --> I[Part 2 EasyOCR and nutrient rules]
    H --> J[Pretrained BIO model integration]
    I --> K[Structured output and evaluation]
    J --> K
    L[Saved artifacts] --> B
    L --> M[Offline dashboard exporter]
    N[Scripts] --> L
```

This diagram shows conceptual connections, not an instruction to run every step. Some scripts only read existing artifacts; some download data; some run expensive OCR/model work.

# 1. Dashboard entry points

These are the files you can start as Streamlit apps.

- [app.py](app.py) — The **original, broader dashboard**. It shows data exploration, linked-product information, readiness/impact analyses, and saved BIO results. Some processing actions are opt-in; opening the dashboard should not be confused with having run every analysis or model. It uses helper modules under `src/nutrition_extraction/`.
- [app_final.py](app_final.py) — The **final saved-data dashboard**. It displays the selected saved artifacts and offers dashboard navigation, tables, plots, and filters. It is designed to be cache-only: it does not run OCR, load a model, train, or fetch product images.
- [app_html_viewer.py](app_html_viewer.py) — A small wrapper that displays an existing saved HTML dashboard. It shows a file; it does not create new analysis.

## How to start the dashboards

Run these from the `nutrition_analysis` project directory:

```powershell
python -m streamlit run app.py --server.port 8501
python -m streamlit run app_final.py --server.port 8502
python -m streamlit run app_html_viewer.py
```

# 2. General-purpose package: `src/nutrition_extraction/`

This package has reusable steps for acquiring and analyzing product data, processing annotated images, running OCR, extracting fields, and training a **generic** LayoutLM model. In this guide, “generic” means it is a separate workflow from the Open Food Facts-specific pretrained model code in `part2/`.

## 2.1 Package and data preparation

- [src/nutrition_extraction/__init__.py](src/nutrition_extraction/__init__.py) — Marks this folder as a Python package and exposes its version. It is not a processing step.
- [acquire.py](src/nutrition_extraction/acquire.py) — Downloads a bounded Open Food Facts sample and records basic source information. `acquire_sample()` does the work; `main()` makes it a command-line program.
- [eda.py](src/nutrition_extraction/eda.py) — Reads a product-data export and calculates exploratory summaries such as missingness, coverage, nutrient statistics, and correlations. It writes analysis artifacts; it does not read label images to prove that a value appears in a picture.
- [annotation_scout.py](src/nutrition_extraction/annotation_scout.py) — Creates a ranked queue of images for a person to review. Ranking helps select examples; it is not a label or ground truth.
- [splitting.py](src/nutrition_extraction/splitting.py) — Reads labeled JSON Lines examples and creates repeatable train/validation/test groups. Product-group-aware splitting helps keep related examples from leaking between splits.

## 2.2 Image preparation, OCR, and rule-based extraction

- [preprocessing.py](src/nutrition_extraction/preprocessing.py) — Corrects image orientation, converts images to RGB, resizes them within limits, and normalizes OCR text/nutrient names.
- [ocr.py](src/nutrition_extraction/ocr.py) — Defines the shared OCR token/result interface and adapters for Tesseract, EasyOCR, and PaddleOCR. OCR engines are optional and loaded only when selected.
- [extraction.py](src/nutrition_extraction/extraction.py) — Implements a rule-based baseline. It looks for nutrient names, values, units, and likely relationships using text and approximate positions on the page.
- [schema.py](src/nutrition_extraction/schema.py) — Defines the expected structured-output shape, including `NutritionField` and `NutritionRecord`, and basic validation/serialization helpers. Think of it as the agreed format for extraction results.
- [ocr_predict.py](src/nutrition_extraction/ocr_predict.py) — Command-line flow for OCR followed by the rule-based extractor. It connects the selected OCR backend, preprocessing, extraction, and structured output.

## 2.3 Generic annotated-data and LayoutLM workflow

- [dataset.py](src/nutrition_extraction/dataset.py) — Reads image-grounded annotation manifests and prepares examples/batches for generic model training. Annotation words, boxes, and tags must correspond to one another.
- [model.py](src/nutrition_extraction/model.py) — Builds a generic LayoutLMv3 token-classification model, selects a compute device, and provides `train_model()`.
- [train.py](src/nutrition_extraction/train.py) — The generic training command. It reads YAML configuration, prepares datasets/loaders, creates the model, and starts the training loop. This is **not** `part2/train.py`.
- [inference.py](src/nutrition_extraction/inference.py) — Helpers for the generic model path: obtain OCR words, classify tokens, group BIO tags into spans, and assemble candidate rows.
- [predict.py](src/nutrition_extraction/predict.py) — Command-line prediction for the generic trained model. It loads configuration/checkpoint, runs the inference helpers, and writes predictions.
- [metrics.py](src/nutrition_extraction/metrics.py) — Reusable measurement functions for OCR text, entity spans, structured fields, and timing.
- [evaluation.py](src/nutrition_extraction/evaluation.py) — Another set of reusable evaluation helpers (OCR/entity/structured comparisons and latency). It is separate from the Part 2 evaluator.
- [evaluate.py](src/nutrition_extraction/evaluate.py) — Command-line evaluation for the generic model workflow. It loads a trained checkpoint and labeled examples, then calculates metrics.

## 2.4 Dashboard and saved-analysis helpers

These modules prepare or display data used by the dashboards. They are generally not model-training entry points.

- [dashboard_data.py](src/nutrition_extraction/dashboard_data.py) — Small dataframe helpers for filters, product/image joins, annotation rows, label summaries, and numeric modes.
- [linked_data.py](src/nutrition_extraction/linked_data.py) — Loads and checks saved linked Parquet tables and their provenance. It helps the app look up a product or preview related annotation data.
- [bio_visualization.py](src/nutrition_extraction/bio_visualization.py) — Safely reads saved BIO examples and their image boxes, then draws comparison overlays. It visualizes stored predictions; visualization itself is not model inference.
- [full_cohort_dashboard.py](src/nutrition_extraction/full_cohort_dashboard.py) — Renders saved progress, predictions, and failures from the full-cohort BIO run inside the original dashboard.
- [impact_dashboard.py](src/nutrition_extraction/impact_dashboard.py) — Displays saved analysis of how product metadata and existing prediction results relate. It reads cached analysis rather than starting inference.
- [readiness_dashboard.py](src/nutrition_extraction/readiness_dashboard.py) — Displays pre-inference checks on image/OCR/box/label readiness. It does not run OCR or model predictions.

## 2.5 Offline dashboard resources inside the package

- [demo_dashboard.html](src/nutrition_extraction/demo_dashboard.html) — HTML template/content used by the older offline demo dashboard export.
- [clean_dashboard_offline.html](src/nutrition_extraction/clean_dashboard_offline.html) — HTML shell/template for the clean offline dashboard experience.
- [bio_comparison_offline.js](src/nutrition_extraction/bio_comparison_offline.js) — Browser-side JavaScript for comparing/visualizing saved BIO data in an offline view. It runs in a browser, not in the Python OCR pipeline.

# 3. Open Food Facts-specific pipeline: `part2/`

Part 2 focuses on the Hugging Face nutrition-label dataset and the project's image processing experiments. It contains two different prediction approaches: a rule-based EasyOCR path and a pretrained BIO-tagging path.

## 3.1 Settings and data contracts

- [part2/__init__.py](part2/__init__.py) — Marks `part2` as a Python package and exposes its version.
- [part2/config.py](part2/config.py) — Holds settings for image preprocessing, dataset selection, and OCR. It validates choices such as split names, subset limits, batch size, and CPU-only operation.
- [part2/schemas.py](part2/schemas.py) — Defines the shapes of OCR detections, OCR results, nutrient values, and final extraction results. Its validation function checks the output structure before it is saved or used.
- [part2/dataset.py](part2/dataset.py) — Downloads bounded Hugging Face row metadata, checks tokens/boxes/tags, downloads images only when requested, maps numeric tag IDs to readable BIO labels, and creates padded PyTorch batches. For a detailed line-by-line explanation, see [the dataset walkthrough](part2/dataset_walkthrough.md).

## 3.2 Part 2 rule-based OCR flow

- [part2/preprocessing.py](part2/preprocessing.py) — Opens a product image, fixes orientation, converts to RGB, and can resize/adjust contrast/grayscale before OCR.
- [part2/ocr.py](part2/ocr.py) — Calls EasyOCR on CPU and stores/reuses cached results. If the reader or weights are unavailable, it reports an error instead of inventing OCR text.
- [part2/normalization.py](part2/normalization.py) — Parses number strings and units and standardizes values/basis such as per serving versus per 100 g. This makes later comparisons more consistent.
- [part2/entity_extraction.py](part2/entity_extraction.py) — Rule-based interpretation of OCR results. It tries to match nutrient names to nearby values/units and preserve uncertain or ambiguous candidates for review.
- [part2/inference.py](part2/inference.py) — Orchestrates the Part 2 rule path. For a single image, `run_image_inference()` calls OCR, extraction, and output validation. Its CLI also has a bounded dataset loader demonstration and bounded dataset-image processing.
- [part2/evaluation.py](part2/evaluation.py) — Contains OCR, structured-field, and aligned BIO evaluation helpers. Running its built-in demo uses illustrative fixtures to test metric code; those are not measured model performance results.

## 3.3 Part 2 pretrained BIO model and review

- [part2/layoutlm_bio.py](part2/layoutlm_bio.py) — Loads and runs the existing Open Food Facts LayoutLMv3 BIO checkpoint from local files, performs token-label prediction and span decoding, handles long sequences, and saves prediction bundles. It can also compare saved predictions and evaluate aligned tags. It does **not** train or download the large model checkpoint.
- [part2/bio_review.py](part2/bio_review.py) — Compares predictions with the project's available manual reference, reports field-level parsing/coverage diagnostics, and loads or runs the review workflow. It helps inspect evidence; one reviewed image is not a broad accuracy benchmark.
- [part2/train.py](part2/train.py) — **Placeholder only.** It explicitly reports that Part 2 does not train or fine-tune the pretrained model. The real generic training implementation is [src/nutrition_extraction/train.py](src/nutrition_extraction/train.py), which is a separate workflow.
- [part2/architecture.md](part2/architecture.md) — Architecture notes and a diagram describing the Part 2 pipeline and boundaries.

# 4. Utility and analysis scripts: `scripts/`

Scripts are support tools rather than one continuous program. Some inspect files, some build saved artifacts, some validate dashboards, and some perform costly/networked work. Read a script's options before running it.

## 4.1 Dataset overlap and integration

- [scripts/analyze_dataset_overlap.py](scripts/analyze_dataset_overlap.py) — Compares a bounded Part 1 sample with Part 2 Hugging Face metadata and writes an overlap summary. It answers “did these sample products match?”; it is not the complete-source integration.
- [scripts/check_full_off_barcode_overlap.py](scripts/check_full_off_barcode_overlap.py) — Checks Part 2 barcodes against the current Open Food Facts lookup and writes a dated report. It separates confirmed matches from requests whose result is inconclusive.
- [scripts/dataset_integration_support.py](scripts/dataset_integration_support.py) — Shared functions used by the integration notebook to inventory Part 2 splits, scan the complete local product snapshot, calculate overlap, and export linked tables. It is a helper module, not a standalone command.

## 4.2 Readiness and impact analysis

- [scripts/preprocessing_readiness.py](scripts/preprocessing_readiness.py) — Examines available images, supplied OCR, boxes, labels, and tokenizer lengths before inference. It reports preparation/readiness checks, not extraction accuracy.
- [scripts/eda_extraction_impact.py](scripts/eda_extraction_impact.py) — Joins saved metadata and prediction artifacts for observational impact/error summaries. Dashboard code reuses its calculations; it does not itself run model inference.
- [scripts/validate_nutrient_correlations.py](scripts/validate_nutrient_correlations.py) — Calculates correlation and data-quality checks for the existing 50K product-data sample and writes analysis outputs. Correlation is association, not causation or proof of image correctness.

## 4.3 Full-cohort processing and dashboard exports

- [scripts/full_cohort_bio.py](scripts/full_cohort_bio.py) — Runs/resumes the bounded matched-cohort BIO prediction job, checks data/checkpoints, and writes progress/results. This is a real processing runner and can use substantial memory/model resources; `--limit` caps new attempts.
- [scripts/export_demo_dashboard.py](scripts/export_demo_dashboard.py) — Builds an older offline demo dashboard snapshot from already-saved artifacts.
- [scripts/export_final_dashboard.py](scripts/export_final_dashboard.py) — Builds/refreshes the final offline dashboard snapshot from the clean dashboard's rendering code and saved artifacts. Exporting is separate from running inference.
- [scripts/validate_bio_visualization.py](scripts/validate_bio_visualization.py) — Checks saved overlays and expected offline HTML/payload integrity; it is a validation utility.

## 4.4 Dashboard validation scripts

These exercise dashboard pages/filters against saved or test data. They are for regression checking, not normal dashboard startup.

- [scripts/validate_common_dashboard.py](scripts/validate_common_dashboard.py) — Smoke/regression checks for the original dashboard's common and broad pages.
- [scripts/validate_dashboard_requests.py](scripts/validate_dashboard_requests.py) — Checks dashboard navigation, requests, filters, and linked views.
- [scripts/validate_full_cohort_dashboard.py](scripts/validate_full_cohort_dashboard.py) — Checks that the full-cohort dashboard shows progress, filters, and predictions correctly.
- [scripts/validate_impact_dashboard.py](scripts/validate_impact_dashboard.py) — Checks cached impact dashboard content and filters.
- [scripts/validate_readiness_dashboard.py](scripts/validate_readiness_dashboard.py) — Checks readiness dashboard counts and filters and ensures it stays distinct from post-inference views.

# 5. Settings and command names

- [configs/base.yaml](configs/base.yaml) — YAML settings for the generic package. It holds options such as paths, label vocabulary, split policy, and training parameters.
- [pyproject.toml](pyproject.toml) — Declares the Python package, version requirements, dependencies/optional extras, and installed command-line entry points.

Installed generic package commands are declared in `pyproject.toml`: `nutrition-acquire`, `nutrition-scout-annotations`, `nutrition-eda`, `nutrition-split`, `nutrition-ocr-predict`, `nutrition-train`, `nutrition-evaluate`, and `nutrition-predict`.

For Part 2, the Python modules can be run with `python -m part2.inference`, `python -m part2.evaluation`, and `python -m part2.train`. The first supports `--image`, `--dataset-split`, and `--demo-loader`; the evaluator's built-in fixtures are illustrative, and the trainer is a placeholder.

# 6. The most important “don't mix these up” points

1. **Two training files:** `src/nutrition_extraction/train.py` implements the generic LayoutLM training workflow. `part2/train.py` is a no-training placeholder.
2. **Two prediction families:** the generic package has its own OCR/heuristic/model code. Part 2 has an EasyOCR rule path and a separate integration for an existing pretrained BIO model.
3. **Dashboards can display saved results:** showing a result in Streamlit or HTML does not mean OCR or model inference just ran.
4. **Dataset metadata is not image truth:** product-level nutrition facts can help with analysis, but do not prove a value is visible in a particular label image.
5. **Fixtures are not benchmarks:** illustrative test data verifies that metric code works; it is not evidence that the extraction system is accurate.
6. **Scripts do different jobs:** a `validate_*.py` script checks saved behavior; it is not part of the end-user prediction path.

# 7. A presentation-ready explanation

> “The project is organized into three main parts. The dashboard files show saved analyses. The `src/nutrition_extraction` package contains a general workflow for data preparation, OCR, extraction, evaluation, and generic model training. The separate `part2` folder focuses on a Hugging Face nutrition-image dataset and includes bounded loading, OCR-based rules, and an integration for an already-trained BIO model. The scripts folder supports overlap analysis, full-cohort processing, exports, and dashboard checks. Some pieces are optional or placeholders, so displaying results, running predictions, and training are not all the same operation.”

## Suggested reading order

If you are learning the code, read in this order:

1. This guide and the project [README](README.md).
2. The app you want to understand: [app.py](app.py) for the original or [app_final.py](app_final.py) for the final saved-data dashboard.
3. [part2/config.py](part2/config.py) and [part2/schemas.py](part2/schemas.py) for settings and output structure.
4. [part2/dataset.py](part2/dataset.py) and its [beginner walkthrough](part2/dataset_walkthrough.md).
5. The rule path: [part2/inference.py](part2/inference.py) → [part2/ocr.py](part2/ocr.py) → [part2/entity_extraction.py](part2/entity_extraction.py) → [part2/normalization.py](part2/normalization.py).
6. The pretrained-model path: [part2/layoutlm_bio.py](part2/layoutlm_bio.py) and [part2/bio_review.py](part2/bio_review.py).
7. Then read only the `scripts/` utilities that produced the saved artifact or dashboard page you are studying.

This is a guide to each first-party Python source module plus the HTML/JavaScript offline-view assets. It is an overview, not a replacement for reading code when changing behavior. Generated data, notebooks, model weights, caches, and tests are not individually catalogued here.
