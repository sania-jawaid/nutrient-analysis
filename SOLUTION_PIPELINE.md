# Nutrition Analysis Solution Pipeline

This map summarizes the main data and processing paths in this project. The
branches are separate workflows; opening a dashboard does not run every step.

![Nutrition analysis solution pipeline](solution_pipeline.png)

```mermaid
flowchart TD
    OFF[Open Food Facts product export] --> SAMPLE[Bounded 50,000-row sample]
    SAMPLE --> EDA[Part 1: profile, clean, analyze]
    EDA --> EDAFILES[Saved EDA reports and tables]

    OFF --> FULL[Complete local product snapshot]
    HF[Hugging Face nutrition-image dataset] --> LOADER[Part 2 bounded dataset loader]
    FULL --> LINK[Barcode-based product and image linkage]
    LOADER --> LINK
    LINK --> LINKFILES[Linked product, image, and annotation artifacts]

    LOADER --> OFFICIAL[Official image, OCR tokens, boxes, BIO labels]
    OFFICIAL --> BIO[Local pretrained LayoutLMv3 BIO inference]
    UPLOAD[Uploaded nutrition-label image] --> PREP[Image preprocessing]
    PREP --> OCR[EasyOCR on CPU]
    OCR --> DETECTIONS[Text detections and spatial boxes]
    DETECTIONS --> RULES[Rule-based nutrient and value association]
    DETECTIONS --> TOKENS[Convert OCR detections to tokens and normalized boxes]
    TOKENS --> BIO
    BIO --> STRUCTURED[Structured fields, uncertainty flags, and coverage]
    RULES --> RULEJSON[Basis-grouped nutrient JSON and unresolved fields]

    OFFICIAL --> GOLD[Official BIO labels]
    MANUAL[Manually reviewed OCR and field references] --> GOLDREVIEW[Reference evaluation]
    STRUCTURED --> GOLDREVIEW
    RULEJSON --> GOLDREVIEW
    GOLD --> GOLDREVIEW
    GOLDREVIEW --> EVAL[Saved evaluation reports]

    EDAFILES --> ARTIFACTS[Saved reports, caches, and integration outputs]
    LINKFILES --> ARTIFACTS
    STRUCTURED --> ARTIFACTS
    RULEJSON --> ARTIFACTS
    EVAL --> ARTIFACTS
    ARTIFACTS --> APP[Original interactive dashboard: app.py]
    ARTIFACTS --> FINAL[Saved-data dashboard: app_final.py]
    FINAL --> EXPORT[Optional offline HTML export]
```

## What each branch does

- **Part 1 — product-data analysis:** the Open Food Facts export is reduced to a
  bounded sample for EDA and saved reports. The sample is the first 50,000
  export rows, not a random or population-representative sample.
- **Part 2 — nutrition-image extraction:** the Hugging Face loader supplies
  annotated images and/or OCR tokens, boxes, and BIO tags. The rule-based OCR
  extractor and pretrained BIO predictor are distinct prediction approaches;
  they do not train one another.
- **Rule-based path:** EasyOCR detections are matched to nutrient aliases,
  numeric values, units, row positions, and basis headers. Ambiguous or
  unresolved fields remain visible in the output instead of being silently
  guessed.
- **Pretrained BIO path:** official dataset tokens and boxes can be sent to the
  local pretrained LayoutLMv3 model. For uploaded images, EasyOCR first
  produces tokens and boxes. The model's BIO predictions are decoded into
  structured fields; inference uses local model weights and does not fine-tune
  the model.
- **Linkage and evaluation:** product barcodes can connect Part 1 metadata to
  Part 2 image records, but product metadata is not proof of what appears in an
  image. Evaluation uses the appropriate reference: BIO labels for aligned BIO
  metrics, or manually reviewed references for OCR/field metrics.
- **Dashboards:** `app.py` provides broader interactive views and opt-in
  processing actions. `app_final.py` displays saved artifacts and is
  cache-only. The offline HTML export is generated from saved dashboard data.

## Main code and artifact locations

| Purpose | Location |
|---|---|
| Interactive dashboards | `app.py`, `app_final.py` |
| Shared/general-purpose analysis and extraction helpers | `src/nutrition_extraction/` |
| Open Food Facts-specific image pipeline | `part2/` |
| Dataset integration, cohort runs, and dashboard exports | `scripts/` |
| EDA reports | `reports/eda/` |
| Part 1 + Part 2 linkage outputs | `outputs/part1_part2_integration/` |
| Part 2 caches and model predictions | `data/part2_cache/`, `reports/part2/` |

The dashboard resolves the product-data directory from `NUTRITION_DATA_DIR` if
set; otherwise it uses `nutrition_analysis/data/`, falling back to the sibling
`nutrition_extraction_solution/data/` directory when available.

For module-by-module descriptions and execution commands, see the
[source-code guide](SOURCE_CODE_GUIDE.md). For Part 2 details, see its
[architecture notes](part2/architecture.md).
