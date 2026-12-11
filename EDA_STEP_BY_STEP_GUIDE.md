# EDA and Preprocessing — A Step-by-Step Beginner's Guide

This guide explains the main exploratory data analysis (EDA) and Part 2 preprocessing work in plain language: what was examined, why, what the saved results mean, and what remains to be done. These analyses use several different datasets and saved snapshots; they are related but are **not one single dataset or one continuously run notebook**.

## The short explanation

> “We explored a sample of Open Food Facts product records to understand missing data, nutrition-value distributions, and possible quality issues. Separately, we examined an annotated food-label image dataset, checking OCR words, boxes, BIO tags, image metadata, and whether examples fit model input limits. We linked the image examples to a larger product snapshot and compared some saved predictions with references. These checks identify risks and guide review; they do not prove that product metadata exactly matches an image or that the extraction system is accurate.”

## Keep the dataset populations separate

| Population | What it contains | Saved size | Main purpose |
|---|---|---:|---|
| Part 1 EDA sample | Structured Open Food Facts product records | 50,000 first rows; not random | Explore fields, missingness, value distributions, and candidate image coverage. |
| Complete product snapshot | Structured product records | 4,881,991 rows; 4,881,935 unique barcodes | Find product records corresponding to Part 2 barcodes. |
| Part 2 annotation inventory | Images, OCR tokens, boxes, BIO tags, and metadata | 3,083 images: 2,884 train, 199 test | Inspect the annotated image dataset and preprocessing readiness. |
| Barcode-matched cohort | Product records linked to Part 2 image records | 3,075 matches; 8 unmatched | Study cross-source coverage; a barcode match does not prove exact package/image identity. |
| Seeded model evaluation | Saved BIO predictions aligned to official test annotations | 20 test images | A small saved model-comparison snapshot, not an all-image or OCR benchmark. |
| Manual OCR validation | One manually transcribed nutrition image | 1 image | Inspect OCR/rule behavior on a concrete example; not a population benchmark. |

The older “zero overlap” result refers only to the 50,000-row sample. The later 3,075 matches were found by scanning a different, much larger product snapshot, so the results do not contradict each other.

> **Snapshot warning:** The figures below describe saved historical reports/notebooks, not a fresh run of the raw source data. Source exports and artifacts can change. Check each report's date and denominator before presenting a number.

## What does “47,775 records had at least one structured nutrition value” mean?

There are **two different field sets** in the notebook, and they should not be confused:

1. The broad EDA coverage count of 47,775 checks whether a record has at least one non-empty value among the nutrition columns detected in the export. In the saved sample, this was reported across **27 detected nutrition fields**.
2. A later image-review candidate step uses a narrower list of **nine target fields**, all per 100 g:

| Field name in the data | Plain-language meaning |
|---|---|
| `energy-kcal_100g` | Energy in kilocalories per 100 g. |
| `fat_100g` | Total fat, grams per 100 g. |
| `saturated-fat_100g` | Saturated fat, grams per 100 g. |
| `carbohydrates_100g` | Carbohydrates, grams per 100 g. |
| `sugars_100g` | Sugars, grams per 100 g. |
| `fiber_100g` | Fibre, grams per 100 g. |
| `proteins_100g` | Protein, grams per 100 g. |
| `salt_100g` | Salt, grams per 100 g. |
| `sodium_100g` | Sodium, grams per 100 g. |

These nine are **Open Food Facts structured product fields**, not labels read from the image. Salt and sodium are separate fields; do not treat them as interchangeable. They are used for the later candidate/review analysis, not to define the broad 47,775 count.

For each of the 50,000 records, the broad coverage check asked: **is at least one detected nutrition field non-empty?** The saved answer was yes for 47,775 records and no for the remaining 2,225. “No” means all of the detected nutrition fields were empty or recognized placeholders in that record; other product information may still be present. “Yes” does not mean all 27 fields are filled in, the values are numeric/correct, or they appear in the product image.

The broad list is detected by a field-name rule in [src/nutrition_extraction/eda.py](src/nutrition_extraction/eda.py#L18-L22), and row coverage is counted across that list in [src/nutrition_extraction/eda.py](src/nutrition_extraction/eda.py#L160-L175). The separate nine-field candidate list is in [eda_openfoodfacts.ipynb](eda_openfoodfacts.ipynb#L3452-L3459). For presentation, say: “47,775 of the 50,000 records had at least one non-empty value among 27 detected nutrition columns. Separately, nine per-100-g fields were used as targets for image-review candidate selection.”

# Part A — Part 1: Open Food Facts product-data EDA

Notebook: [eda_openfoodfacts.ipynb](eda_openfoodfacts.ipynb)  
Saved interpretation: [EDA findings report](reports/eda_findings_template.md)  
Saved tables: [reports/eda](reports/eda/)

### Step 1 — Bound and identify the source

The notebook loads the first 50,000 rows of the English Open Food Facts export, records source information, inspects column types, and previews raw rows.

**Why:** The source is large. A bounded sample is quicker to inspect and helps limit memory use. Source/date notes make the analysis traceable.

**Caution:** The first 50,000 rows are not a random sample. Do not treat their percentages or averages as population estimates.

### Step 2 — Select useful fields and document omissions

The export schema had 211 columns; the enriched EDA sample retained 44 fields focused on product identity, country/serving context, image references, and nutrition data. An excluded-column inventory records what was left out and why.

**Why:** A smaller, task-focused table is easier to inspect. This was practical field selection, not statistical feature selection; omitted fields can still matter for other questions.

### Step 3 — Check missingness and row integrity

The notebook counts unique/repeated product codes and exact duplicate rows, checks blank names, calculates missingness, and summarizes how many selected nutrition fields are present.

**Why:** These checks reveal whether identifiers repeat and whether enough values exist to analyze a field. A missing value means “not supplied here,” not “the true value is zero.”

Saved sample examples: 50,000 rows; 50,000 unique codes; 261 blank names; 47,775 with at least one non-empty value among 27 detected nutrition fields. This is separate from the nine narrower target fields used later for image-review candidates. These counts apply only to that saved sample.

### Step 4 — Examine nutrition-field coverage

Coverage is calculated separately for each field. In the saved sample, for example, energy and several major nutrients were present in roughly 95% of rows, while fibre was present less often. See the coverage table in the report.

**Why:** A “has any nutrition” count can hide that a particular nutrient is frequently missing. Field-by-field coverage helps decide which questions the data can support.

### Step 5 — Check image references and create review candidates

The analysis counts any-image and nutrition-image URLs, attempts to open a bounded sample of at most 10 images, and finds records with both an image reference and at least one selected nutrition field. The saved snapshot recorded 13,694 rows with any image URL, 8,803 with a nutrition-image URL, and 8,527 strict nutrition-image-plus-target candidates.

**Why:** Image-based work needs image references and possible targets, so this estimates how many records may be worth manually checking.

**Caution:** These are metadata-based candidates, not verified image/product matches or ready-to-train examples. A URL may show the wrong side, an old package, or an inaccessible image. Ten opened images cannot establish dataset-wide image quality.

### Step 6 — Study numeric distributions and unusual values

The notebook calculates summaries and plots selected nutrition fields. Some values are strongly right-skewed; the report notes very large extremes, such as a fat-per-100-g value of 1,000,000.

**Why:** Distributions show typical values, spread, skew, clusters, and unusual entries. Median/quantile summaries are useful when extremes pull the mean.

Some histograms limit the **display range** at a high percentile so most values are visible. This does not change or remove source values. Extreme values should be reviewed for units/scale/data-entry issues, not automatically deleted or clipped.

### Step 7 — Examine correlations and simple plausibility flags

The notebook calculates pairwise Pearson correlations and flags negative values or macro sums over expected-looking bounds.

**Why:** Correlations and simple arithmetic checks can point to relationships or records worth inspecting.

**Caution:** Correlation is association, not causation or correctness. Macro sums can be affected by inconsistent units, overlapping definitions, or source issues. A flag is not an automatic correction instruction.

### Step 8 — Save tables and inspect provisional splits

The notebook saves summaries, coverage/missingness tables, correlations, country counts, image-audit results, and review candidates. A product-code-grouped 80/10/10 candidate split was checked for code overlap.

**Why:** Saved artifacts are reusable and let the dashboard display results without rerunning the analysis. Grouping by code helps avoid placing the same code in multiple splits.

**Status:** The split is provisional because image-grounded word-level labels are not available for the Part 1 sample. One manual record transcription is not a set of OCR words, boxes, and BIO tags.

### What Part 1 EDA did not prove

- Structured nutrition metadata is not proof of what appears on a specific image.
- The 50K sample does not represent all products.
- The small image audit does not measure overall image quality.
- Candidate counts are not verified training pairs.
- EDA charts or a code smoke test are not model-accuracy measurements.

# Part B — Part 2: EDA on the annotated image dataset

Notebook: [part2/part2_dataset_eda.ipynb](part2/part2_dataset_eda.ipynb)  
Saved outputs: [reports/part2_eda](reports/part2_eda/)  
Loader explanation: [part2/dataset_walkthrough.md](part2/dataset_walkthrough.md)

Unlike Part 1, this dataset contains nutrition-label images with supplied OCR tokens, boxes, numeric BIO tag IDs, and metadata.

### Step 1 — Inspect the schema and official splits

The notebook reads bounded row metadata for official train/test splits and examines what fields the service provides.

**Why:** Understand the data without downloading every image. Keeping the official splits separate protects their intended roles.

### Step 2 — Check token/box/tag alignment

For every example, tokens, boxes, and tags should have equal lengths. Each box should have four coordinates in the normalized range, and each tag ID should be valid. Barcode and split checks also look for duplicates/overlap.

**Why:** The model expects each word, location, and label to correspond. A shifted label list could silently train the wrong association.

Saved snapshot: 3,083 examples, 71 BIO labels, and no failures in the listed basic alignment/box/tag-ID checks. These structural checks do not prove labels are visually correct.

### Step 3 — Count sequence lengths and label support

The notebook summarizes words per image and token counts per BIO class; its overview includes a sequence-length histogram and label-support bars.

**Why:** Long sequences may exceed the model's token limit. Label counts reveal common/rare classes and potential class imbalance.

The label-support bar chart counts tokens per class. It does not show nutrition quantities and is not an accuracy score.

### Step 4 — Summarize numeric-looking tagged tokens

Numeric-looking tokens are parsed only for tagged value/basis classes, then summarized by label and unit.

**Why:** This can reveal parsing issues and unusual annotated mentions.

**Limitation:** Labels generally mark nutrient values/units, not nutrient-name rows. Therefore these mentions cannot reliably be assembled into complete product nutrition facts from BIO tags alone.

### Step 5 — Inspect metadata and train/test overlap

The notebook summarizes available annotation metadata and checks duplicate barcodes and barcode overlap between splits.

**Why:** Same-product overlap could make evaluation less independent. Describing actual metadata also avoids implying nonexistent brand/category/packaging columns.

Saved snapshot reports no duplicate barcodes or cross-split barcode overlap. This does not rule out related package images or other near duplicates.

### Step 6 — Flag review candidates

The notebook flags parsed numeric mentions with absolute value above 10,000 and groups records into heuristic review categories. Its saved summary has 32,883 parsed mentions and 652 records flagged.

**Why:** Unusual values or malformed-looking text can help prioritize image inspection.

**Caution:** These are review candidates, not confirmed annotation errors. Tokens can contain identifiers, multiple values, or OCR mistakes; a numeric threshold cannot determine meaning by itself.

### Step 7 — Save summaries

The notebook saves sequence, label, metadata, tagged-value, and review tables plus an overview figure, enabling later inspection without rerunning every computation.

# Part C — Link Part 2 images to the full product snapshot

Notebook: [part1_part2_dataset_integration.ipynb](part1_part2_dataset_integration.ipynb)  
Helper code: [scripts/dataset_integration_support.py](scripts/dataset_integration_support.py)  
Data dictionary: [integration data dictionary](outputs/part1_part2_integration/data_dictionary.md)

The integration scans the complete local product snapshot, treats barcodes as strings (preserving leading zeros), inventories both official image splits, and joins by exact barcode. It saves products, images, annotations, provenance, and unmatched records separately.

**Why:** A 50K first-row sample can miss products found later in a multi-million-row export. Separate tables preserve the different row levels: product, image, and individual OCR token.

**Saved result:** 3,075 of 3,083 images had an exact barcode match; 8 did not. The complete snapshot had 4,881,991 records and 4,881,935 unique barcodes.

**Caution:** A barcode does not prove that the linked record corresponds to the exact packaging version or image view. Product values remain context, not image-grounded gold.

# Part D — Part 2 preprocessing-readiness EDA

Notebook: [part2_preprocessing_eda.ipynb](part2_preprocessing_eda.ipynb)  
Saved results: [preprocessing readiness report](outputs/preprocessing_readiness/readiness_findings.md)  
Figures: [readiness figure folder](outputs/preprocessing_readiness/figures/)

This is a **pre-inference audit**: “What should we know about images, OCR, boxes, labels, and model input length before processing?” It does not run OCR/model predictions or use predictions to determine readiness.

### Step 1 — Track denominators

The audit covers 3,083 image records and 309,190 token annotations. Dimensions are available for the inventory, but pixel brightness/contrast/sharpness were measurable only on 25 cached originals; the proxy transform comparison used 8 images.

**Why:** A result based on 25 pixels files must not be generalized to all 3,083 images.

### Step 2 — Review image size and pixel proxies

It checks dimensions, short/max side, aspect ratio, EXIF orientation, and (where local pixels exist) brightness, contrast, and a sharpness proxy. Saved flags include 327/3,083 with a short side below 400 px and 541/3,083 exceeding the existing 2,000 px OCR max-side cap. Of only 25 pixel-measured images, 3 were flagged low-contrast, 1 dark, and none low-sharpness under uncalibrated thresholds.

**Why:** Small text can be difficult to read; large files can cost more to process. Pixel proxies help nominate images for inspection.

**Caution:** These thresholds are not learned quality labels. Aspect ratio cannot detect rotation. EXIF alone cannot detect all sideways text; the report notes a visually sideways example despite no EXIF transformation flag.

### Step 3 — Review OCR token formatting and reading order

The audit counts records with decimal commas, merged number/unit tokens, multiple numbers in one token, malformed numeric glyphs/separators, and backward vertical-coordinate jumps. Saved counts are respectively 2,463; 2,565; 890; 386; and 2,825 out of 3,083 records.

**Why:** Number parsing must handle localized decimals and merged units. Reading order and multi-column layouts can affect associating a number with the correct row.

These counts mean a record has at least one instance, not that this percentage of all tokens is affected. A vertical jump may be caused by columns; it does not prove bad ordering. Preserve original OCR and labels while reviewing examples.

### Step 4 — Check boxes and BIO annotation structure

It inspects invalid/alignment-risk records, zero-area/duplicate boxes, high-overlap box pairs, and BIO continuation transitions. The saved readiness report flags 47 alignment/geometry-risk records, 47 with high-IoU box pairs, 2 with duplicate boxes, and no invalid BIO continuation transitions.

**Why:** Text, geometry, and labels must stay aligned. Some overlap can be legitimate, so these checks identify records for inspection rather than automatic repair.

Do not silently clamp, reorder, deduplicate, or rewrite official gold labels/boxes. Keep any reviewed correction explicit and traceable.

### Step 5 — Check model tokenizer lengths

A local tokenizer found 455/3,083 examples exceeding 512 subword positions including special tokens.

**Why:** A model limit could truncate words and their labels. The saved report recommends overlapping windows and word/subword alignment checks so every original word is covered. A length check is not a model prediction or box validation.

### Step 6 — Review labels and serving context

The audit summarizes labels, spans, transitions, split patterns, and serving/unit context. The saved result says 2,339 of 3,075 matched products lacked serving-size context.

**Why:** A value per serving is not interchangeable with a value per 100 g. Do not infer a serving mass or convert without evidence.

### Step 7 — Test preprocessing only as a proxy

The notebook applies some image transformations to copies/in-memory images to observe pixel changes.

**Why:** Resize, contrast, or cropping might help recognition, but might also remove detail or break box-coordinate correspondence. A changed image is not evidence that OCR improved.

**Status:** Maximum-side resize is a resource-control option; contrast 1.15 is not justified for every image. No benefit has been demonstrated using independent OCR references. Paired OCR against manually checked transcripts is needed before adopting an enhancement.

### Readiness EDA versus runtime preprocessing

1. **Readiness EDA** measures input properties and flags possible risks; it does not rewrite gold annotations.
2. **Runtime preprocessing** orients/converts/resizes image copies and parses text/numbers for a run. If images have associated boxes, geometry must remain correctly aligned. Raw OCR and gold labels should remain available.

# Part E — Part 1-to-Part 2 impact analysis

Notebook: [part1_eda_impact_on_part2.ipynb](part1_eda_impact_on_part2.ipynb)  
Analysis helpers: [scripts/eda_extraction_impact.py](scripts/eda_extraction_impact.py)  
Saved findings: [impact analysis report](outputs/eda_extraction_impact/analysis_findings.md)

This analysis compares the full product snapshot, the 50K sample, matched products, official annotations, and a provenance-checked saved prediction bundle. It is observational and does not run inference.

- Serving-size metadata completeness differed: 32.5% in the full snapshot versus 23.9% in matched products. This suggests cohort composition differs; it does not show that selection caused model performance differences.
- 1,313 of 26,115 image/nutrient pairs had a gold BIO span but no finite mapped product value. Missing product metadata is not a missing gold label or a model failure.
- 38 of 217 saved predicted spans remained numerically uncertain after parsing. Finding a span is not the same as producing a clean numeric field.
- 20/127 compatible extracted fields disagreed with current product values beyond a predeclared 1% tolerance. Package-version mismatch, OCR, model, and database errors are competing causes; the comparison cannot decide which is wrong.
- Scores differed across some OCR-length groups, but the evaluation had only 20 images. Sparse groups and different layouts/nutrient mixes prevent causal claims.

# Part F — One-image OCR validation

Notebook: [part2/part2_ocr_validation.ipynb](part2/part2_ocr_validation.ipynb)  
Saved summary: [OCR validation report](reports/part2_ocr_validation/review_summary.md)

This compares EasyOCR and a rule extractor with a manually reviewed French nutrition label. The saved report contains 11 OCR detections, 16 manual gold fields, one exact nutrient/value/unit/basis match, CER about 0.099, and WER about 0.442.

**Why:** A concrete example helps inspect recognition mistakes and serving-basis association. **Limit:** One image is a debugging case, not an average across products, languages, or layouts. Do not combine these OCR figures with later model-review figures that use different runs/scoring.

# How to explain the plots

First identify the x/y axes and what counts as one observation. A bar chart counting BIO tokens and a violin showing numeric nutrition mentions answer different questions.

| Plot | What it represents | What it helps answer | What it does not show |
|---|---|---|---|
| **Bar plot** | Counts or an explicitly chosen summary for distinct categories. | Which label/flag/category is more common or has a larger aggregate? | The raw shape/spread of continuous numeric values. |
| **Histogram** | Counts of continuous values grouped into adjacent bins. | Is a nutrient distribution skewed, clustered, gapped, or long-tailed? | Exact individual values; appearance changes with bin width. |
| **Box plot** | Median, quartiles (middle 50%), whiskers, and optionally outlier points. | How do typical value and spread compare across fields/groups? | Detailed shape, gaps, or multiple peaks. |
| **Violin plot** | A mirrored, smoothed density estimate; wider areas mean greater concentration. | Where are values concentrated; are there possible clusters or multiple peaks? | Exact counts; shape depends on smoothing and may mislead for small groups. |

For the same nutrient values, the **box plot** is strongest for median/quartiles and compact comparison; the **violin** is stronger for approximate distribution shape. A simple bar plot is not a substitute for either: if numeric values are binned and counted, the chart is histogram-like; if one mean is shown per category, within-category spread is hidden. In the project, BIO label-support bars are token counts, not nutrient quantities. The original dashboard also offers histogram/box/violin views; see [app.py](app.py#L535-L555) and the [final dashboard guide](app_final_README.md).

Plain-language presentation:

> “The bar chart compares counts across categories. The box plot summarizes the median and middle spread. The violin plot adds a smoothed view of where values cluster. A taller bar, taller box, and wider violin do not mean the same thing.”

# What is still left to do?

These are project follow-up needs, not claims that the work is already complete.

## Data and annotation

- [ ] Refresh historical EDA only when a source snapshot is identified and record its date, filters, denominators, and revision.
- [ ] Manually verify more image/product/package-version matches; barcode alone is insufficient.
- [ ] Build a larger manually checked, image-grounded reference set across languages/layouts, with OCR text, boxes, nutrient/value labels, and serving basis. The Part 1 sample and one manually checked image are not enough.
- [ ] Visually review annotation/geometry flags; retain original gold and document any accepted correction separately.
- [ ] Create and freeze product-group-aware train/validation/test splits from verified labels. Existing Part 1 candidate splits are provisional.

## Preprocessing and evaluation

- [ ] Compare resize/contrast/crop choices on held-out images against manual OCR transcripts with identical OCR settings and CER/WER. Pixel proxies alone do not prove benefit.
- [ ] Verify overlapping windows cover every word for the 455 long examples, including boundaries and word/subword mapping.
- [ ] Inspect representative merged units, multiple-number tokens, malformed glyphs, overlapping/degenerate boxes, and multi-column order; do not auto-correct based only on flags.
- [ ] Expand from the saved 20-image evaluation and one-image OCR check to a sufficiently large frozen independent test set.
- [ ] Keep OCR recognition, BIO span detection, number parsing, nutrient identity, unit, and serving basis as separate evaluation questions.
- [ ] Investigate cross-source mismatches using the correct package/image version rather than automatically replacing outputs with database metadata.
- [ ] If continuing a larger inference run, resolve its resource/model issue and report completed, failed, and pending counts separately; a partial checkpoint is not a finished benchmark.

Presentation-ready summary of remaining work:

> “EDA has exposed coverage and preprocessing risks, but flags still need visual review. The biggest gaps are a larger independently verified image-grounded test set, evidence that optional preprocessing improves OCR, and adjudication of package/version mismatches. We should not call flags errors or treat product metadata as image truth.”

## Suggested presentation order

1. Explain structured product data versus annotated label-image data.
2. Describe the 50K first-row sample and its limits.
3. Show Part 2 annotation, sequence, and label checks.
4. Explain full-source barcode matching and why sample-zero/full-source matches differ.
5. Present preprocessing readiness as an audit, not an accuracy test.
6. Explain bar, histogram, box, and violin plots by the question each answers.
7. End with the small impact/OCR checks, caveats, and remaining work.

## Related files

- [Project README](README.md)
- [Part 1 EDA notebook](eda_openfoodfacts.ipynb)
- [Part 2 dataset EDA notebook](part2/part2_dataset_eda.ipynb)
- [Dataset integration notebook](part1_part2_dataset_integration.ipynb)
- [Preprocessing readiness notebook](part2_preprocessing_eda.ipynb)
- [Impact-analysis notebook](part1_eda_impact_on_part2.ipynb)
- [One-image OCR notebook](part2/part2_ocr_validation.ipynb)
- [Part 2 README](part2/README.md)
