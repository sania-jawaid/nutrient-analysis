# `dataset.py` — a beginner-friendly walkthrough

This guide explains [dataset.py](dataset.py) in plain language, section by section, so you can describe it to someone else. It covers the dataset loader and the batching helper—not every file in the larger nutrition project.

## The short version

This file gets a small number of annotated food-label examples from Hugging Face and prepares them for PyTorch. Each example includes a product image, OCR words, word boxes, and BIO tags. It downloads an image only when that example is requested, saves the image in a local cache, and groups examples into batches.

A simple way to say it:

> “This code fetches a small, selected set of food-label examples, checks their annotations, downloads their images only when needed, and formats the examples into batches that the rest of the program can use.”

## The data, in everyday terms

Imagine a nutrition label image with OCR words laid over it. For each word, the dataset provides:

- **Token**: the OCR word or piece of text.
- **Box**: where that word appears in the image, written as `[x0, y0, x1, y1]`.
- **Tag**: a number telling us whether the word is outside an annotated value or part of one.
- **Image**: the original product-label image.
- **Meta**: product information such as the barcode and image ID.

The token, box, and tag lists line up by position. For instance, token 0 has box 0 and tag 0; token 1 has box 1 and tag 1.

## Walkthrough, in source order

### 1. Imports and setup — lines 1–18

The imports bring in tools that this file needs:

- Python utilities build web requests, read JSON, create folders, and make image-cache filenames.
- `torch` and its `Dataset`/`DataLoader` classes support PyTorch data loading and batches.
- `PIL.Image` opens and converts downloaded images.
- `DatasetConfig` supplies settings such as the dataset name, split, subset size, and cache folder. Its defaults are in [config.py](config.py).

The `from __future__ import annotations` line helps Python handle type annotations consistently. It does not fetch or process any data.

### 2. `BIO_LABELS` — lines 21–72

`BIO_LABELS` is a local, ordered list of readable names for the dataset's numeric tag IDs. It mirrors the class-label names in the Hugging Face dataset feature metadata; the code in this file does **not** fetch that mapping at runtime.

For example, ID `0` maps to `O`, meaning “not part of an annotated value.” `B-...` marks the beginning of a tagged value, and `I-...` marks a following part of that value. The rest of the name indicates which nutrient and serving basis it refers to.

The order matters: a tag ID is used as a list position. The tuple is used later to check that IDs are valid and to turn IDs into readable names.

### 3. `HuggingFaceNutritionDataset` — lines 75–213

This class makes the remote dataset act like a normal PyTorch dataset. PyTorch can ask how many examples it has or request one example by index.

#### 3a. Starting the dataset — `__init__`, lines 80–114

When the class is created, it:

1. Uses the supplied settings, or creates default settings.
2. Makes sure the local image-cache directory exists.
3. If specific `row_indices` were supplied, fetches those rows and stops this initialization path.
4. Otherwise, requests the first configured number of rows from the configured official split, such as `train` or `test`.
5. Saves the returned row records and validates each one.

This is deliberately bounded: ordinary configuration allows 1–50 rows, not a full download. At this stage the code fetches row information; it does not download all those images.

#### 3b. Fetching selected rows — `_load_selected_rows`, lines 116–146

This alternate path is for callers that know particular row numbers in an official split. It rejects an empty list, more than 50 indices, repeated indices, or negative indices. It requests the necessary pages from the server, puts the returned rows back in the requested order, checks that the indices exist, and validates each row.

The `page_size` controls how many rows are requested per page. Rows are still selected from the official split rather than randomly mixing train and test data.

#### 3c. Asking for the number of examples — `__len__`, lines 148–149

`len(dataset)` returns how many row records were loaded. It does not return the total size of the full Hugging Face dataset unless the whole dataset was loaded—which this bounded loader is designed not to do.

#### 3d. Making a web request — `_request_json`, lines 151–158

This helper sends an HTTP request with a short identifying User-Agent, waits up to the configured timeout, and parses the response as JSON. If the network request or JSON parsing fails, it raises a clearer `RuntimeError` explaining that the dataset metadata could not be read.

#### 3e. Checking each row — `_validate_record`, lines 160–177

Before a row is used, this static helper checks that:

- `tokens`, `bboxes`, and `ner_tags` are lists;
- all three lists have the same length, so every token has a matching box and tag;
- each box is a list of exactly four values;
- each tag is an integer in the valid range covered by `BIO_LABELS` (IDs 0–70).

If a check fails, it raises `ValueError` rather than silently passing malformed data onward. The box check verifies the four-value shape; it does not check every coordinate's range or whether the box is geometrically sensible.

#### 3f. Finding or downloading an image — `_image_path`, lines 179–204

When an example is requested, this helper finds its image URL, preferring the dataset-server image URL and falling back to the product image URL in its metadata. It builds a stable hash-based filename using dataset/product/image information.

If that image is already in the cache and is non-empty, the cached path is reused. Otherwise, the helper downloads the image to a temporary file and renames it into place after download. That helps avoid leaving a partially written cache file if a download fails. Network and file errors become a barcode-specific `RuntimeError`.

#### 3g. Returning one example — `__getitem__`, lines 206–220

This runs when code asks for `dataset[index]`. It:

1. Gets the row record and ensures its image is cached.
2. Opens the image and converts it to RGB.
3. Returns a dictionary containing the image and its path, barcode, tokens, boxes, numeric tags, readable BIO labels, metadata, official split, and source row index.

The conversion `BIO_LABELS[int(tag)]` is where numeric IDs become readable names. The original numeric tags are also kept, since model code commonly needs numeric IDs.

### 4. `collate_documents` — lines 223–247

One example can have more OCR words than another. A model batch needs rectangular tensors, so this function makes shorter examples fit beside longer ones.

For a batch, it:

1. Returns a small empty result if it was given no examples.
2. Counts the tokens in each example and finds the longest sequence.
3. Creates a box tensor filled with zeros, a tag tensor filled with `-100`, and a Boolean attention mask filled with `False`.
4. Copies each example's real boxes and numeric tags into the start of its row and marks those positions `True` in the mask.
5. Keeps images, token strings, readable labels, barcodes, and metadata as Python lists, because they are variable-sized or non-numeric.

`-100` is the padding value for tags; in common PyTorch loss functions it means “ignore this padded position.” It is not a real BIO tag. The attention mask also distinguishes real tokens from padding.

The function returns both forms of the tags: padded numeric `ner_tags` for model operations and list-based `bio_labels` for human-readable inspection.

### 5. `make_dataloader` — lines 250–264

This is the convenient entry point for callers. It creates a dataset and wraps it in a PyTorch `DataLoader` using the configured batch size and the `collate_documents` function.

- Training split: `shuffle=True`, so examples are presented in a different order.
- Other split: `shuffle=False`, preserving the existing order.
- `num_workers` comes from configuration; the default is zero.
- `pin_memory=False` is suitable for the project's CPU-oriented setup.

It returns both the dataset and loader. The dataset gives direct access to examples; the loader provides batches.

## How the parts fit together

```text
DatasetConfig
     |
     v
make_dataloader()
     |
     +--> HuggingFaceNutritionDataset: fetches a small page of row data
     |          |
     |          +--> validates token / box / tag alignment
     |          +--> __getitem__ downloads or reuses one cached image
     |          +--> converts numeric tag IDs to readable BIO names
     |
     +--> DataLoader groups examples
                |
                +--> collate_documents pads numeric boxes and tags
                     and returns a ready-to-inspect/model batch
```

## Tiny example: numbers to names

Suppose a row has three tokens and tag IDs `[0, 5, 6]`. The dataset lookup converts those IDs using their positions in `BIO_LABELS`:

- `0` → `O`
- `5` → `B-SODIUM_SERVING`
- `6` → `I-SODIUM_SERVING`

The code returns both `[0, 5, 6]` and the readable names. The names help a person understand the annotations; the numeric values are convenient for model code.

## Where the rest of the project calls it

- [inference.py](inference.py) imports `make_dataloader()` for the loader demonstration and for bounded dataset-image processing.
- [layoutlm_bio.py](layoutlm_bio.py) uses the same label list when decoding or comparing gold tag IDs.
- [config.py](config.py) sets the dataset ID, official split, row limit, batch size, and image-cache path.

This loader prepares annotated data. It does **not** train the model, perform OCR, or infer nutrition facts by itself. The project’s supervised-training module is explicitly a placeholder; image inference and BIO model inference are separate flows.

## How to describe it in a short presentation

> “`dataset.py` is the bridge between the Hugging Face nutrition-image dataset and the rest of the Python project. It fetches a bounded number of annotated rows, checks that each OCR word lines up with a box and tag, loads each product image on demand, and makes padded PyTorch batches. It also gives readable names to the numeric BIO tags so we can inspect them.”

## Safe demo command

From the `nutrition_analysis` project directory, the loader-only demo is:

```powershell
python -m part2.inference --demo-loader --limit 2 --batch-size 2
```

This fetches a small number of official-split examples and prints a summary of one batch. It does not run OCR or model inference. The first run may download those selected images into the configured image cache.
