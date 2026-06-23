# Tech Pack Translator

Extract and translate text from garment industry **tech pack images** from English to Chinese.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   INPUT: Tech Pack Image                     │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 1.0: Image Preprocessing (inspection only)            │
│  - Grayscale, denoise, deskew, CLAHE contrast enhancement   │
│  → Saved as *_preprocessed.png                              │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 1.5: Sub-Image Detection & Masking                    │
│  - Quick OCR to locate "design pack image" label            │
│  - Find embedded photo/sketch region above the label        │
│  - Mask it black to exclude from text extraction            │
│  → Saved as *_sub_image_mask.png                            │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 2: Text Detection + OCR (PaddleOCR PP-OCRv4)          │
│  - Auto-upscale for small text                              │
│  - Detect text regions → Recognize text → Merge blocks      │
│  - Text correction via fuzzy matching + domain dictionary   │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 3: Design Pack Section Locator                        │
│  - Keyword search ("design pack image")                     │
│  - Position-based fallback for variable layouts             │
│  → Saved as *_section_highlight.png                         │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 4: Text Classification                                 │
│  - measurement | code | garment_term | care_label | general  │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 5: Translation (EN → ZH)                               │
│  - Garment domain glossary (70+ terms)                      │
│  - Google Translate / DeepL API                             │
│  - Measurement & code protection                            │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 6: Output                                              │
│  - JSON result with positions & translations                │
│  - CSV export                                               │
│  - Combined image: Original + Translation table             │
│  → *_result.json, *_annotated.png                           │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

1. **Sub-image detection & masking** — automatically locates the embedded photo/sketch via the "design pack image" label and masks it out before OCR, preventing false text extraction from images
2. **OCR accuracy** — PaddleOCR PP-OCRv4 with auto-upscaling, text correction dictionary, and fuzzy matching for garment terminology
3. **Layout-aware merging** — merges adjacent text fragments while keeping text from different table columns separate (x-gap threshold)
4. **Domain terminology** — 70+ term garment glossary for accurate technical translation
5. **Measurement protection** — measurements, codes, and numbers are preserved during translation
6. **Combined output** — original image preserved on top, clean translation table (EN left, ZH right) below

## Quick Start

### Prerequisites

- **Conda** (recommended) or Python 3.10+
- **Docker** (for containerized deployment)

### Option 1: Local Development (Conda)

```bash
# Clone the repository
git clone https://github.com/yourusername/techpack-translator.git
cd techpack-translator

# Create and activate conda environment
conda create -n crystal python=3.10 -y
conda activate crystal

# Install dependencies
pip install -r requirements.txt

# Run CLI mode
python -m src.main --input examples/sample_techpack.png --output output/
```

### Option 2: Docker

```bash
# Build the image
docker build -t techpack-translator .

# Process an image via CLI (inside container)
docker run --rm \
  -v $(pwd)/input:/app/input \
  -v $(pwd)/output:/app/output \
  techpack-translator \
  python -m src.main --input /app/input/techpack.png --output /app/output/
```

## Usage

### CLI Mode

```bash
# Basic usage
python -m src.main --input techpack.png --output output/

# Specify format and config
python -m src.main \
  --input techpack.png \
  --output output/ \
  --format json \
  --config config/settings.yaml

# Skip annotated image generation
python -m src.main --input techpack.png --no-annotate

# Enable verbose logging
python -m src.main --input techpack.png -v

# Custom log file
python -m src.main --input techpack.png --log-file mylog.txt
```

### Python API

```python
from src.main import process_image

result = process_image(
    image_path="techpack.png",
    output_dir="output/",
    output_format="json",
    save_annotated=True,
)

# Access results
for block in result["all_text"]:
    print(f"EN: {block['text']}")
    print(f"ZH: {block['translated_text']}")
    print(f"Category: {block['category']}")
    print("---")
```

## Configuration

Edit `config/settings.yaml` to customize:

| Section | Key | Description |
|---------|-----|-------------|
| `ocr` | `language` | OCR language (`en`) |
| `ocr` | `text_det_thresh` | Text detection threshold (lower = more detections) |
| `ocr` | `text_det_box_thresh` | Bounding box threshold |
| `ocr` | `rec_batch_size` | Recognition batch size |
| `preprocessing` | `target_dpi` | DPI target (0 = keep original size) |
| `preprocessing` | `deskew` | Auto-correct image skew |
| `preprocessing` | `contrast_enhance` | CLAHE contrast enhancement |
| `preprocessing` | `denoise` | Apply denoising |
| `section_detection` | `keywords` | Keywords to search for design pack section |
| `section_detection` | `expansion_ratio` | Vertical expansion around matched keyword |
| `section_detection` | `fallback_top_ratio` | Fallback: search top N% of image |
| `translation` | `provider` | `google`, `deepl`, or `custom` |
| `translation` | `source_lang` | Source language code |
| `translation` | `target_lang` | Target language code |
| `translation` | `glossary_path` | Path to glossary JSON file |

## Output Files

| File | Description |
|------|-------------|
| `*_result.json` | Structured JSON with all text, translations, positions, and categories |
| `*_result.csv` | CSV export (EN text, ZH text, confidence, category, position) |
| `*_annotated.png` | Combined image: original (top) + translation table (bottom) |
| `*_preprocessed.png` | Preprocessed image (grayscale, deskewed, enhanced) |
| `*_sub_image_mask.png` | Image with detected sub-image masked black (red outline) |
| `*_section_highlight.png` | Image with design pack section highlighted |

## Garment Domain Glossary

70+ terms for accurate industry translation (`config/glossary.json`):

| English | Chinese | English | Chinese |
|---------|---------|---------|---------|
| seam allowance | 缝份 | bartack | 打枣 |
| placket | 门襟 | collar | 领子 |
| yoke | 过肩 | dart | 省道 |
| grain line | 布纹线 | notch | 对位点 |
| fabric | 面料 | lining | 里布 |
| interlining | 衬布 | zipper | 拉链 |

## Project Structure

```
techpack-translator/
├── src/
│   ├── __init__.py
│   ├── main.py              # CLI entry point + pipeline orchestration
│   ├── preprocessing.py      # Image preprocessing (deskew, denoise, CLAHE)
│   ├── ocr.py                # PaddleOCR text extraction + correction
│   ├── section_locator.py    # Design pack section finder
│   ├── translator.py         # Translation + glossary + API backends
│   ├── postprocessing.py     # JSON/CSV output + combined image generation
│   └── utils.py              # Config, logging, font handling
├── config/
│   ├── settings.yaml         # Application configuration
│   └── glossary.json         # Garment domain glossary (EN→ZH)
├── tests/
│   ├── test_preprocessing.py
│   ├── test_ocr.py
│   ├── test_translator.py
│   └── test_section_locator.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── environment.yml           # Conda environment spec
└── README.md
```

## Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_translator.py

# Run with coverage
pytest --cov=src tests/
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `DEEPL_API_KEY` | DeepL API key for translation | No (falls back to Google) |

## Logging

All processing steps are logged to both console and a timestamped log file in `output/logs/`. Use `-v` for verbose (DEBUG) console output, or `--log-file` to specify a custom log path.
