# Gensho

**Translate Korean manhwa directly in your browser. Keep the original artwork.**

Gensho is an AI-powered Chrome extension that translates Korean manhwa into English and re-letters the translations directly into the original artwork.

Rather than simply overlaying translated text onto a page, Gensho processes each image through an automated pipeline: detecting Korean dialogue, grouping text into speech bubbles, generating context-aware translations, removing the original lettering, and typesetting English into the recovered space.

Built with Python, computer vision, and LLM-powered agents, Gensho combines OCR, contextual translation, and image reconstruction into a single browser workflow.

## Before & After

Gensho replaces original Korean lettering with English translations while preserving the original artwork and speech bubble layout.

\<p align="center">
&#x20; \<img src="docs/gensho-before-after.png" alt="Original Korean manhwa compared with Gensho's English translation" width="850">
\</p>

## Demo

See Gensho in action, from opening the Chrome extension and initiating a translation to processing an entire webtoon chapter.

\<p align="center">   \<a href="docs/demo.mp4">     \<strong>▶ Watch the Gensho Demo\</strong>   \</a> \</p>

---

## Performance

Benchmarked using `backend/evaluate.py` across a 30-page test set.

| Metric                                       |          Result |
| -------------------------------------------- | --------------: |
| Median processing time per page (sequential) | **4.4 seconds** |
| Mean processing time per page (sequential)   |     6.7 seconds |
| 95th percentile processing time (sequential) |    18.3 seconds |
| 30-page batch (3 concurrent workers)         | **142 seconds** |
| Baseline 30-page batch (1 worker)            |     247 seconds |
| Throughput improvement                       |       **1.74×** |
| Repeat-page processing time                  |  **85% faster** |
| Series research profile generation           |    \~22 seconds |
| Failed pages                                 |      **0 / 30** |

**Batch processing:** Reduced total processing time from 247 to 142 seconds, a 43% reduction.

Sequential and concurrent measurements are reported separately. Running multiple pages simultaneously increases individual page latency while improving overall batch throughput.

Gensho was also tested end-to-end on a live webtoon chapter containing 122 images.

*Benchmarks measure processing speed and successful completion, not manually evaluated translation accuracy. Repeat-page performance reflects observed caching improvements; OCR is still performed on subsequent requests.*

---

## Features

- **Browser-Based Translation:** Translate manhwa directly from supported webtoon pages using a Chrome extension.
- **Korean OCR:** Uses PaddleOCR to detect Korean text within speech bubbles and narration captions.
- **Dialogue Classification:** Groups detected text and distinguishes dialogue, narration, and sound effects using OpenCV-based image analysis.
- **Context-Aware AI Translation:** Uses Google Gemini or Anthropic Claude to translate dialogue with page-level visual context and series-specific terminology.
- **AI Series Research Agent:** Researches characters, relationships, slang, and recurring terminology to build reusable translation profiles.
- **Automated Text Removal:** Uses OpenCV inpainting to remove original Korean lettering while preserving surrounding artwork.
- **Dynamic Re-lettering:** Automatically wraps, sizes, and positions English text within speech bubbles.
- **Concurrent Processing:** Processes up to three page images simultaneously through the browser extension.
- **Persistent Translation Cache:** Stores translations in SQLite to avoid redundant LLM requests.

## How It Works

Gensho transforms an original manhwa page into an English-translated image through a multi-stage computer vision and AI pipeline.

```text
              MANHWA PAGE
                   |
                   v
             IMAGE VALIDATION
                   |
                   v
             IMAGE DOWNSCALING
                   |
                   v
               PADDLEOCR
                   |
                   v
          TEXT DETECTION + BOXES
                   |
                   v
          TEXT GROUPING (OpenCV)
                   |
                   v
           TEXT CLASSIFICATION
                   |
          +--------+--------+
          |        |        |
       Dialogue Narration Sound Effects
          |        |        |
          +--------+        |
                   |        |
                   v        v
          CONTEXT-AWARE   PRESERVE
            TRANSLATION
                   |
                   v
            IMAGE INPAINTING
                   |
                   v
           ENGLISH TYPESETTING
                   |
                   v
            TRANSLATED IMAGE
                   |
                   v
            CHROME EXTENSION
                   |
                   v
          ORIGINAL IMAGE REPLACED
```

### 1. OCR and Text Detection

PaddleOCR identifies Korean text and returns recognition results, confidence scores, and bounding boxes.

Before OCR runs, large images are downscaled to a maximum width of 1,000 pixels by default. Detected coordinates are mapped back to the original image dimensions.

The OCR model is initialized once when the FastAPI application starts, avoiding repeated model initialization between requests.

### 2. Text Grouping and Classification

OCR typically returns individual text lines rather than complete speech bubbles. Gensho combines those detections into larger text regions.

- **Union-Find:** Groups nearby text lines based on vertical spacing and horizontal overlap.
- **Background Flatness Analysis:** Evaluates pixel consistency around detected text to help distinguish speech bubbles from text embedded in artwork.
- **Row Fragment Merging:** Recombines nearby fragments of larger narration captions.
- **Sound Effect Filtering:** Identifies stylized Korean lettering and excludes sound effects from translation and image modification.

This allows Gensho to distinguish dialogue and narration from sound effects that should remain untouched.

### 3. Context-Aware Translation

Gensho sends the grouped dialogue from an entire page to the selected LLM in a single request.

Translation prompts incorporate:

- Original Korean text and reading order.
- The original page image for visual context.
- Character information and relationships.
- Series-specific terminology and glossary hints.
- Translation guidelines for natural English dialogue.

The model considers surrounding dialogue and visual context to produce translations that preserve meaning, tone, and character voice.

Google Gemini is the default provider, with Anthropic Claude available as an alternative.

### 4. Image Reconstruction and Re-lettering

Once translations are generated, Gensho reconstructs the original page.

1. Identifies the original Korean lettering within each detected text region.
2. Uses OpenCV inpainting to remove the original characters.
3. Reconstructs the surrounding bubble background.
4. Calculates font size and line breaks based on available space.
5. Renders English text using Pillow with manga-style lettering.

The goal is to make translated dialogue look like it belongs in the original artwork rather than appearing as an external overlay.

---

## AI Series Research Agent

One of Gensho's core components is its LLM-powered series research agent.

Before translating a new series, users can enter its name in the extension popup and select **Research this series**.

The agent performs iterative web research to build a reusable translation profile containing:

| Profile Component | Purpose                                                         |
| ----------------- | --------------------------------------------------------------- |
| Characters        | Records character names, roles, and relationships               |
| Glossary          | Stores Korean slang, nicknames, and series-specific terminology |
| Summary           | Captures the series premise                                     |
| Dialogue Tone     | Records the tone and style of the series                        |

The agent uses model-driven tool calls to search for information, record findings, and determine when the profile is sufficiently complete.

Profiles are saved in SQLite and reused in subsequent translation requests.

Users can also manually edit glossary entries through the backend API. Manually maintained terms are protected from being overwritten by future research runs.

**Example:**

A Korean expression such as `아들` may have different contextual meanings depending on the series and characters.

Rather than relying exclusively on a literal dictionary translation, Gensho provides the LLM with the series glossary and character relationships to help produce contextually appropriate English.

---

## Performance Engineering

Several optimizations were implemented to improve processing speed and reduce unnecessary API requests.

| Optimization          | Implementation                           | Benefit                                           |
| --------------------- | ---------------------------------------- | ------------------------------------------------- |
| OCR Downscaling       | Resize large pages before PaddleOCR      | Reduces image processing workload                 |
| Concurrent Processing | Three simultaneous browser workers       | Improves overall batch throughput                 |
| Persistent Caching    | SQLite translation cache                 | Avoids repeated LLM requests                      |
| Model Fallback        | Configurable Gemini model fallback       | Handles rate limits and temporary model failures  |
| OCR Model Warmup      | Initializes PaddleOCR at backend startup | Avoids first-request initialization overhead      |
| Request Timeouts      | Configurable translation timeout         | Prevents indefinite waits on slow model responses |

### Translation Caching

Gensho generates a cache key using extracted text and the associated series profile.

When the same dialogue and series context are encountered again, the stored translation can be reused without another LLM request.

Changes to the series profile also change the cache key, preventing outdated translations from being reused after glossary updates.

---

## Tech Stack

| Layer                | Technologies                             |
| -------------------- | ---------------------------------------- |
| Backend              | Python, FastAPI                          |
| OCR                  | PaddleOCR                                |
| Computer Vision      | OpenCV, NumPy                            |
| Image Processing     | Pillow                                   |
| AI Translation       | Google Gemini API, Anthropic Claude API  |
| AI Research Agent    | LLM tool calling, web search             |
| Database             | SQLite                                   |
| Browser Extension    | JavaScript, Chrome Extension Manifest V3 |
| Development Frontend | React, TypeScript, Vite                  |

---

## Project Structure

```text
Gensho/
├── backend/
│   ├── main.py           # FastAPI application and OCR pipeline
│   ├── agent.py          # AI-powered series research agent
│   ├── translate.py      # LLM translation and prompt construction
│   ├── bubbles.py        # Text grouping and classification
│   ├── ocr_utils.py      # Image downscaling and coordinate mapping
│   ├── render.py         # Inpainting and English re-lettering
│   ├── db.py             # SQLite profiles and translation cache
│   ├── evaluate.py       # Performance benchmarking
│   └── glossary.json     # General translation glossary
│
├── gensho-extension/
│   ├── manifest.json     # Chrome Extension Manifest V3
│   ├── popup.html        # Extension popup interface
│   ├── popup.js          # Popup interactions
│   ├── background.js     # Backend communication
│   └── content.js        # Page detection and image replacement
│
├── frontend/             # React + TypeScript development frontend
├── docs/
│   ├── demo.mp4
│   └── gensho-before-after.png
│
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js (for the optional React development frontend)
- Google Chrome
- A Gemini API key or an Anthropic API key

### 1. Clone the Repository

```bash
git clone https://github.com/VivekThinks/Gensho.git
cd Gensho
```

### 2. Set Up the Python Backend

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file inside the `backend/` directory.

For Google Gemini:

```env
PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
```

For Anthropic Claude:

```env
PROVIDER=claude
ANTHROPIC_API_KEY=your_anthropic_api_key
```

If using Claude, install its optional SDK:

```bash
pip install anthropic
```

### 4. Start the Backend

From the repository root:

```bash
python -m uvicorn backend.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

The Korean OCR model is initialized when the application starts. The first startup may take longer while the model loads.

### 5. Install the Chrome Extension

1. Open `chrome://extensions` in Chrome.
2. Enable **Developer mode**.
3. Select **Load unpacked**.
4. Choose the `gensho-extension/` directory.

The extension is now installed.

### 6. Translate a Manhwa Page

1. Open a supported webtoon page in Chrome.
2. Click the Gensho extension icon.
3. Enter the series name.
4. Optionally select **Research this series** to generate a translation profile.
5. Select **Translate this page**.
6. Gensho detects and processes the loaded page images, replacing them with translated versions.

To restore the original images, open the extension popup and select **Show originals**.

For longer chapters, scroll to load additional images and run translation again to process newly loaded pages.

---

## Benchmarking

Gensho includes a benchmarking script at `backend/evaluate.py`.

The script measures:

- Individual page processing time.
- Mean, median, and 95th percentile latency.
- Total batch processing time.
- Failed requests.
- Bubble detection counts when manually labelled data is provided.

Run the benchmark from the repository root while the backend is running:

```bash
python backend/evaluate.py path/to/benchmark/pages --translate
```

To run with three concurrent workers:

```bash
python backend/evaluate.py path/to/benchmark/pages --translate --workers 3
```

To compare detected bubble counts against manually counted labels:

```bash
python backend/evaluate.py path/to/benchmark/pages --labels labels.json
```

Benchmark images are not included because they contain copyrighted manhwa content. Use your own collection of page images.

---

## Limitations

- Translation quality has not yet been formally evaluated using a manually reviewed dataset.
- Unusual speech bubble shapes and text embedded directly into artwork can cause incorrect grouping.
- Complex backgrounds may make text removal and reconstruction less accurate.
- Translation requests require an API key and may incur usage costs.
- OCR and translation performance vary depending on image resolution, text density, and model response times.
- The extension processes loaded images above its minimum size threshold. It does not automatically translate an entire chapter without user interaction.

---

## Roadmap

- [ ] Evaluate translation accuracy using a manually reviewed dataset.
- [ ] Improve detection and grouping of irregular speech bubbles.
- [ ] Introduce embedding-based glossary retrieval.
- [ ] Improve font selection and automatic text placement.
- [ ] Expand support to additional source languages.
- [ ] Improve chapter-level processing and translation progress reporting.

---

## Disclaimer

Gensho is an independent personal project designed to translate content users already have access to. It does not host, distribute, or provide copyrighted manhwa content.
