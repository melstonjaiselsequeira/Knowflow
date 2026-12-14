# Knowflow — Intelligent Student Assignment Evaluation Assistant

Knowflow (**EvalAI Studio**) is an explainable **Computer Vision (OCR)** and **Natural Language Processing (NLP)** web application that automates preliminary grading of student assignment answer sheets while keeping final marks strictly under faculty supervision.

---

## What Is Knowflow Used For?

Manually grading descriptive student assignments is slow, repetitive, and prone to inconsistent marking across large classes. Knowflow solves this by acting as a **transparent AI teaching assistant** for academic faculty and institutions:

- **Faster Grading Workflow:** Converts uploaded answer-sheet images or PDFs into structured text automatically and scores them against a defined marking rubric in seconds.
- **Fair, Consistent & Explainable Marks:** Awards marks strictly based on whether each required rubric concept is covered — never from opaque black-box similarity scores alone — and quotes the exact evidence from the student's answer.
- **Actionable Student Feedback:** Automatically generates personalized feedback listing what the student explained well, which rubric concepts were missed, and how to improve.
- **Human-in-the-Loop Faculty Control:** Every AI score is marked preliminary until a faculty member reviews, edits (if needed), approves, or rejects it — preserving both original AI marks and final faculty marks in a full SQLite audit trail.
- **Cohort Performance Analytics:** Helps instructors identify which rubric concepts students struggle with most, track score distributions, and export official PDF reports or CSV grade sheets.

---

## How It Works (End-to-End Pipeline)

```text
Answer Sheet (Image / PDF / Direct Text)
   │
   ▼
1. Automatic Image Preprocessing & OCR
   │  Grayscale, bilateral denoising, CLAHE contrast enhancement,
   │  text extraction (EasyOCR locally / Tesseract on low-RAM cloud)
   ▼
2. Structured Field Parsing & Question Matching
   │  Extracts Student ID, Question ID, and Answer Text;
   │  falls back to TF-IDF Cosine Similarity if Question ID is missing
   ▼
3. Domain-Aware NLP Preprocessing
   │  Cleans text, tokenizes, removes stopwords, lemmatizes
   │  (strictly preserves negations like "not", "never", "without")
   ▼
4. Rubric Concept Matching & Scoring
   │  Evaluates each rubric point via exact match, domain synonyms,
   │  fuzzy matching, negation checks, and semantic similarity
   ▼
5. Personalized Feedback & Faculty Supervision
   │  Generates constructive feedback, saves to SQLite, allows faculty
   │  overrides/approval with audit trail, and exports PDF / CSV reports
```

### Detailed Breakdown of Each Stage

1. **Input & Automatic OCR (`core/image_processing.py`, `core/ocr_engine.py`)**
   - Accepts **PNG, JPG, JPEG, WebP, and PDF** uploads (single or batch) as well as **Direct Text Entry** for digital submissions.
   - Automatically applies OpenCV grayscale conversion, bilateral noise reduction, and CLAHE contrast enhancement before running OCR.
   - Detects bounding boxes and per-region confidence scores, raising a warning whenever OCR confidence falls below the configured threshold.
   - Uses **EasyOCR (CPU)** locally and automatically switches to lightweight **Tesseract OCR** on resource-constrained cloud environments (such as Streamlit Community Cloud).

2. **Field Extraction & Question Identification (`core/text_extraction.py`, `core/question_identifier.py`)**
   - Parses `Student ID`, `Question ID`, `Question Text`, and `Student Answer` while correcting common OCR character confusions (e.g., `MCAO01` → `MCA001`).
   - If the Question ID is missing or unreadable, a **TF-IDF + Cosine Similarity** fallback matcher identifies the closest question from the Question Bank and prompts faculty confirmation.

3. **NLP Preprocessing & Multi-Method Comparison (`core/text_preprocessing.py`, `core/semantic_similarity.py`)**
   - Normalizes whitespace and punctuation, lemmatizes tokens, and extracts key technical phrases while preserving negation words (`not`, `no`, `never`, `without`) so negated statements never falsely earn marks.
   - Computes both **TF-IDF Cosine Similarity** (word + character n-grams) and **Semantic Similarity** (`all-MiniLM-L6-v2` SentenceTransformer with a fast offline Hybrid Synonym-Semantic fallback).

4. **Explainable Rubric Concept Evaluation (`core/concept_matcher.py`, `core/evaluation_engine.py`)**
   - Checks every expected rubric concept dynamically and labels it `Covered`, `Partially Covered`, `Missing`, or `Faculty Review Required`.
   - Recognizes domain equivalences (e.g., `"AI"` ↔ `"Artificial Intelligence"`, `"labelled training examples"` ↔ `"labelled data"`, `"removing noise"` ↔ `"noise removal"`) and uses semantic matching for custom faculty-added rubrics.
   - Filters out off-topic/irrelevant answers so accidental single-keyword mentions do not earn marks.
   - Sums concept marks to compute the preliminary score and classifies answer relevance (`Relevant`, `Partially relevant`, `Irrelevant`).

5. **Feedback, Faculty Review & Reporting (`core/feedback_generator.py`, `components/evaluation_card.py`, `services/report_service.py`)**
   - Produces tailored feedback summarizing covered concepts, missing concepts, and concrete improvement steps.
   - Faculty can edit OCR text, reassign Question ID, adjust individual rubric concept statuses/marks, override total marks, re-run AI grading, and **Approve / Reject** submissions.
   - Every review is logged in SQLite (`faculty_reviews` table) and can be exported as a formatted **PDF Evaluation Report** (ReportLab) or **CSV**.

---

## Application Pages

| Page | Purpose |
| :--- | :--- |
| **Dashboard** | 6 KPI metric cards, 6 interactive Plotly charts, recent evaluation table, and 1-click sample evaluation demo |
| **Evaluate Assignment** | Automated 3-step evaluation workflow for uploaded images/PDFs, dataset samples, batch grading, or direct text entry |
| **Evaluation History** | Search and filter past evaluations by Student ID, Question, Status, Score Range, and Date; reopen, edit, delete, or export CSV/PDF |
| **Question Bank** | Full CRUD management for faculty questions, subjects, maximum marks, and reference answers (synced with SQLite & CSV) |
| **Rubric Management** | Add, edit, and delete expected rubric concepts and point allocations per question with automatic max-marks alignment checks |
| **Analytics** | Deep-dive cohort analytics: question-wise averages, concept mastery, frequently missed concepts, and AI vs. Faculty score comparison |
| **Settings** | Configure OCR/NLP thresholds, OCR backend (`auto`, `easyocr`, `tesseract`, `paddleocr`), semantic model toggle, and database maintenance |

---

## Project Structure

```text
Knowflow/
├── app.py                        # Main Streamlit entry point and router
├── config.py                     # Paths, cloud-aware defaults, and dataset discovery
├── requirements.txt              # Python dependencies (CPU-only PyTorch & headless OpenCV)
├── packages.txt                  # Linux apt packages for Streamlit Cloud (libgl1, tesseract-ocr)
├── .streamlit/config.toml        # Minimal toolbar and clean sidebar navigation settings
├── assets/
│   ├── logo.png                  # Application logo
│   └── styles.css                # Custom SaaS styling
├── components/
│   ├── sidebar.py                # Custom left-aligned navigation & system status card
│   ├── metrics.py                # Hero banner and aligned 6-card KPI grid
│   ├── charts.py                 # Interactive Plotly visualizations
│   ├── evaluation_card.py        # Explainable evaluation report & faculty review panel
│   └── rubric_table.py           # Rubric concept breakdown table
├── core/
│   ├── image_processing.py       # OpenCV preprocessing, PDF rendering, bounding boxes
│   ├── ocr_engine.py             # EasyOCR / Tesseract / PaddleOCR pipeline
│   ├── text_extraction.py        # Student ID, Question ID, and answer text parser
│   ├── question_identifier.py    # Direct ID lookup + TF-IDF fallback matcher
│   ├── text_preprocessing.py     # Tokenization, negation-preserving stopword filter, lemmatization
│   ├── semantic_similarity.py    # TF-IDF, Cosine, and SentenceTransformer similarity
│   ├── concept_matcher.py        # Rubric concept matching, negation check & evidence extraction
│   ├── evaluation_engine.py      # Rubric scoring & relevance classification
│   ├── feedback_generator.py     # Personalized constructive feedback generator
│   └── validation_engine.py      # End-to-end benchmark validation engine
├── database/
│   ├── schema.sql                # SQLite schema (questions, rubrics, evaluations, concepts, reviews, settings)
│   └── database.py               # Auto-init, CSV seeding, and CRUD operations
├── pages/                        # 7 Streamlit application views
├── services/
│   ├── dataset_service.py        # Cached dataset loader & health diagnostics
│   ├── evaluation_service.py     # Cached model management & grading pipeline runner
│   └── report_service.py         # XML-safe ReportLab PDF generator & CSV exporter
├── data/                         # Reference questions, marking rubrics, and sample answer images
└── tests/                        # Pytest unit & integration tests
```

---

## Local Setup & Running

### 1. Create and Activate a Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Launch the Application
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser. On first launch, Knowflow automatically initializes SQLite (`database/evaluations.db`) and seeds the questions and marking rubrics from `data/`.

### 4. Run Tests
```powershell
pytest tests/ -v
```

---

## Free Deployment (Streamlit Community Cloud)

1. Push this repository to a **Public** GitHub repository (`.gitignore` already excludes `venv/`, `*.db`, and `logs/`).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect GitHub, and click **Create app**.
3. Select your repository, branch `main`, and main file `app.py` (Python `3.10` recommended in Advanced Settings).
4. Click **Deploy**. `packages.txt` automatically installs `tesseract-ocr` and `libgl1`, and `config.py` automatically selects memory-safe cloud defaults (`tesseract` OCR + Hybrid Synonym-Semantic fallback) so the app runs smoothly within free-tier RAM limits.
