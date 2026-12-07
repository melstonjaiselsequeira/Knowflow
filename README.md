# Intelligent Student Assignment Evaluation Assistant

An explainable **Computer Vision (OCR)** and **Natural Language Processing (NLP)** web application designed for academic faculty to automate preliminary evaluation of student assignment answer-sheet images while keeping final grading strictly under faculty supervision.

---

## 1. Key Features & Capabilities

1. **Automated Computer Vision & OCR Pipeline (`core/image_processing.py`, `core/ocr_engine.py`)**
   - Supports **PNG, JPG, JPEG, WebP, and PDF** answer-sheet uploads (single or batch).
   - Interactive image rotation (0°, 90°, 180°, 270°), margin cropping, grayscale conversion, bilateral noise reduction, **CLAHE** contrast enhancement, adaptive Gaussian thresholding, and document deskewing.
   - CPU-compatible **EasyOCR** engine with automatic fallback to local **PaddleOCR / Tesseract OCR** if offline.
   - Extracts bounding boxes, confidence scores, and triggers low-confidence warnings.

2. **Structured Field Parsing & Fallback Question Identification (`core/text_extraction.py`, `core/question_identifier.py`)**
   - Robustly extracts **Student ID** (`Student ID: MCA001`, `ID: MCA001`, `Student: MCA001`), **Question ID** (`Q1`, `Question 1`, `Question No. 1`), **Question Text**, and **Student Answer**.
   - If the Question ID is missing or unreadable, automatically runs a **TF-IDF + Cosine Similarity fallback matcher** against the faculty question bank and prompts faculty confirmation.

3. **Domain-Aware NLP Preprocessing (`core/text_preprocessing.py`)**
   - Lowercasing, punctuation cleaning, whitespace normalization, tokenization, stopword filtering, and lemmatization.
   - **Strictly preserves negation words** (`not`, `no`, `never`, `without`, `neither`) and technical domain terms/acronyms (`AI`, `NLP`, `CNN`, `ML`).

4. **Multi-Method Answer Comparison & Explainable Rubric Scoring (`core/semantic_similarity.py`, `core/concept_matcher.py`, `core/evaluation_engine.py`)**
   - Combines **TF-IDF Similarity**, **Cosine Similarity**, **Sentence Transformer Semantic Similarity** (`all-MiniLM-L6-v2` with instant offline synonym-semantic fallback), and **Rubric Concept Matching**.
   - Evaluates each rubric concept dynamically (`Covered`, `Partially Covered`, `Missing`, `Faculty Review Required`) with extracted student evidence quotes and confidence scores.
   - Recognizes semantic equivalences (`"AI"` ↔ `"Artificial Intelligence"`, `"labelled training examples"` ↔ `"labelled data"`, `"new inputs"` ↔ `"unseen inputs"`, `"removing noise"` ↔ `"noise removal"`, `"divides text"` ↔ `"splitting text"`).
   - Marks are awarded strictly from rubric concept coverage — never from raw similarity scores alone.

5. **Personalized Constructive Feedback & PDF/CSV Reports (`core/feedback_generator.py`, `services/report_service.py`)**
   - Generates tailored feedback highlighting strengths, concepts covered, concepts missing, and actionable improvement suggestions.
   - Exports professionally styled **PDF Evaluation Reports** (via ReportLab) and **CSV datasets**.

6. **Human-in-the-Loop Faculty Review & SQLite Persistence (`database/database.py`, `components/evaluation_card.py`)**
   - Every report displays: *"AI-generated preliminary evaluation — Faculty approval required."*
   - Faculty can edit OCR text, change Question ID, adjust individual rubric concept marks, override total marks, edit feedback, add audit comments, and **Approve / Reject / Mark Pending**.
   - Original AI preliminary marks and final faculty marks are stored separately in SQLite with a complete audit trail.

7. **Strict Anti-Leakage Dataset Benchmark Testing (`core/validation_engine.py`, `pages/dataset_testing.py`)**
   - Loads all 24 sample answer images from `data/answer_images/`, runs live OCR and Rubric Evaluation, and compares predictions against `student_answers.csv` **only after** predictions are generated.

---

## 2. Project Architecture

```text
intelligent_assignment_evaluator/
├── app.py                          # Main Streamlit application entry point
├── config.py                       # Centralized paths, thresholds, and auto-dataset discovery
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation & Windows setup guide
├── .gitignore
├── database/
│   ├── schema.sql                  # SQLite relational schema (5 tables)
│   └── database.py                 # Auto-init, CSV seeding, and CRUD operations
├── core/
│   ├── image_processing.py         # OpenCV preprocessing, deskewing, rotation, bounding boxes
│   ├── ocr_engine.py               # EasyOCR (CPU) + PaddleOCR/Tesseract fallback
│   ├── text_extraction.py          # Regex & state-machine parser for IDs, Question, Answer
│   ├── question_identifier.py      # Direct ID lookup + TF-IDF cosine fallback matcher
│   ├── text_preprocessing.py       # Tokenization, stopword removal (preserving negations), lemmatization
│   ├── semantic_similarity.py      # TF-IDF, Cosine, and SentenceTransformer semantic comparison
│   ├── concept_matcher.py          # Rubric concept equivalence, negation check & evidence extraction
│   ├── evaluation_engine.py        # Rubric scoring & relevance classification engine
│   ├── feedback_generator.py       # Rubric-driven constructive feedback generator
│   └── validation_engine.py        # 24-image benchmark validation suite
├── services/
│   ├── dataset_service.py          # Cached dataset loader & health diagnostics
│   ├── evaluation_service.py       # @st.cache_resource model management & pipeline runner
│   └── report_service.py           # ReportLab PDF generator & CSV exporter
├── pages/
│   ├── dashboard.py                # KPI cards, 6 Plotly charts, recent activity & quick demo seed
│   ├── evaluate_assignment.py      # Single & batch image upload, OCR editor, rubric grading
│   ├── evaluation_history.py       # Search, filter, reopen, edit, and export evaluations
│   ├── dataset_testing.py          # 24-image benchmark validation metrics & confusion matrix
│   ├── question_management.py      # Full CRUD for faculty Question Bank
│   ├── rubric_management.py        # Full CRUD for Question Marking Rubrics
│   ├── analytics.py                # Cohort analytics, missing concepts, AI vs Faculty comparison
│   └── settings.py                 # Threshold sliders, OCR engine selector, DB maintenance
├── components/
│   ├── sidebar.py                  # Custom SaaS sidebar navigation & status widget
│   ├── metrics.py                  # Hero banners & KPI cards
│   ├── charts.py                   # Interactive Plotly visualizations
│   ├── evaluation_card.py          # Explainable report card & faculty review form
│   └── rubric_table.py             # HTML rubric concept breakdown table
├── assets/
│   ├── logo.png                    # Application logo
│   └── styles.css                  # Custom SaaS styling
├── data/
│   ├── questions.csv               # 8 faculty reference questions
│   ├── marking_rubric.csv          # 40 rubric concepts (5 per question)
│   ├── student_answers.csv         # 24 benchmark validation records (used for testing only)
│   └── answer_images/              # 24 student answer-sheet PNG images
├── reports/                        # Generated PDF/CSV reports directory
└── tests/
    ├── test_ocr.py                 # OCR & text extraction unit tests
    ├── test_rubric.py              # Rubric & concept matching unit tests
    ├── test_evaluation.py          # Evaluation engine, DB & PDF export unit tests
    └── test_dataset_validation.py  # Benchmark validation pipeline unit tests
```

---

## 3. Windows Installation & Execution Instructions

### Step 1: Open Command Prompt or PowerShell
Navigate to the project directory:
```powershell
cd c:\MCA\Project\intelligent_assignment_evaluator
```

### Step 2: Create and Activate a Virtual Environment (Optional if using system Python)
```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Run the Application
```powershell
streamlit run app.py
```
The application will launch automatically in your browser at `http://localhost:8501`.

### Step 5: Run Unit Tests
```powershell
pytest tests/ -v
```

---

## 4. Windows Troubleshooting Guide

- **Python Version**: Compatible with Python **3.10, 3.11, and 3.12** on Windows.
- **EasyOCR & PyTorch on CPU**: The application initializes EasyOCR with `gpu=False` so no NVIDIA GPU or CUDA toolkit is required. On first run, EasyOCR downloads lightweight craft/English recognition weights (`~80 MB`). If running without internet access, the OCR engine automatically falls back to local **PaddleOCR** or **Tesseract OCR**.
- **Sentence Transformers Offline Fallback**: When `sentence-transformers` (`all-MiniLM-L6-v2`) cannot connect to HuggingFace Hub, the application automatically switches to its built-in **Hybrid Synonym-Semantic TF-IDF Fallback Mode** without crashing. You can also toggle this in **Settings**.
- **NLTK Data**: If `wordnet` or `stopwords` corpora are not pre-downloaded and the machine is offline, `core/text_preprocessing.py` automatically uses its deterministic built-in stopword set (preserving negations) and domain morphological lemmatizer.
- **Port Conflict**: If port `8501` is busy, run `streamlit run app.py --server.port 8505`.
- **Missing Dataset Files**: `config.py` automatically checks `data/` and falls back to copying or extracting from `Downloads\MCA_Assignment_Evaluation_Dataset` if needed.
