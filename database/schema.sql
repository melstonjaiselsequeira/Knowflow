-- Schema for Intelligent Student Assignment Evaluation Assistant

CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    question TEXT NOT NULL,
    maximum_marks REAL NOT NULL DEFAULT 5.0,
    reference_answer TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rubrics (
    rubric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL,
    concept_or_expected_point TEXT NOT NULL,
    marks REAL NOT NULL DEFAULT 1.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (question_id) REFERENCES questions(question_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    subject TEXT,
    question_text TEXT,
    image_filename TEXT,
    ocr_raw_text TEXT,
    ocr_confidence REAL DEFAULT 0.0,
    student_answer TEXT NOT NULL,
    cleaned_answer TEXT,
    extracted_keywords TEXT,
    reference_answer TEXT,
    tfidf_similarity REAL DEFAULT 0.0,
    semantic_similarity REAL DEFAULT 0.0,
    combined_similarity REAL DEFAULT 0.0,
    answer_relevance TEXT DEFAULT 'Relevant',
    preliminary_marks REAL DEFAULT 0.0,
    final_marks REAL DEFAULT 0.0,
    maximum_marks REAL DEFAULT 5.0,
    percentage REAL DEFAULT 0.0,
    review_status TEXT DEFAULT 'Pending Review',
    feedback TEXT,
    faculty_comments TEXT,
    reviewed_by TEXT,
    reviewed_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (question_id) REFERENCES questions(question_id)
);

CREATE TABLE IF NOT EXISTS evaluation_concepts (
    concept_eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluation_id TEXT NOT NULL,
    rubric_id INTEGER,
    expected_concept TEXT NOT NULL,
    status TEXT NOT NULL,
    marks_awarded REAL NOT NULL DEFAULT 0.0,
    max_marks REAL NOT NULL DEFAULT 1.0,
    evidence TEXT,
    confidence REAL DEFAULT 0.0,
    faculty_override INTEGER DEFAULT 0,
    FOREIGN KEY (evaluation_id) REFERENCES evaluations(evaluation_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS faculty_reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluation_id TEXT NOT NULL,
    original_ai_marks REAL NOT NULL,
    final_faculty_marks REAL NOT NULL,
    previous_status TEXT,
    new_status TEXT NOT NULL,
    changes_summary TEXT,
    comments TEXT,
    reviewer_name TEXT DEFAULT 'Faculty Reviewer',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (evaluation_id) REFERENCES evaluations(evaluation_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS app_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
