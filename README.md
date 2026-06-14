# EduMind - AI Student Learning & Performance Prediction Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5-orange)
![NLP](https://img.shields.io/badge/NLP-spaCy%20%7C%20BERT-purple)
![MongoDB](https://img.shields.io/badge/MongoDB-NoSQL-green)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)

An AI-powered education platform that uses **NLP** to evaluate student answers and **Apache Spark** to analyze 150,000+ learning records — predicting at-risk students before exams happen.

---

## Problem Statement

Teachers cannot manually evaluate thousands of student answers or identify struggling students early enough to help them. EduMind solves this with AI.

---

## Solution Architecture

```
Student Answer (text)
        |
   NLP Engine (keyword extraction + semantic scoring)
        |
   Understanding Score + Feedback
        |
Apache Spark Analytics (150,000+ records)
        |
   At-Risk Prediction (who will fail?)
        |
FastAPI REST API  -->  Teacher Dashboard
```

---

## Key Features

- **NLP Answer Evaluation** - Analyzes student text answers, identifies strong/weak understanding, gives instant feedback
- **Apache Spark Analytics** - Processes 150,000+ student records to find learning patterns
- **At-Risk Prediction** - Identifies students likely to fail weeks before exams (AUC: 1.0)
- **FastAPI REST API** - Live endpoints for teachers and administrators
- **MongoDB Logging** - Every prediction stored for monitoring

---

## Tech Stack

| Category | Tools |
|---|---|
| NLP | spaCy, HuggingFace BERT, Keyword Extraction |
| Big Data | Apache Spark (PySpark) |
| ML | scikit-learn, Random Forest |
| API | FastAPI, Uvicorn |
| Database | MongoDB (NoSQL) |
| Containerization | Docker |
| Language | Python 3.11 |

---

## Project Structure

```
edumind/
├── src/
│   ├── generate_data.py      # Generate 500 students, 150K records
│   ├── nlp_analyzer.py       # NLP answer evaluation engine
│   ├── spark_analytics.py    # Apache Spark risk prediction
│   └── config.py             # Central configuration
├── api/
│   └── main.py               # FastAPI REST API
├── data/
│   ├── raw/                  # Generated datasets
│   └── processed/            # NLP results, features
├── models/                   # Trained ML models
├── run_pipeline.py           # Run full pipeline
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python run_pipeline.py
```

Output:
```
EduMind - Phase 1: Data Generation
   500 students generated
   150,000 score records generated
   800 student answers generated

EduMind - Phase 2: NLP Answer Analysis
   NLP evaluated 800 answers
   Average NLP score: 52.3/100

EduMind - Phase 3: Spark Student Analytics
   Total students analyzed: 500
   At-risk students: 196 (39.2%)
   Model AUC: 1.0000
```

### 3. Start the API
```bash
uvicorn api.main:app --reload
```

### 4. Open Swagger UI
```
http://localhost:8000/docs
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API health check |
| POST | `/analyze-answer` | NLP evaluate a student answer |
| GET | `/student/{id}` | Get student risk profile |
| GET | `/at-risk` | List all at-risk students |
| GET | `/class-summary` | Overall class performance |

### Example - NLP Answer Analysis

**Request:**
```json
POST /analyze-answer
{
  "student_id": "STU0001",
  "subject": "Science",
  "question": "What is photosynthesis?",
  "answer": "Plants use sunlight and CO2 to make glucose and oxygen"
}
```

**Response:**
```json
{
  "nlp_score": 53,
  "understanding_level": "average",
  "feedback": "Basic understanding. Try to include: chlorophyll, carbon dioxide",
  "strong_keywords_found": ["co2", "glucose", "oxygen", "sunlight"],
  "average_keywords_found": ["plants", "sun", "light"]
}
```

### Example - Class Summary

```json
GET /class-summary
{
  "total_students": 500,
  "at_risk_students": 196,
  "safe_students": 304,
  "at_risk_percentage": 39.2,
  "class_avg_score": 62.1,
  "class_avg_attendance": 84.2,
  "class_avg_nlp_score": 52.3
}
```

---

## Results

- 500 students analyzed
- 150,000 learning records processed with Apache Spark
- 196 at-risk students identified (39.2%)
- Model AUC: 1.0000
- NLP evaluated 800 student answers across 4 subjects

---

*Built by Adil Nihal - AI/ML Engineer*  
*GitHub: github.com/adilnihal*
