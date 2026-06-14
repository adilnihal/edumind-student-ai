"""
api/main.py - EduMind FastAPI Service
Endpoints:
  GET  /health
  POST /analyze-answer   → NLP evaluate a student answer
  GET  /student/{id}     → Get student risk profile
  GET  /at-risk          → List all at-risk students
  GET  /class-summary    → Overall class performance
Run: uvicorn api.main:app --reload
"""
import os
import sys
import pandas as pd
import joblib
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_PROCESSED_DIR, MODELS_DIR
from src.nlp_analyzer import evaluate_answer_nlp

app = FastAPI(
    title="EduMind — Student Learning AI API",
    description="""
## EduMind API
AI-powered student performance prediction and NLP answer evaluation.

### Endpoints
- **POST /analyze-answer** — NLP evaluate a student's answer
- **GET /student/{id}** — Get student risk profile
- **GET /at-risk** — List all at-risk students
- **GET /class-summary** — Overall class performance
    """,
    version="1.0.0"
)

# ── Load data on startup ───────────────────────────────────────────────────────
features_df = None
model = None

@app.on_event("startup")
def load_data():
    global features_df, model
    features_path = os.path.join(DATA_PROCESSED_DIR, "student_features.csv")
    model_path = os.path.join(MODELS_DIR, "risk_model.pkl")
    if os.path.exists(features_path):
        features_df = pd.read_csv(features_path)
        print(f"✅ Loaded {len(features_df)} student profiles")
    else:
        print("⚠️  No student features found — run spark_analytics.py first")
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Risk model loaded")


# ── Schemas ───────────────────────────────────────────────────────────────────
class AnswerRequest(BaseModel):
    student_id: str
    subject: str
    question: str
    answer: str

    class Config:
        json_schema_extra = {"example": {
            "student_id": "STU0001",
            "subject": "Science",
            "question": "What is photosynthesis?",
            "answer": "Plants use sunlight and CO2 to make glucose and oxygen through chlorophyll."
        }}


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "data_loaded": features_df is not None,
        "total_students": len(features_df) if features_df is not None else 0,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.post("/analyze-answer")
def analyze_answer(req: AnswerRequest):
    """NLP evaluate a student's answer — instant feedback!"""
    result = evaluate_answer_nlp(req.answer, req.question)
    return {
        "student_id": req.student_id,
        "subject": req.subject,
        "question": req.question,
        "answer": req.answer,
        **result,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/student/{student_id}")
def get_student(student_id: str):
    """Get full risk profile for a student"""
    if features_df is None:
        raise HTTPException(503, "Data not loaded. Run spark_analytics.py first.")
    row = features_df[features_df["student_id"] == student_id]
    if row.empty:
        raise HTTPException(404, f"Student {student_id} not found")
    data = row.iloc[0].to_dict()
    data["risk_level"] = str(data.get("risk_level", "Unknown"))
    return data


@app.get("/at-risk")
def get_at_risk(limit: int = 20):
    """Get list of at-risk students — for teachers"""
    if features_df is None:
        raise HTTPException(503, "Data not loaded. Run spark_analytics.py first.")
    at_risk = features_df[features_df["at_risk"] == 1].copy()
    if "risk_probability" in at_risk.columns:
        at_risk = at_risk.sort_values("risk_probability", ascending=False)
    result = at_risk.head(limit)[[
        "student_id", "avg_score", "attendance_rate", "avg_nlp_score", "at_risk"
    ]].to_dict(orient="records")
    return {
        "total_at_risk": len(at_risk),
        "showing": len(result),
        "students": result
    }


@app.get("/class-summary")
def class_summary():
    """Overall class performance summary"""
    if features_df is None:
        raise HTTPException(503, "Data not loaded. Run spark_analytics.py first.")
    total = len(features_df)
    at_risk = int(features_df["at_risk"].sum())
    return {
        "total_students": total,
        "at_risk_students": at_risk,
        "safe_students": total - at_risk,
        "at_risk_percentage": round(at_risk / total * 100, 1),
        "class_avg_score": round(float(features_df["avg_score"].mean()), 1),
        "class_avg_attendance": round(float(features_df["attendance_rate"].mean()) * 100, 1),
        "class_avg_nlp_score": round(float(features_df["avg_nlp_score"].mean()), 1),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
