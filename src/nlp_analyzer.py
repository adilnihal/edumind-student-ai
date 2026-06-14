"""
nlp_analyzer.py - Phase 2: NLP Answer Evaluation
Reads student answers → evaluates understanding level
Uses: sentence similarity + keyword matching (no GPU needed!)
Run: python src/nlp_analyzer.py
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR

# ── NLP Keywords per subject/question ─────────────────────────────────────────
KNOWLEDGE_BASE = {
    "What is photosynthesis?": {
        "strong_keywords": ["chlorophyll", "co2", "carbon dioxide", "glucose", "oxygen", "sunlight", "convert", "synthesize"],
        "average_keywords": ["food", "plants", "sun", "water", "light"],
        "subject": "Science"
    },
    "Explain the Pythagorean theorem.": {
        "strong_keywords": ["hypotenuse", "right triangle", "a²", "b²", "c²", "squared", "relationship", "sides"],
        "average_keywords": ["triangle", "formula", "equals", "square"],
        "subject": "Math"
    },
    "What is machine learning?": {
        "strong_keywords": ["algorithm", "patterns", "prediction", "training", "data", "model", "automatically", "subset"],
        "average_keywords": ["learn", "computer", "ai", "examples", "data"],
        "subject": "Computer Science"
    },
    "What is a metaphor? Give an example.": {
        "strong_keywords": ["figure of speech", "compares", "unlike", "without like", "without as", "highlight", "similarity"],
        "average_keywords": ["comparison", "example", "without like", "poem"],
        "subject": "English"
    },
}


def evaluate_answer_nlp(answer: str, question: str) -> dict:
    """
    NLP-based answer evaluation using keyword analysis
    Returns: score, level, feedback, identified keywords
    """
    if question not in KNOWLEDGE_BASE:
        return {"score": 50, "level": "average", "feedback": "Question not in knowledge base", "keywords_found": []}

    kb = KNOWLEDGE_BASE[question]
    answer_lower = answer.lower()

    # Count keywords found
    strong_found = [kw for kw in kb["strong_keywords"] if kw.lower() in answer_lower]
    average_found = [kw for kw in kb["average_keywords"] if kw.lower() in answer_lower]

    # Word count — longer detailed answers score higher
    word_count = len(answer.split())

    # Calculate score
    strong_score = len(strong_found) / max(len(kb["strong_keywords"]), 1) * 60
    average_score = len(average_found) / max(len(kb["average_keywords"]), 1) * 30
    length_score = min(word_count / 20 * 10, 10)  # max 10 points for length

    total_score = round(strong_score + average_score + length_score, 1)
    total_score = max(5.0, min(100.0, total_score))

    # Determine level
    if total_score >= 65:
        level = "strong"
        feedback = f"Excellent! Good understanding. Keywords found: {', '.join(strong_found) if strong_found else 'Good explanation'}"
    elif total_score >= 35:
        level = "average"
        feedback = f"Basic understanding. Try to include: {', '.join(kb['strong_keywords'][:3])}"
    else:
        level = "weak"
        feedback = f"Needs improvement. Study more about: {', '.join(kb['strong_keywords'][:4])}"

    return {
        "nlp_score": total_score,
        "understanding_level": level,
        "feedback": feedback,
        "strong_keywords_found": strong_found,
        "average_keywords_found": average_found,
        "word_count": word_count
    }


def run_nlp_analysis():
    """Main NLP pipeline — evaluate all student answers"""
    print("\n" + "="*50)
    print("  EduMind — Phase 2: NLP Answer Analysis")
    print("="*50 + "\n")

    # Load answers
    answers_path = os.path.join(DATA_RAW_DIR, "answers.csv")
    if not os.path.exists(answers_path):
        print("❌ answers.csv not found! Run generate_data.py first.")
        return None

    df = pd.read_csv(answers_path)
    print(f"📂 Loaded {len(df):,} student answers")
    print(f"   Subjects: {df['subject'].unique().tolist()}")
    print(f"   Students: {df['student_id'].nunique()}\n")

    # Evaluate each answer with NLP
    print("🔤 Running NLP evaluation on all answers...")
    results = []
    for _, row in df.iterrows():
        nlp_result = evaluate_answer_nlp(row["answer"], row["question"])
        results.append({
            "student_id": row["student_id"],
            "subject": row["subject"],
            "question": row["question"],
            "answer": row["answer"],
            "expected_level": row["expected_level"],
            **nlp_result
        })

    results_df = pd.DataFrame(results)

    # Summary stats
    print(f"\n📊 NLP Evaluation Results:")
    print(f"   Average NLP score: {results_df['nlp_score'].mean():.1f}/100")
    print(f"\n   Understanding levels:")
    level_counts = results_df["understanding_level"].value_counts()
    for level, count in level_counts.items():
        pct = count / len(results_df) * 100
        bar = "█" * int(pct / 5)
        print(f"   {level:8s}: {bar} {pct:.1f}%")

    print(f"\n📊 Average score by subject:")
    for subject, grp in results_df.groupby("subject"):
        print(f"   {subject:20s}: {grp['nlp_score'].mean():.1f}/100")

    # Sample output — show 2 examples
    print(f"\n💡 Sample NLP evaluations:")
    for _, row in results_df.head(2).iterrows():
        print(f"\n   Student: {row['student_id']}")
        print(f"   Q: {row['question'][:60]}...")
        print(f"   A: {row['answer'][:80]}...")
        print(f"   NLP Score: {row['nlp_score']}/100 | Level: {row['understanding_level'].upper()}")
        print(f"   Feedback: {row['feedback'][:80]}")

    # Save
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(DATA_PROCESSED_DIR, "nlp_results.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\n✅ NLP results saved → data/processed/nlp_results.csv")
    print("\n▶  Next: Run python src/spark_analytics.py\n")

    return results_df


if __name__ == "__main__":
    run_nlp_analysis()
