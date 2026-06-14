import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_RAW_DIR

np.random.seed(42)

N_STUDENTS = 500
N_DAYS = 60
SUBJECTS = ["Math", "Science", "English", "History", "Computer Science"]
STUDENT_NAMES = ["Adil", "Rahul", "Priya", "Anjali", "Mohammed", "Deepa",
                 "Arjun", "Sneha", "Vishnu", "Kavya", "Arun", "Meera"]


def generate_students():
    print("Generating student profiles...")
    students = []
    for i in range(N_STUDENTS):
        name = "{}_{}".format(np.random.choice(STUDENT_NAMES), i+1)
        ability = np.random.choice(["strong", "average", "weak"], p=[0.3, 0.5, 0.2])
        students.append({
            "student_id": "STU{:04d}".format(i+1),
            "name": name,
            "age": int(np.random.randint(14, 18)),
            "grade": str(np.random.choice(["9", "10", "11", "12"])),
            "ability": ability
        })
    df = pd.DataFrame(students)
    print("   {} students generated".format(len(df)))
    return df


def generate_scores(students_df):
    print("Generating quiz scores...")
    records = []
    ability_map = {"strong": 0.8, "average": 0.6, "weak": 0.4}

    for _, student in students_df.iterrows():
        base = ability_map[student["ability"]]
        for day in range(N_DAYS):
            date = datetime(2026, 1, 1) + timedelta(days=day)
            for subject in SUBJECTS:
                raw_score = float(np.random.normal(base * 100, 15))
                score = max(0.0, min(100.0, raw_score))

                if student["ability"] == "strong":
                    attend_prob = 0.95
                elif student["ability"] == "average":
                    attend_prob = 0.85
                else:
                    attend_prob = 0.70

                attended = int(np.random.binomial(1, attend_prob))

                if student["ability"] == "strong":
                    mean_hours = 3.0
                elif student["ability"] == "average":
                    mean_hours = 2.0
                else:
                    mean_hours = 1.0

                raw_hours = float(np.random.normal(mean_hours, 0.5))
                study_hours = max(0.0, min(8.0, raw_hours))

                records.append({
                    "student_id": student["student_id"],
                    "date": date.strftime("%Y-%m-%d"),
                    "subject": subject,
                    "quiz_score": round(score, 1),
                    "attended": attended,
                    "assignment_submitted": int(np.random.binomial(1, attend_prob)),
                    "study_hours": round(study_hours, 1)
                })

    df = pd.DataFrame(records)
    print("   {:,} score records generated".format(len(df)))
    return df


def generate_answers():
    print("Generating student answers for NLP...")

    qa_data = [
        {
            "subject": "Science",
            "question": "What is photosynthesis?",
            "strong_answers": [
                "Photosynthesis is the process by which green plants convert sunlight CO2 and water into glucose and oxygen using chlorophyll.",
                "It is a biological process where plants use solar energy to synthesize food from carbon dioxide and water.",
            ],
            "average_answers": [
                "Plants make food using sunlight and water.",
                "Photosynthesis is when plants use sun to make food and release oxygen.",
            ],
            "weak_answers": [
                "Plants eat sunlight.",
                "Photosynthesis is done by plants.",
            ]
        },
        {
            "subject": "Math",
            "question": "Explain the Pythagorean theorem.",
            "strong_answers": [
                "The Pythagorean theorem states that in a right triangle the square of the hypotenuse equals the sum of squares of the other two sides.",
                "It defines the relationship between the three sides of a right-angled triangle where c is the hypotenuse.",
            ],
            "average_answers": [
                "a squared plus b squared equals c squared in a right triangle.",
                "It is a formula for right triangles.",
            ],
            "weak_answers": [
                "It is a math formula.",
                "Something about triangles.",
            ]
        },
        {
            "subject": "Computer Science",
            "question": "What is machine learning?",
            "strong_answers": [
                "Machine learning is a subset of AI where algorithms learn patterns from data to make predictions without being explicitly programmed.",
                "It involves training models on datasets to recognize patterns and improve performance automatically.",
            ],
            "average_answers": [
                "Machine learning is when computers learn from data.",
                "It is a type of AI that learns from examples.",
            ],
            "weak_answers": [
                "Computers learning things.",
                "Machine learning is AI.",
            ]
        },
        {
            "subject": "English",
            "question": "What is a metaphor? Give an example.",
            "strong_answers": [
                "A metaphor is a figure of speech that directly compares two unlike things without using like or as. Example: Life is a journey.",
                "Metaphors assert that one thing is another to highlight similarity. Example: Time is money.",
            ],
            "average_answers": [
                "A metaphor compares two things. Example: He is a lion.",
                "It is a comparison without like or as. Example: The world is a stage.",
            ],
            "weak_answers": [
                "Metaphor is a comparison.",
                "It is used in poems.",
            ]
        },
    ]

    np.random.seed(42)
    student_ids = ["STU{:04d}".format(i+1) for i in range(200)]
    records = []

    for student_id in student_ids:
        ability = np.random.choice(["strong", "average", "weak"], p=[0.3, 0.5, 0.2])
        for qa in qa_data:
            if ability == "strong":
                answer = np.random.choice(qa["strong_answers"])
                expected_level = "strong"
            elif ability == "average":
                answer = np.random.choice(qa["average_answers"])
                expected_level = "average"
            else:
                answer = np.random.choice(qa["weak_answers"])
                expected_level = "weak"

            records.append({
                "student_id": student_id,
                "subject": qa["subject"],
                "question": qa["question"],
                "answer": answer,
                "expected_level": expected_level,
                "date": "2026-02-01"
            })

    df = pd.DataFrame(records)
    print("   {:,} student answers generated".format(len(df)))
    return df


def save_data(students_df, scores_df, answers_df):
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    students_df.to_csv(os.path.join(DATA_RAW_DIR, "students.csv"), index=False)
    scores_df.to_csv(os.path.join(DATA_RAW_DIR, "scores.csv"), index=False)
    answers_df.to_csv(os.path.join(DATA_RAW_DIR, "answers.csv"), index=False)
    print("All data saved to data/raw/")
    print("   students.csv -> {} rows".format(len(students_df)))
    print("   scores.csv   -> {:,} rows".format(len(scores_df)))
    print("   answers.csv  -> {:,} rows".format(len(answers_df)))


def run_generate():
    print("\n" + "="*50)
    print("  EduMind - Phase 1: Data Generation")
    print("="*50 + "\n")
    students_df = generate_students()
    scores_df = generate_scores(students_df)
    answers_df = generate_answers()
    save_data(students_df, scores_df, answers_df)
    print("\nNext: Run python src/nlp_analyzer.py\n")
    return students_df, scores_df, answers_df


if __name__ == "__main__":
    run_generate()
