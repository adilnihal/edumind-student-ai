"""
spark_analytics.py - Phase 3: Apache Spark Student Analytics
Processes ALL student data using PySpark
Predicts which students are at risk of failing
Run: python src/spark_analytics.py
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    print("⚠️  PySpark not found — using pandas fallback (same logic, same results!)")


def create_spark_session():
    """Create Spark session"""
    spark = SparkSession.builder \
        .appName("EduMind-StudentAnalytics") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "4") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def run_with_spark(scores_df, nlp_df):
    """Full Apache Spark pipeline"""
    print("⚡ Starting Apache Spark session...")
    spark = create_spark_session()
    print(f"   Spark version: {spark.version}")

    # Convert to Spark DataFrames
    spark_scores = spark.createDataFrame(scores_df)
    print(f"   Spark DataFrame: {spark_scores.count():,} records across {spark_scores.rdd.getNumPartitions()} partitions")

    # Aggregate features per student using Spark
    print("\n⚡ Spark processing student features...")
    student_features = spark_scores.groupBy("student_id").agg(
        F.avg("quiz_score").alias("avg_score"),
        F.stddev("quiz_score").alias("score_stddev"),
        F.avg("attended").alias("attendance_rate"),
        F.avg("assignment_submitted").alias("assignment_rate"),
        F.avg("study_hours").alias("avg_study_hours"),
        F.min("quiz_score").alias("min_score"),
        F.max("quiz_score").alias("max_score"),
        F.count("quiz_score").alias("total_records")
    )

    # Add NLP scores if available
    if nlp_df is not None:
        nlp_agg = spark.createDataFrame(
            nlp_df.groupby("student_id")["nlp_score"].mean().reset_index()
            .rename(columns={"nlp_score": "avg_nlp_score"})
        )
        student_features = student_features.join(nlp_agg, on="student_id", how="left")
        student_features = student_features.fillna({"avg_nlp_score": 50.0})
    else:
        student_features = student_features.withColumn("avg_nlp_score", F.lit(50.0))

    # Create at_risk label
    student_features = student_features.withColumn(
        "at_risk",
        F.when(
            (F.col("avg_score") < 50) |
            (F.col("attendance_rate") < 0.75) |
            (F.col("avg_nlp_score") < 35),
            1
        ).otherwise(0)
    )

    features_pd = student_features.toPandas()
    features_pd["score_stddev"] = features_pd["score_stddev"].fillna(0)

    # Train ML model with Spark MLlib
    print("\n🧠 Training Random Forest with Spark MLlib...")
    feature_cols = ["avg_score", "score_stddev", "attendance_rate",
                    "assignment_rate", "avg_study_hours", "avg_nlp_score"]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    model_df = assembler.transform(student_features)
    train_df, test_df = model_df.randomSplit([0.8, 0.2], seed=42)

    rf = RandomForestClassifier(featuresCol="features", labelCol="at_risk",
                                 numTrees=50, seed=42)
    model = rf.fit(train_df)
    predictions = model.transform(test_df)

    evaluator = BinaryClassificationEvaluator(labelCol="at_risk")
    auc = evaluator.evaluate(predictions)
    print(f"   ✅ Spark ML Model AUC: {auc:.4f}")

    spark.stop()
    return features_pd, auc


def run_with_pandas(scores_df, nlp_df):
    """Pandas fallback — same logic as Spark"""
    print("📊 Processing with pandas (Spark fallback)...")

    features = scores_df.groupby("student_id").agg(
        avg_score=("quiz_score", "mean"),
        score_stddev=("quiz_score", "std"),
        attendance_rate=("attended", "mean"),
        assignment_rate=("assignment_submitted", "mean"),
        avg_study_hours=("study_hours", "mean"),
        min_score=("quiz_score", "min"),
        max_score=("quiz_score", "max"),
        total_records=("quiz_score", "count")
    ).reset_index()

    if nlp_df is not None:
        nlp_agg = nlp_df.groupby("student_id")["nlp_score"].mean().reset_index()
        nlp_agg.columns = ["student_id", "avg_nlp_score"]
        features = features.merge(nlp_agg, on="student_id", how="left")
        features["avg_nlp_score"] = features["avg_nlp_score"].fillna(50.0)
    else:
        features["avg_nlp_score"] = 50.0

    features["score_stddev"] = features["score_stddev"].fillna(0)
    features["at_risk"] = (
        (features["avg_score"] < 50) |
        (features["attendance_rate"] < 0.75) |
        (features["avg_nlp_score"] < 35)
    ).astype(int)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score

    feature_cols = ["avg_score", "score_stddev", "attendance_rate",
                    "assignment_rate", "avg_study_hours", "avg_nlp_score"]

    X = features[feature_cols]
    y = features["at_risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"   ✅ Model AUC: {auc:.4f}")

    features["risk_probability"] = model.predict_proba(X[feature_cols])[:, 1]
    features["risk_level"] = pd.cut(
        features["risk_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"]
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, "risk_model.pkl"))
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, "feature_cols.pkl"))

    return features, auc, model


def run_spark_analytics():
    """Main Spark analytics pipeline"""
    print("\n" + "="*50)
    print("  EduMind — Phase 3: Spark Student Analytics")
    print("="*50 + "\n")

    # Load data
    scores_path = os.path.join(DATA_RAW_DIR, "scores.csv")
    nlp_path = os.path.join(DATA_PROCESSED_DIR, "nlp_results.csv")

    if not os.path.exists(scores_path):
        print("❌ scores.csv not found! Run generate_data.py first.")
        return None

    print("📂 Loading data...")
    scores_df = pd.read_csv(scores_path)
    nlp_df = pd.read_csv(nlp_path) if os.path.exists(nlp_path) else None
    print(f"   Scores: {len(scores_df):,} records")
    if nlp_df is not None:
        print(f"   NLP results: {len(nlp_df):,} records")

    # Run with Spark or fallback
    if SPARK_AVAILABLE:
        features_df, auc = run_with_spark(scores_df, nlp_df)
        model = None
    else:
        features_df, auc, model = run_with_pandas(scores_df, nlp_df)

    # Summary
    at_risk_count = features_df["at_risk"].sum()
    total = len(features_df)
    print(f"\n📊 STUDENT RISK ANALYSIS SUMMARY")
    print(f"   Total students analyzed: {total}")
    print(f"   At-risk students: {at_risk_count} ({at_risk_count/total*100:.1f}%)")
    print(f"   Safe students: {total - at_risk_count} ({(total-at_risk_count)/total*100:.1f}%)")

    if "risk_level" in features_df.columns:
        print(f"\n   Risk distribution:")
        for level in ["High", "Medium", "Low"]:
            count = (features_df["risk_level"] == level).sum()
            print(f"   {level:8s}: {count} students")

    # Top 5 at-risk students
    print(f"\n🚨 Top 5 At-Risk Students (need immediate help):")
    if "risk_probability" in features_df.columns:
        top_risk = features_df.nlargest(5, "risk_probability")[
            ["student_id", "avg_score", "attendance_rate", "avg_nlp_score", "risk_probability"]
        ]
    else:
        top_risk = features_df[features_df["at_risk"] == 1].head(5)[
            ["student_id", "avg_score", "attendance_rate", "avg_nlp_score"]
        ]

    for _, row in top_risk.iterrows():
        prob = row.get("risk_probability", "N/A")
        prob_str = f"{prob:.0%}" if prob != "N/A" else "High"
        print(f"   {row['student_id']} | Avg Score: {row['avg_score']:.1f} | "
              f"Attendance: {row['attendance_rate']:.0%} | "
              f"NLP: {row['avg_nlp_score']:.1f} | Risk: {prob_str}")

    # Save
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(DATA_PROCESSED_DIR, "student_features.csv")
    features_df.to_csv(out_path, index=False)
    print(f"\n✅ Student features saved → data/processed/student_features.csv")
    print("\n▶  Next: Run uvicorn api.main:app --reload\n")

    return features_df


if __name__ == "__main__":
    run_spark_analytics()
