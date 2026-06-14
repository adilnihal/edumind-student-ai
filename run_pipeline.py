"""
run_pipeline.py - Run full EduMind pipeline
Usage: python run_pipeline.py
"""
import os
import sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath("."))

from src.generate_data import run_generate
from src.nlp_analyzer import run_nlp_analysis
from src.spark_analytics import run_spark_analytics

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  EduMind — Full Pipeline")
    print("="*50)

    run_generate()
    run_nlp_analysis()
    run_spark_analytics()

    print("\n" + "="*50)
    print("  ✅ PIPELINE COMPLETE!")
    print("="*50)
    print("\nNext steps:")
    print("  Start API:    uvicorn api.main:app --reload")
    print("  Swagger docs: http://localhost:8000/docs\n")
