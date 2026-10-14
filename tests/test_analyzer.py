"""
Unit tests for MarksAnalyzer and DataLoader modules.
Demonstrates automated testing, verification of statistical formulas, and edge case handling.
"""

import pytest
import pandas as pd
import numpy as np
from src.analyzer import MarksAnalyzer
from src.data_loader import DataLoader


@pytest.fixture
def sample_test_df():
    """Provides a deterministic test DataFrame."""
    return pd.DataFrame({
        "Student_ID": ["STU101", "STU102", "STU103", "STU104"],
        "Name": ["Alice", "Bob", "Charlie", "David"],
        "Section": ["A", "A", "B", "B"],
        "Attendance_Pct": [95.0, 80.0, 60.0, 70.0],
        "Math": [90.0, 70.0, 30.0, 85.0],
        "Physics": [95.0, 65.0, 35.0, 80.0],
        "Chemistry": [85.0, 60.0, 50.0, 75.0]
    })


def test_vectorized_totals_and_percentage(sample_test_df):
    subjects = ["Math", "Physics", "Chemistry"]
    analyzer = MarksAnalyzer(sample_test_df, subject_cols=subjects, pass_mark=40.0)
    df = analyzer.processed_df

    # Alice: (90 + 95 + 85) = 270 / 300 = 90.0%
    alice_row = df[df["Student_ID"] == "STU101"].iloc[0]
    assert alice_row["Total_Marks"] == 270.0
    assert alice_row["Percentage"] == 90.0
    assert alice_row["Grade"] == "A+"
    assert alice_row["GPA"] == 10.0
    assert alice_row["Result_Status"] == "Passed"
    assert alice_row["Rank"] == 1


def test_pass_fail_criteria(sample_test_df):
    subjects = ["Math", "Physics", "Chemistry"]
    analyzer = MarksAnalyzer(sample_test_df, subject_cols=subjects, pass_mark=40.0)
    df = analyzer.processed_df

    # Charlie failed Math (30) and Physics (35)
    charlie_row = df[df["Student_ID"] == "STU103"].iloc[0]
    assert charlie_row["Result_Status"] == "Failed"
    assert charlie_row["Failed_Subject_Count"] == 2
    assert charlie_row["Academic_Risk"] == "High Risk"


def test_subject_statistics(sample_test_df):
    subjects = ["Math", "Physics", "Chemistry"]
    analyzer = MarksAnalyzer(sample_test_df, subject_cols=subjects, pass_mark=40.0)
    stats = analyzer.get_subject_statistics()

    assert len(stats) == 3
    assert set(stats["Subject_Key"]) == set(subjects)

    # Check Math Mean: (90 + 70 + 30 + 85) / 4 = 68.75
    math_row = stats[stats["Subject_Key"] == "Math"].iloc[0]
    assert math_row["Mean"] == 68.75
    assert math_row["Min"] == 30.0
    assert math_row["Max"] == 90.0
    assert math_row["Pass_Rate_Pct"] == 75.0  # 3 out of 4 passed


def test_zscore_outlier_detection():
    # Dataset with 1 strong outlier
    data = pd.DataFrame({
        "Student_ID": [f"S{i}" for i in range(20)],
        "Name": [f"Name {i}" for i in range(20)],
        "Math": [70, 71, 72, 69, 70, 71, 70, 68, 72, 71, 70, 69, 70, 72, 71, 70, 69, 71, 70, 10]  # 10 is an outlier
    })
    analyzer = MarksAnalyzer(data, subject_cols=["Math"], pass_mark=40.0)
    outliers = analyzer.detect_outliers_zscore(threshold=2.0)

    assert not outliers.empty
    assert "S19" in outliers["Student_ID"].values
    assert outliers.iloc[0]["Anomaly_Type"] == "Low Outlier"


def test_data_loader_imputation():
    raw_df = pd.DataFrame({
        "ID": ["1", "2", "3"],
        "Name": ["A", "B", "C"],
        "English": [80.0, np.nan, 90.0]
    })
    cleaned_df, meta = DataLoader.clean_and_validate(raw_df, subject_columns=["English"], impute_strategy="mean")

    assert not cleaned_df["English"].isna().any()
    # Mean of 80 and 90 is 85.0
    assert cleaned_df.loc[1, "English"] == 85.0
    assert meta["missing_values_imputed"]["English"] == 1


def test_student_report_card(sample_test_df):
    subjects = ["Math", "Physics", "Chemistry"]
    analyzer = MarksAnalyzer(sample_test_df, subject_cols=subjects)
    report = analyzer.get_student_report_card("STU101")

    assert report is not None
    assert report["name"] == "Alice"
    assert report["percentage"] == 90.0
    assert "Math" in report["student_scores"]
    assert report["best_subject"] is not None
