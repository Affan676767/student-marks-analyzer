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


def test_section_analysis_custom_id():
    """Verify get_section_analysis works with custom ID column name."""
    df = pd.DataFrame({
        "Roll_Number": ["101", "102", "103"],
        "Student_Name": ["John", "Jane", "Jill"],
        "Section": ["A", "A", "B"],
        "Math": [85.0, 90.0, 75.0]
    })
    analyzer = MarksAnalyzer(df, subject_cols=["Math"], id_col="Roll_Number", name_col="Student_Name")
    section_df = analyzer.get_section_analysis()

    assert section_df is not None
    assert len(section_df) == 2
    assert "Student_Count" in section_df.columns
    sec_a = section_df[section_df["Section"] == "A"].iloc[0]
    assert sec_a["Student_Count"] == 2


def test_case_insensitive_student_lookup(sample_test_df):
    """Verify student lookup works with lower/upper cases and extra whitespace."""
    subjects = ["Math", "Physics", "Chemistry"]
    analyzer = MarksAnalyzer(sample_test_df, subject_cols=subjects)

    # Lowercase ID lookup with whitespace
    report_id = analyzer.get_student_report_card("  stu101  ")
    assert report_id is not None
    assert report_id["name"] == "Alice"

    # Lowercase Name lookup with whitespace
    report_name = analyzer.get_student_report_card("  alice ")
    assert report_name is not None
    assert report_name["id"] == "STU101"


def test_empty_dataframe_handling():
    """Verify analyzer gracefully handles empty DataFrames without exceptions."""
    empty_df = pd.DataFrame(columns=["Student_ID", "Name", "Math"])
    analyzer = MarksAnalyzer(empty_df, subject_cols=["Math"])

    kpis = analyzer.get_class_kpis()
    assert kpis["total_students"] == 0
    assert kpis["class_average"] == 0.0

    stats = analyzer.get_subject_statistics()
    assert len(stats) == 1
    assert stats.iloc[0]["Mean"] == 0.0

    outliers = analyzer.detect_outliers_zscore()
    assert outliers.empty

    report = analyzer.get_student_report_card("STU101")
    assert report is None

