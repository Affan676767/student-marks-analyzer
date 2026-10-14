"""
Data Loader and Preprocessing Module
Handles synthetic dataset generation, CSV/Excel loading, schema validation, and missing value imputation.
"""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
import io


class DataLoader:
    """Handles ingestion, synthetic data generation, and cleaning for student marks datasets."""

    DEFAULT_SUBJECTS = ["Mathematics", "Physics", "Chemistry", "Computer_Science", "English"]

    @staticmethod
    def generate_sample_data(
        num_students: int = 120,
        random_seed: int = 42,
        include_edge_cases: bool = True
    ) -> pd.DataFrame:
        """
        Generates a realistic student academic dataset with realistic distributions,
        subject correlations, attendance metrics, and diverse demographics.
        """
        np.random.seed(random_seed)

        first_names = [
            "Aarav", "Ananya", "Rohan", "Priya", "Rahul", "Sneha", "Aditya", "Pooja",
            "Vikram", "Neha", "Arjun", "Kavya", "Siddharth", "Ishita", "Karan", "Tanvi",
            "Amit", "Divya", "Manish", "Riya", "Varun", "Shreya", "Naveen", "Meera",
            "Akash", "Swati", "Suresh", "Bhavna", "Gaurav", "Simran", "Deepak", "Anjali"
        ]
        last_names = [
            "Sharma", "Verma", "Gupta", "Malhotra", "Mehta", "Patel", "Reddy", "Nair",
            "Chopra", "Iyer", "Rao", "Joshi", "Bhatia", "Deshmukh", "Singhal", "Kumar",
            "Saxena", "Kapoor", "Agarwal", "Bose", "Menon", "Choudhury", "Das", "Pandey"
        ]

        # Generate unique IDs and Names
        student_ids = [f"STU{1001 + i}" for i in range(num_students)]
        names = [
            f"{np.random.choice(first_names)} {np.random.choice(last_names)}"
            for _ in range(num_students)
        ]
        genders = np.random.choice(["Male", "Female"], size=num_students, p=[0.52, 0.48])
        sections = np.random.choice(["Section A", "Section B", "Section C"], size=num_students, p=[0.35, 0.35, 0.30])

        # Realistic attendance with beta distribution skewed toward high attendance (70% - 98%)
        base_attendance = np.random.beta(a=7, b=2, size=num_students)
        attendance = np.clip(np.round(55 + base_attendance * 43, 1), 45.0, 100.0)

        # Generate correlated marks:
        # Latent academic aptitude factor
        academic_aptitude = np.random.normal(loc=0.0, scale=1.0, size=num_students)

        # Subjects with realistic means and standard deviations
        # Attendance has positive impact on marks (higher attendance -> higher expected mark)
        att_factor = (attendance - 75.0) / 25.0

        math = 68 + 14 * academic_aptitude + 4 * att_factor + np.random.normal(0, 7, size=num_students)
        physics = 65 + 13 * academic_aptitude + 3 * att_factor + 0.3 * (math - 68) + np.random.normal(0, 6, size=num_students)
        chemistry = 70 + 11 * academic_aptitude + 4 * att_factor + np.random.normal(0, 8, size=num_students)
        cs = 72 + 15 * academic_aptitude + 3 * att_factor + 0.25 * (math - 68) + np.random.normal(0, 7, size=num_students)
        english = 74 + 8 * academic_aptitude + 2 * att_factor + np.random.normal(0, 9, size=num_students)

        # Clip values strictly between 0 and 100 and round
        math = np.clip(np.round(math), 20, 100)
        physics = np.clip(np.round(physics), 20, 100)
        chemistry = np.clip(np.round(chemistry), 25, 100)
        cs = np.clip(np.round(cs), 20, 100)
        english = np.clip(np.round(english), 30, 100)

        df = pd.DataFrame({
            "Student_ID": student_ids,
            "Name": names,
            "Gender": genders,
            "Section": sections,
            "Attendance_Pct": attendance,
            "Mathematics": math,
            "Physics": physics,
            "Chemistry": chemistry,
            "Computer_Science": cs,
            "English": english
        })

        if include_edge_cases and num_students >= 10:
            # Introduce a top ranker with high marks
            df.loc[0, ["Mathematics", "Physics", "Chemistry", "Computer_Science", "English"]] = [98, 96, 95, 99, 94]
            df.loc[0, "Attendance_Pct"] = 97.5

            # Introduce a student needing academic intervention
            df.loc[1, ["Mathematics", "Physics", "Chemistry", "Computer_Science", "English"]] = [32, 28, 41, 35, 45]
            df.loc[1, "Attendance_Pct"] = 52.0

            # Introduce minor missing marks to showcase data cleaning/imputation
            df.loc[5, "Chemistry"] = np.nan
            df.loc[8, "Physics"] = np.nan

        return df

    @staticmethod
    def load_from_csv(file_or_path) -> pd.DataFrame:
        """Loads data from a CSV file path or file-like buffer."""
        return pd.read_csv(file_or_path)

    @staticmethod
    def load_from_excel(file_or_path, sheet_name=0) -> pd.DataFrame:
        """Loads data from an Excel file or buffer."""
        return pd.read_excel(file_or_path, sheet_name=sheet_name)

    @classmethod
    def clean_and_validate(
        cls,
        df: pd.DataFrame,
        subject_columns: Optional[List[str]] = None,
        impute_strategy: str = "mean"
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Cleans dataset, validates columns, handles missing values using NumPy/Pandas,
        and returns cleaned DataFrame along with metadata summary.
        """
        df_clean = df.copy()

        # Strip whitespace from column names and string cells
        df_clean.columns = df_clean.columns.str.strip()
        string_cols = df_clean.select_dtypes(include=["object", "string"]).columns
        for col in string_cols:
            df_clean[col] = df_clean[col].astype(str).str.strip()

        # Infer subject columns if not explicitly provided
        if not subject_columns:
            non_subject_names = {
                "student_id", "id", "roll_no", "rollno", "roll", "name", "student_name",
                "gender", "sex", "section", "class", "grade", "attendance", "attendance_pct",
                "attendance_percentage", "total", "average", "percentage", "gpa", "rank", "status"
            }
            subject_columns = [
                c for c in df_clean.columns
                if c.lower() not in non_subject_names
                and pd.api.types.is_numeric_dtype(df_clean[c])
            ]
            if not subject_columns:
                # Fallback: take all numeric columns except ID/Attendance
                subject_columns = [
                    c for c in df_clean.select_dtypes(include=[np.number]).columns
                    if "attendance" not in c.lower() and "id" not in c.lower()
                ]

        # Convert subject columns to numeric, coercing invalid values to NaN
        missing_counts_before = {}
        for subj in subject_columns:
            df_clean[subj] = pd.to_numeric(df_clean[subj], errors="coerce")
            missing_counts_before[subj] = int(df_clean[subj].isna().sum())

            # Impute missing values
            if df_clean[subj].isna().any():
                if impute_strategy == "mean":
                    fill_val = df_clean[subj].mean()
                elif impute_strategy == "median":
                    fill_val = df_clean[subj].median()
                elif impute_strategy == "zero":
                    fill_val = 0.0
                else:
                    fill_val = df_clean[subj].mean()
                df_clean[subj] = df_clean[subj].fillna(round(fill_val, 1))

            # Ensure marks are within 0 to 100
            df_clean[subj] = df_clean[subj].clip(lower=0.0, upper=100.0)

        # Standardize or infer ID and Name
        if "Student_ID" not in df_clean.columns:
            id_col = next((c for c in df_clean.columns if "id" in c.lower() or "roll" in c.lower()), None)
            if id_col:
                df_clean["Student_ID"] = df_clean[id_col].astype(str)
            else:
                df_clean["Student_ID"] = [f"STU{1001 + i}" for i in range(len(df_clean))]

        if "Name" not in df_clean.columns:
            name_col = next((c for c in df_clean.columns if "name" in c.lower()), None)
            if name_col:
                df_clean["Name"] = df_clean[name_col]
            else:
                df_clean["Name"] = [f"Student {i+1}" for i in range(len(df_clean))]

        # Ensure Attendance column exists or create default
        att_col = next((c for c in df_clean.columns if "attendance" in c.lower()), None)
        if att_col and att_col != "Attendance_Pct":
            df_clean["Attendance_Pct"] = pd.to_numeric(df_clean[att_col], errors="coerce").fillna(85.0)
        elif "Attendance_Pct" not in df_clean.columns:
            df_clean["Attendance_Pct"] = 85.0

        metadata = {
            "total_records": len(df_clean),
            "subjects_detected": subject_columns,
            "missing_values_imputed": missing_counts_before,
            "impute_strategy_used": impute_strategy,
        }

        return df_clean, metadata
