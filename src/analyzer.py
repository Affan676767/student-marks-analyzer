"""
Student Marks Analyzer Core Engine
Implements comprehensive statistical analysis, vectorized calculations,
grading models, outlier detection, and risk diagnosis using NumPy and Pandas.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd


class MarksAnalyzer:
    """Core analytics engine leveraging vectorized NumPy arrays and Pandas DataFrames."""

    GRADE_SCALE = [
        (90.0, 100.0, "A+", 10.0, "Outstanding"),
        (80.0, 89.99, "A", 9.0, "Excellent"),
        (70.0, 79.99, "B", 8.0, "Very Good"),
        (60.0, 69.99, "C", 7.0, "Good"),
        (50.0, 59.99, "D", 6.0, "Satisfactory"),
        (40.0, 49.99, "E", 5.0, "Pass"),
        (0.0, 39.99, "F", 0.0, "Fail")
    ]

    def __init__(
        self,
        df: pd.DataFrame,
        subject_cols: List[str],
        pass_mark: float = 40.0,
        id_col: str = "Student_ID",
        name_col: str = "Name"
    ):
        """
        Initializes the analyzer with the student dataframe and subject parameters.
        """
        self.raw_df = df.copy()
        self.subject_cols = subject_cols
        self.pass_mark = float(pass_mark)
        self.id_col = id_col
        self.name_col = name_col
        self.processed_df = self._process_dataset()

    def _process_dataset(self) -> pd.DataFrame:
        """
        Executes vectorized transformations across marks, calculates totals,
        percentages, GPA, letter grades, pass/fail status, and student rankings.
        """
        df = self.raw_df.copy()

        if df.empty or not self.subject_cols:
            for col in ["Total_Marks", "Percentage", "GPA", "Rank", "Percentile_Rank", "Risk_Score"]:
                df[col] = pd.Series(dtype=float)
            for col in ["Grade", "Result_Status", "Academic_Risk"]:
                df[col] = pd.Series(dtype=str)
            df["Failed_Subject_Count"] = pd.Series(dtype=int)
            return df

        marks_matrix = df[self.subject_cols].to_numpy(dtype=float)

        # 1. Vectorized aggregate computations using NumPy
        total_marks = np.sum(marks_matrix, axis=1)
        max_possible = len(self.subject_cols) * 100.0
        percentage = (total_marks / max_possible) * 100.0 if max_possible > 0 else np.zeros_like(total_marks)

        rounded_total = np.round(total_marks, 2)
        rounded_pct = np.round(percentage, 2)
        df["Total_Marks"] = rounded_total
        df["Percentage"] = rounded_pct

        # 2. Vectorized Grade & GPA mapping via np.select
        conditions = [
            (rounded_pct >= 90.0),
            (rounded_pct >= 80.0) & (rounded_pct < 90.0),
            (rounded_pct >= 70.0) & (rounded_pct < 80.0),
            (rounded_pct >= 60.0) & (rounded_pct < 70.0),
            (rounded_pct >= 50.0) & (rounded_pct < 60.0),
            (rounded_pct >= 40.0) & (rounded_pct < 50.0),
            (rounded_pct < 40.0)
        ]
        grade_choices = ["A+", "A", "B", "C", "D", "E", "F"]
        gpa_choices = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 0.0]

        df["Grade"] = np.select(conditions, grade_choices, default="F")
        df["GPA"] = np.select(conditions, gpa_choices, default=0.0)

        # 3. Pass / Fail Evaluation across all individual subjects
        # Student passes overall if and only if EVERY subject >= pass_mark
        subject_pass_matrix = marks_matrix >= self.pass_mark
        failed_count_per_student = np.sum(~subject_pass_matrix, axis=1)
        df["Failed_Subject_Count"] = failed_count_per_student
        df["Result_Status"] = np.where(failed_count_per_student == 0, "Passed", "Failed")

        # 4. Dense and Min Ranking using Pandas
        df["Rank"] = df["Percentage"].rank(method="min", ascending=False).astype(int)

        # 5. Percentile Rank (Vectorized NumPy computation via searchsorted)
        all_percentages = df["Percentage"].to_numpy()
        if len(all_percentages) > 0:
            sorted_pcts = np.sort(all_percentages)
            percentile_ranks = (np.searchsorted(sorted_pcts, all_percentages, side="left") / len(all_percentages)) * 100.0
        else:
            percentile_ranks = np.array([], dtype=float)
        df["Percentile_Rank"] = np.round(percentile_ranks, 1)

        # 6. Academic Risk Classification
        # Factors: Failed subjects, low attendance (<75%), low overall percentage
        att_col = "Attendance_Pct" if "Attendance_Pct" in df.columns else None
        if att_col:
            att_vals = np.nan_to_num(df[att_col].to_numpy(dtype=float), nan=85.0)
        else:
            att_vals = np.full(len(df), 85.0)

        risk_scores = (
            (failed_count_per_student * 35.0) +
            (np.where(att_vals < 75.0, (75.0 - att_vals) * 1.5, 0.0)) +
            (np.where(rounded_pct < 50.0, (50.0 - rounded_pct) * 1.2, 0.0))
        )
        df["Risk_Score"] = np.round(np.clip(risk_scores, 0, 100), 1)

        risk_conditions = [
            (df["Risk_Score"] >= 40.0) | (df["Failed_Subject_Count"] >= 2),
            (df["Risk_Score"] >= 20.0) | (df["Failed_Subject_Count"] == 1) | (att_vals < 70.0),
        ]
        risk_labels = ["High Risk", "Moderate Risk"]
        df["Academic_Risk"] = np.select(risk_conditions, risk_labels, default="Low / On-Track")

        return df

    def get_class_kpis(self) -> Dict[str, Any]:
        """Calculates headline KPI metrics for the executive overview."""
        df = self.processed_df
        total_students = len(df)
        passed_students = int(np.sum(df["Result_Status"] == "Passed")) if total_students > 0 else 0
        failed_students = total_students - passed_students
        pass_percentage = (passed_students / total_students) * 100.0 if total_students > 0 else 0.0

        percentages = df["Percentage"].to_numpy() if total_students > 0 else np.array([])
        class_average = float(np.mean(percentages)) if total_students > 0 else 0.0
        class_median = float(np.median(percentages)) if total_students > 0 else 0.0
        class_std = float(np.std(percentages, ddof=1)) if total_students > 1 else 0.0
        highest_score = float(np.max(percentages)) if total_students > 0 else 0.0
        lowest_score = float(np.min(percentages)) if total_students > 0 else 0.0

        top_name = "N/A"
        top_score = 0.0
        if total_students > 0:
            top_student = df.sort_values(by="Percentage", ascending=False).iloc[0]
            top_name = str(top_student.get(self.name_col, "N/A"))
            top_score = float(top_student.get("Percentage", 0.0))

        high_risk_count = int(np.sum(df["Academic_Risk"] == "High Risk")) if total_students > 0 else 0

        return {
            "total_students": total_students,
            "passed_students": passed_students,
            "failed_students": failed_students,
            "pass_percentage": round(pass_percentage, 1),
            "class_average": round(class_average, 2),
            "class_median": round(class_median, 2),
            "class_std": round(class_std, 2),
            "highest_score": round(highest_score, 2),
            "lowest_score": round(lowest_score, 2),
            "top_student_name": top_name,
            "top_student_score": round(top_score, 2),
            "high_risk_count": high_risk_count,
        }

    def get_subject_statistics(self) -> pd.DataFrame:
        """
        Computes detailed statistical metrics per subject using NumPy.
        Includes Mean, Median, Std Dev, Variance, IQR, Skewness, Min, Max, and Pass Rate.
        """
        stats_list = []
        for subj in self.subject_cols:
            if subj not in self.processed_df.columns:
                continue

            arr = self.processed_df[subj].to_numpy(dtype=float)
            n = len(arr)

            if n == 0:
                stats_list.append({
                    "Subject": subj.replace("_", " "),
                    "Subject_Key": subj,
                    "Mean": 0.0, "Median": 0.0, "Std_Dev": 0.0, "Variance": 0.0,
                    "Min": 0.0, "Max": 0.0, "Range": 0.0,
                    "Q1 (25%)": 0.0, "Q3 (75%)": 0.0, "IQR": 0.0,
                    "Skewness": 0.0, "Pass_Rate_Pct": 0.0, "Difficulty_Index": 0.0
                })
                continue

            mean_val = float(np.mean(arr))
            median_val = float(np.median(arr))
            std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
            var_val = float(np.var(arr, ddof=1)) if n > 1 else 0.0
            min_val = float(np.min(arr))
            max_val = float(np.max(arr))
            range_val = max_val - min_val

            q25 = float(np.percentile(arr, 25))
            q75 = float(np.percentile(arr, 75))
            iqr = q75 - q25

            # Sample skewness calculation via NumPy
            if n >= 3 and std_val > 0:
                skew_val = float((np.mean((arr - mean_val) ** 3)) / (std_val ** 3))
            else:
                skew_val = 0.0

            pass_count = np.sum(arr >= self.pass_mark)
            pass_rate = (pass_count / n) * 100.0 if n > 0 else 0.0

            # Difficulty Score (higher score = harder subject):
            # Lower average and higher failure rate yields higher difficulty index
            difficulty_score = (100.0 - mean_val) * 0.6 + (100.0 - pass_rate) * 0.4

            stats_list.append({
                "Subject": subj.replace("_", " "),
                "Subject_Key": subj,
                "Mean": round(mean_val, 2),
                "Median": round(median_val, 2),
                "Std_Dev": round(std_val, 2),
                "Variance": round(var_val, 2),
                "Min": round(min_val, 1),
                "Max": round(max_val, 1),
                "Range": round(range_val, 1),
                "Q1 (25%)": round(q25, 1),
                "Q3 (75%)": round(q75, 1),
                "IQR": round(iqr, 1),
                "Skewness": round(skew_val, 2),
                "Pass_Rate_Pct": round(pass_rate, 1),
                "Difficulty_Index": round(difficulty_score, 1)
            })

        if not stats_list:
            return pd.DataFrame(columns=[
                "Subject", "Subject_Key", "Mean", "Median", "Std_Dev", "Variance",
                "Min", "Max", "Range", "Q1 (25%)", "Q3 (75%)", "IQR", "Skewness",
                "Pass_Rate_Pct", "Difficulty_Index"
            ])

        stats_df = pd.DataFrame(stats_list)
        return stats_df.sort_values(by="Difficulty_Index", ascending=False)

    def detect_outliers_zscore(self, threshold: float = 2.0) -> pd.DataFrame:
        """
        Detects statistical anomalies across marks using NumPy Z-scores.
        Z = (X - mu) / sigma
        """
        outlier_records = []
        for subj in self.subject_cols:
            if subj not in self.processed_df.columns:
                continue

            arr = self.processed_df[subj].to_numpy(dtype=float)
            if len(arr) <= 1:
                continue

            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=1))
            if std == 0:
                continue

            z_scores = (arr - mean) / std

            outlier_indices = np.where(np.abs(z_scores) >= threshold)[0]
            for idx in outlier_indices:
                row = self.processed_df.iloc[idx]
                outlier_records.append({
                    "Student_ID": row.get(self.id_col, f"STU_{idx+1}"),
                    "Name": row.get(self.name_col, f"Student {idx+1}"),
                    "Subject": subj.replace("_", " "),
                    "Score": float(row[subj]),
                    "Subject_Mean": round(mean, 1),
                    "Z_Score": round(float(z_scores[idx]), 2),
                    "Anomaly_Type": "High Outlier" if z_scores[idx] > 0 else "Low Outlier"
                })

        return pd.DataFrame(outlier_records)

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Computes Pearson correlation matrix between subjects and attendance."""
        cols = [c for c in self.subject_cols if c in self.processed_df.columns]
        if "Attendance_Pct" in self.processed_df.columns:
            cols.append("Attendance_Pct")
        if not cols:
            return pd.DataFrame()

        corr = self.processed_df[cols].corr(numeric_only=True)
        return np.round(corr, 3).fillna(0.0)

    def get_section_analysis(self) -> Optional[pd.DataFrame]:
        """Groups data by Section if available and returns comparative aggregations."""
        if "Section" not in self.processed_df.columns or self.processed_df.empty:
            return None

        count_col = self.id_col if self.id_col in self.processed_df.columns else "Percentage"

        grouped = self.processed_df.groupby("Section", observed=False).agg(
            Student_Count=(count_col, "count"),
            Average_Percentage=("Percentage", lambda x: round(float(np.mean(x)), 2)),
            Median_Percentage=("Percentage", lambda x: round(float(np.median(x)), 2)),
            Pass_Percentage=("Result_Status", lambda x: round(float(np.mean(x == "Passed") * 100), 1)),
            Highest_Percentage=("Percentage", lambda x: round(float(np.max(x)), 2)),
            High_Risk_Count=("Academic_Risk", lambda x: int(np.sum(x == "High Risk")))
        ).reset_index()

        return grouped

    def get_student_report_card(self, identifier: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves detailed individualized diagnostics and comparative analysis for a student.
        """
        if self.processed_df.empty:
            return None

        norm_target = str(identifier).strip().lower()
        id_match = (
            self.processed_df[self.id_col].astype(str).str.strip().str.lower() == norm_target
            if self.id_col in self.processed_df.columns
            else pd.Series(False, index=self.processed_df.index)
        )
        name_match = (
            self.processed_df[self.name_col].astype(str).str.strip().str.lower() == norm_target
            if self.name_col in self.processed_df.columns
            else pd.Series(False, index=self.processed_df.index)
        )

        match = self.processed_df[id_match | name_match]
        if match.empty:
            return None

        student = match.iloc[0]
        student_scores = {}
        class_averages = {}
        subject_z_scores = {}

        for subj in self.subject_cols:
            if subj not in self.processed_df.columns:
                continue

            score = float(student[subj])
            mean = float(np.mean(self.processed_df[subj]))
            std = float(np.std(self.processed_df[subj], ddof=1)) if len(self.processed_df) > 1 else 1.0
            z = (score - mean) / std if std > 0 else 0.0

            student_scores[subj.replace("_", " ")] = score
            class_averages[subj.replace("_", " ")] = round(mean, 1)
            subject_z_scores[subj.replace("_", " ")] = round(z, 2)

        # Identify relative strength and weakness
        sorted_by_z = sorted(subject_z_scores.items(), key=lambda item: item[1], reverse=True)
        best_subject = sorted_by_z[0][0] if sorted_by_z else "N/A"
        weakest_subject = sorted_by_z[-1][0] if sorted_by_z else "N/A"

        return {
            "id": student.get(self.id_col, "N/A"),
            "name": student.get(self.name_col, "N/A"),
            "section": student.get("Section", "N/A"),
            "gender": student.get("Gender", "N/A"),
            "attendance": student.get("Attendance_Pct", "N/A"),
            "total_marks": student["Total_Marks"],
            "percentage": student["Percentage"],
            "grade": student["Grade"],
            "gpa": student["GPA"],
            "rank": int(student["Rank"]),
            "percentile": student["Percentile_Rank"],
            "status": student["Result_Status"],
            "academic_risk": student["Academic_Risk"],
            "risk_score": student["Risk_Score"],
            "student_scores": student_scores,
            "class_averages": class_averages,
            "subject_z_scores": subject_z_scores,
            "best_subject": best_subject,
            "weakest_subject": weakest_subject
        }
