"""
Visualization Module using Plotly
Generates interactive, responsive data visualisations for the Student Marks Analyser.
"""

from typing import List, Dict, Any, Optional
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


class Visualizer:
    """Creates modern, publication-ready Plotly visualizations for academic analytics."""

    COLOR_PALETTE = {
        "primary": "#4F46E5",     # Indigo
        "secondary": "#06B6D4",   # Cyan
        "success": "#10B981",     # Emerald
        "warning": "#F59E0B",     # Amber
        "danger": "#EF4444",      # Rose
        "dark": "#1E293B",        # Slate dark
        "light_gray": "#F1F5F9",  # Slate 100
    }

    GRADE_COLORS = {
        "A+": "#10B981",
        "A": "#059669",
        "B": "#0284C7",
        "C": "#6366F1",
        "D": "#EAB308",
        "E": "#F97316",
        "F": "#EF4444",
    }

    @staticmethod
    def plot_grade_distribution(df: pd.DataFrame) -> go.Figure:
        """Donut and Bar chart of student grade distribution."""
        grade_order = ["A+", "A", "B", "C", "D", "E", "F"]
        counts = df["Grade"].value_counts().reindex(grade_order, fill_value=0).reset_index()
        counts.columns = ["Grade", "Count"]
        counts["Percentage"] = np.round((counts["Count"] / len(df)) * 100, 1)

        colors = [Visualizer.GRADE_COLORS.get(g, "#64748B") for g in counts["Grade"]]

        fig = go.Figure(data=[
            go.Bar(
                x=counts["Grade"],
                y=counts["Count"],
                text=[f"{c} ({p}%)" if c > 0 else "" for c, p in zip(counts["Count"], counts["Percentage"])],
                textposition="auto",
                marker=dict(color=colors, line=dict(color="#ffffff", width=1.5)),
                hovertemplate="<b>Grade: %{x}</b><br>Students: %{y}<br>Share: %{text}<extra></extra>"
            )
        ])
        fig.update_layout(
            title="<b>Grade Distribution Breakdown</b>",
            xaxis_title="Letter Grade",
            yaxis_title="Number of Students",
            template="plotly_white",
            margin=dict(l=20, r=20, t=50, b=20),
            height=380
        )
        return fig

    @staticmethod
    def plot_subject_boxplots(df: pd.DataFrame, subject_cols: List[str]) -> go.Figure:
        """Box and whisker plots comparing distributions and spreads across all subjects."""
        melted = df.melt(
            id_vars=["Student_ID"],
            value_vars=subject_cols,
            var_name="Subject",
            value_name="Marks"
        )
        melted["Subject"] = melted["Subject"].str.replace("_", " ")

        fig = px.box(
            melted,
            x="Subject",
            y="Marks",
            color="Subject",
            points="outliers",
            color_discrete_sequence=px.colors.qualitative.Prism,
            title="<b>Subject Marks Spread & Dispersion (Box & Whisker)</b>"
        )
        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            margin=dict(l=20, r=20, t=50, b=20),
            yaxis=dict(range=[0, 105], title="Marks (out of 100)"),
            height=400
        )
        return fig

    @staticmethod
    def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
        """Interactive correlation heatmap between subjects and attendance."""
        display_names = [c.replace("_", " ") for c in corr_df.columns]

        fig = go.Figure(data=go.Heatmap(
            z=corr_df.values,
            x=display_names,
            y=display_names,
            colorscale="Tealgrn",
            zmin=-1.0,
            zmax=1.0,
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            textfont={"size": 12},
            hoverongaps=False
        ))
        fig.update_layout(
            title="<b>Inter-Subject & Attendance Correlation Matrix</b>",
            template="plotly_white",
            margin=dict(l=20, r=20, t=50, b=20),
            height=430
        )
        return fig

    @staticmethod
    def plot_marks_vs_attendance(df: pd.DataFrame) -> go.Figure:
        """Scatter plot correlating attendance percentage with overall marks."""
        att_col = "Attendance_Pct" if "Attendance_Pct" in df.columns else None
        if not att_col:
            return go.Figure()

        fig = px.scatter(
            df,
            x="Attendance_Pct",
            y="Percentage",
            color="Grade",
            color_discrete_map=Visualizer.GRADE_COLORS,
            hover_name="Name",
            hover_data={"Student_ID": True, "Result_Status": True, "Attendance_Pct": ":.1f", "Percentage": ":.1f"},
            trendline="ols",
            title="<b>Attendance vs. Academic Performance Correlation</b>",
            labels={"Attendance_Pct": "Attendance Percentage (%)", "Percentage": "Overall Percentage (%)"}
        )
        fig.update_layout(
            template="plotly_white",
            margin=dict(l=20, r=20, t=50, b=20),
            height=420
        )
        return fig

    @staticmethod
    def plot_student_radar(
        student_scores: Dict[str, float],
        class_averages: Dict[str, float],
        student_name: str
    ) -> go.Figure:
        """Radar / Spider chart comparing an individual student's marks against the class average."""
        categories = list(student_scores.keys())
        student_vals = list(student_scores.values())
        class_vals = [class_averages.get(cat, 0.0) for cat in categories]

        # Close loop for radar
        categories_closed = categories + [categories[0]]
        student_vals_closed = student_vals + [student_vals[0]]
        class_vals_closed = class_vals + [class_vals[0]]

        fig = go.Figure()

        # Class average trace
        fig.add_trace(go.Scatterpolar(
            r=class_vals_closed,
            theta=categories_closed,
            fill='toself',
            name='Class Average',
            fillcolor='rgba(100, 116, 139, 0.2)',
            line=dict(color='#64748B', dash='dash', width=2)
        ))

        # Student trace
        fig.add_trace(go.Scatterpolar(
            r=student_vals_closed,
            theta=categories_closed,
            fill='toself',
            name=student_name,
            fillcolor='rgba(79, 70, 229, 0.3)',
            line=dict(color='#4F46E5', width=3)
        ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            title=f"<b>Competency Radar: {student_name} vs Class Benchmark</b>",
            template="plotly_white",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
            margin=dict(l=30, r=30, t=50, b=50),
            height=440
        )
        return fig

    @staticmethod
    def plot_difficulty_ranking(subject_stats_df: pd.DataFrame) -> go.Figure:
        """Bar chart illustrating Subject Difficulty Index."""
        df_sorted = subject_stats_df.sort_values(by="Difficulty_Index", ascending=True)

        fig = px.bar(
            df_sorted,
            x="Difficulty_Index",
            y="Subject",
            orientation="h",
            color="Difficulty_Index",
            color_continuous_scale="Reds",
            text="Difficulty_Index",
            title="<b>Subject Difficulty Index (Higher = More Challenging)</b>",
            labels={"Difficulty_Index": "Difficulty Score (0-100)"}
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_white",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=50, b=20),
            height=350
        )
        return fig

    @staticmethod
    def plot_risk_distribution(df: pd.DataFrame) -> go.Figure:
        """Donut chart showing student academic risk categorization."""
        risk_counts = df["Academic_Risk"].value_counts().reset_index()
        risk_counts.columns = ["Risk_Level", "Count"]

        risk_color_map = {
            "Low / On-Track": "#10B981",
            "Moderate Risk": "#F59E0B",
            "High Risk": "#EF4444"
        }
        colors = [risk_color_map.get(r, "#64748B") for r in risk_counts["Risk_Level"]]

        fig = go.Figure(data=[
            go.Pie(
                labels=risk_counts["Risk_Level"],
                values=risk_counts["Count"],
                hole=0.45,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
                textinfo="label+percent+value"
            )
        ])
        fig.update_layout(
            title="<b>Student Academic Risk Assessment</b>",
            template="plotly_white",
            margin=dict(l=20, r=20, t=50, b=20),
            height=350
        )
        return fig
