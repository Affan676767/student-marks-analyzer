"""
Student Marks Analysing System
Interactive Streamlit Dashboard
Leverages NumPy and Pandas for comprehensive academic performance analytics.
"""

import io
import streamlit as st
import pandas as pd
import numpy as np

from src.data_loader import DataLoader
from src.analyzer import MarksAnalyzer
from src.visualizer import Visualizer

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Student Marks Analyser | Academic Intelligence System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MODERN CUSTOM CSS ---
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #ffffff;
        border-radius: 12px;
        padding: 1.25rem 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0.2rem 0;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        margin-top: 0.25rem;
    }
    .badge-success { background: #dcfce7; color: #15803d; }
    .badge-warning { background: #fef3c7; color: #b45309; }
    .badge-danger { background: #fee2e2; color: #b91c1c; }
    .badge-info { background: #e0e7ff; color: #4338ca; }
    
    /* Header Banner */
    .hero-header {
        background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 50%, #06b6d4 100%);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(79, 70, 229, 0.2);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0;
        color: white;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.9;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    
    /* Report Card Badge */
    .profile-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 1.25rem;
    }
</style>
""", unsafe_allow_html=True)


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1434030216411-0b793f4b4173?w=600&auto=format&fit=crop&q=80", use_container_width=True)
    st.title("⚙️ System Controls")
    
    data_source = st.radio(
        "Data Ingestion Mode",
        ["Demo Dataset (120 Students)", "Upload CSV / Excel", "Generate Benchmark Data"],
        index=0
    )
    
    # Load dataset according to selection
    raw_df = None
    if data_source == "Demo Dataset (120 Students)":
        try:
            raw_df = pd.read_csv("data/sample_students.csv")
        except Exception:
            raw_df = DataLoader.generate_sample_data(120, random_seed=42)
            
    elif data_source == "Upload CSV / Excel":
        uploaded_file = st.file_uploader("Upload Marks Sheet", type=["csv", "xlsx"])
        if uploaded_file is not None:
            if uploaded_file.name.endswith(".csv"):
                raw_df = pd.read_csv(uploaded_file)
            else:
                raw_df = pd.read_excel(uploaded_file)
        else:
            st.info("Upload your spreadsheet to analyze, or switch back to the demo dataset.")
            st.stop()
            
    elif data_source == "Generate Benchmark Data":
        gen_students = st.slider("Number of Students", min_value=20, max_value=500, value=150, step=10)
        gen_seed = st.number_input("Random Seed", value=42, step=1)
        raw_df = DataLoader.generate_sample_data(gen_students, random_seed=gen_seed)

    st.markdown("---")
    st.subheader("📊 Analytics Parameters")
    pass_mark = st.slider("Passing Cutoff Mark", min_value=30.0, max_value=60.0, value=40.0, step=1.0)
    impute_strategy = st.selectbox("Missing Marks Imputation", ["mean", "median", "zero"], index=0)
    z_threshold = st.slider("Outlier Z-Score Threshold", min_value=1.5, max_value=3.0, value=2.0, step=0.1)

# Ensure data is present
if raw_df is None or raw_df.empty:
    st.error("No valid dataset available to process.")
    st.stop()

# --- PREPROCESSING & CLEANING ---
cleaned_df, validation_meta = DataLoader.clean_and_validate(
    raw_df,
    impute_strategy=impute_strategy
)
subject_cols = validation_meta["subjects_detected"]

if not subject_cols:
    st.error("No numeric subject mark columns could be detected in the provided dataset.")
    st.stop()

# Initialize Analytics Engine
analyzer = MarksAnalyzer(
    df=cleaned_df,
    subject_cols=subject_cols,
    pass_mark=pass_mark
)
processed_df = analyzer.processed_df

# --- SIDEBAR FILTERS ---
with st.sidebar:
    st.markdown("---")
    st.subheader("🔍 Filters")
    
    sections = ["All"]
    if "Section" in processed_df.columns:
        sections += sorted(list(processed_df["Section"].dropna().unique()))
    selected_section = st.selectbox("Filter by Section", sections)

    genders = ["All"]
    if "Gender" in processed_df.columns:
        genders += sorted(list(processed_df["Gender"].dropna().unique()))
    selected_gender = st.selectbox("Filter by Gender", genders)

    risk_levels = ["All"] + list(processed_df["Academic_Risk"].unique())
    selected_risk = st.selectbox("Filter by Academic Risk", risk_levels)

# Apply Filters
filtered_df = processed_df.copy()
if selected_section != "All":
    filtered_df = filtered_df[filtered_df["Section"] == selected_section]
if selected_gender != "All":
    filtered_df = filtered_df[filtered_df["Gender"] == selected_gender]
if selected_risk != "All":
    filtered_df = filtered_df[filtered_df["Academic_Risk"] == selected_risk]

# --- HERO BANNER ---
st.markdown("""
<div class="hero-header">
    <h1 class="hero-title">🎓 Student Marks Analysing System</h1>
    <p class="hero-subtitle">Production-grade academic intelligence, vectorized statistical modelling, and early intervention engine powered by NumPy & Pandas.</p>
</div>
""", unsafe_allow_html=True)

# --- KPI METRICS SUMMARY BAR ---
kpis = analyzer.get_class_kpis()
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Enrolled Students</div>
        <div class="metric-value">{kpis['total_students']}</div>
        <span class="metric-badge badge-info">{len(subject_cols)} Subjects</span>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Class Average</div>
        <div class="metric-value">{kpis['class_average']}%</div>
        <span class="metric-badge badge-info">Median: {kpis['class_median']}%</span>
    </div>
    """, unsafe_allow_html=True)

with c3:
    pass_badge = "badge-success" if kpis['pass_percentage'] >= 75 else "badge-warning"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Pass Percentage</div>
        <div class="metric-value">{kpis['pass_percentage']}%</div>
        <span class="metric-badge {pass_badge}">{kpis['passed_students']} Passed / {kpis['failed_students']} Failed</span>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Top Performer</div>
        <div class="metric-value">{kpis['top_student_score']}%</div>
        <span class="metric-badge badge-success">{kpis['top_student_name']}</span>
    </div>
    """, unsafe_allow_html=True)

with c5:
    risk_badge = "badge-danger" if kpis['high_risk_count'] > 0 else "badge-success"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">High-Risk Alerts</div>
        <div class="metric-value">{kpis['high_risk_count']}</div>
        <span class="metric-badge {risk_badge}">Requires Support</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- TABS NAVIGATION ---
tab_overview, tab_subjects, tab_correlations, tab_student, tab_risk, tab_outliers, tab_data = st.tabs([
    "📊 Class Overview",
    "📚 Subject Analytics",
    "🔗 Correlations & Trends",
    "🎓 Student 360° Profile",
    "⚠️ Academic Risk Radar",
    "🔍 Outlier Inspector",
    "📁 Data Studio & Export"
])

# ==========================================
# TAB 1: CLASS OVERVIEW
# ==========================================
with tab_overview:
    col_chart1, col_chart2 = st.columns([1, 1])
    
    with col_chart1:
        st.plotly_chart(Visualizer.plot_grade_distribution(filtered_df), use_container_width=True)
    
    with col_chart2:
        st.plotly_chart(Visualizer.plot_risk_distribution(filtered_df), use_container_width=True)

    # Section Aggregations
    section_summary = analyzer.get_section_analysis()
    if section_summary is not None and len(section_summary) > 1:
        st.subheader("🏫 Section-Wise Performance Benchmarks")
        st.dataframe(section_summary, use_container_width=True, hide_index=True)


# ==========================================
# TAB 2: SUBJECT ANALYTICS
# ==========================================
with tab_subjects:
    st.subheader("📚 Subject Performance & Difficulty Breakdown")
    subject_stats = analyzer.get_subject_statistics()
    
    col_sub1, col_sub2 = st.columns([1.1, 0.9])
    with col_sub1:
        st.plotly_chart(Visualizer.plot_subject_boxplots(filtered_df, subject_cols), use_container_width=True)
    with col_sub2:
        st.plotly_chart(Visualizer.plot_difficulty_ranking(subject_stats), use_container_width=True)

    st.markdown("#### 🔬 Detailed Statistical Metrics Table (Calculated with NumPy)")
    st.dataframe(
        subject_stats[[
            "Subject", "Mean", "Median", "Std_Dev", "Variance", "Min", "Max", "Range", "IQR", "Skewness", "Pass_Rate_Pct", "Difficulty_Index"
        ]],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 3: CORRELATIONS & ATTENDANCE
# ==========================================
with tab_correlations:
    st.subheader("🔗 Pearson Correlation Matrix & Performance Influences")
    corr_df = analyzer.get_correlation_matrix()
    
    col_cor1, col_cor2 = st.columns([1, 1])
    with col_cor1:
        st.plotly_chart(Visualizer.plot_correlation_heatmap(corr_df), use_container_width=True)
    with col_cor2:
        st.plotly_chart(Visualizer.plot_marks_vs_attendance(filtered_df), use_container_width=True)
        
    st.info("💡 **Statistical Insight:** An attendance correlation coefficient *r > 0.5* highlights a statistically significant relationship between lecture attendance and overall marks attainment.")


# ==========================================
# TAB 4: INDIVIDUAL STUDENT 360° PROFILE
# ==========================================
with tab_student:
    st.subheader("🎓 Student 360° Diagnostic Report Card")
    
    student_options = [f"{row['Student_ID']} - {row['Name']}" for _, row in filtered_df.iterrows()]
    if not student_options:
        st.warning("No students match the selected filter criteria.")
    else:
        selected_option = st.selectbox("Select Student to Inspect", student_options)
        selected_id = selected_option.split(" - ")[0]
        
        report = analyzer.get_student_report_card(selected_id)
        if report:
            # Student Banner
            col_b1, col_b2, col_b3, col_b4 = st.columns(4)
            with col_b1:
                st.metric("Overall Percentage", f"{report['percentage']}%", f"Grade: {report['grade']}")
            with col_b2:
                st.metric("Class Standing", f"Rank #{report['rank']}", f"{report['percentile']}th Percentile")
            with col_b3:
                st.metric("Cumulative GPA", f"{report['gpa']} / 10.0", report['status'])
            with col_b4:
                st.metric("Academic Standing", report['academic_risk'], f"Risk Score: {report['risk_score']}")

            col_radar, col_breakdown = st.columns([1.1, 0.9])
            with col_radar:
                st.plotly_chart(
                    Visualizer.plot_student_radar(
                        report["student_scores"],
                        report["class_averages"],
                        report["name"]
                    ),
                    use_container_width=True
                )
            with col_breakdown:
                st.markdown("#### 📋 Subject Score Diagnostics")
                diag_data = []
                for subj, score in report["student_scores"].items():
                    class_avg = report["class_averages"].get(subj, 0.0)
                    z = report["subject_z_scores"].get(subj, 0.0)
                    diff = score - class_avg
                    diag_data.append({
                        "Subject": subj,
                        "Marks": score,
                        "Class Mean": class_avg,
                        "Deviation": f"{'+' if diff >= 0 else ''}{diff:.1f}",
                        "Z-Score": z,
                        "Status": "Passed" if score >= pass_mark else "Failed"
                    })
                st.dataframe(pd.DataFrame(diag_data), use_container_width=True, hide_index=True)
                
                st.success(f"🌟 **Key Academic Strength:** Top relative performance in **{report['best_subject']}**.")
                if report['weakest_subject'] != report['best_subject']:
                    st.warning(f"🎯 **Growth & Tutoring Focus:** Opportunity for progress in **{report['weakest_subject']}**.")


# ==========================================
# TAB 5: ACADEMIC RISK RADAR
# ==========================================
with tab_risk:
    st.subheader("⚠️ Academic Intervention & Early Warning Radar")
    st.markdown("Identifies students at risk based on multi-factor analysis: failing grades, attendance below 75%, and bottom percentile thresholds.")
    
    at_risk_df = filtered_df[filtered_df["Academic_Risk"].isin(["High Risk", "Moderate Risk"])].sort_values(
        by="Risk_Score", ascending=False
    )
    
    r_col1, r_col2, r_col3 = st.columns(3)
    with r_col1:
        st.metric("High Risk (Urgent Action)", int(np.sum(filtered_df["Academic_Risk"] == "High Risk")))
    with r_col2:
        st.metric("Moderate Risk (Monitor)", int(np.sum(filtered_df["Academic_Risk"] == "Moderate Risk")))
    with r_col3:
        low_att_count = int(np.sum(filtered_df["Attendance_Pct"] < 75.0)) if "Attendance_Pct" in filtered_df.columns else 0
        st.metric("Low Attendance (<75%)", low_att_count)

    if not at_risk_df.empty:
        display_cols = ["Student_ID", "Name", "Percentage", "Grade", "Failed_Subject_Count", "Risk_Score", "Academic_Risk"]
        if "Section" in at_risk_df.columns:
            display_cols.insert(2, "Section")
        if "Attendance_Pct" in at_risk_df.columns:
            display_cols.insert(3, "Attendance_Pct")
            
        st.dataframe(at_risk_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.success("🎉 All students in the current view are currently performing within safe academic benchmarks!")


# ==========================================
# TAB 6: OUTLIER INSPECTOR
# ==========================================
with tab_outliers:
    st.subheader(f"🔍 Statistical Anomaly Detection (NumPy Z-Score >= {z_threshold})")
    st.markdown("Highlights statistically exceptional positive scores or severe drops that deviate significantly from class normal distribution.")
    
    outliers_df = analyzer.detect_outliers_zscore(threshold=z_threshold)
    if not outliers_df.empty:
        st.dataframe(outliers_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"No statistical outliers detected with threshold |Z| >= {z_threshold}. You can adjust the sensitivity slider in the sidebar.")


# ==========================================
# TAB 7: DATA STUDIO & EXPORT
# ==========================================
with tab_data:
    st.subheader("📁 Processed Dataset & Export Hub")
    st.markdown("Review the computed analytics table, apply sorting, and export directly for institutional record-keeping.")
    
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)
    
    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Processed Data (CSV)",
            data=csv_data,
            file_name="student_marks_analysis_report.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col_exp2:
        # Excel buffer
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
            filtered_df.to_excel(writer, sheet_name="Student_Analytics", index=False)
            subject_stats.to_excel(writer, sheet_name="Subject_Statistics", index=False)
        excel_buffer.seek(0)
        st.download_button(
            label="📥 Download Full Institutional Report (Excel)",
            data=excel_buffer.getvalue(),
            file_name="student_marks_institutional_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

# --- FOOTER ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.85rem; padding: 1rem 0;">
    <b>Student Marks Analysing System</b> • Engineered with Python, NumPy, Pandas, Plotly & Streamlit • Portfolio Ready for GitHub & Resume
</div>
""", unsafe_allow_html=True)
