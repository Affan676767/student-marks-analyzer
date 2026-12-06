# 🎓 Student Marks Analysing System

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%20%7C%203.11%20%7C%203.14-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Math-013243.svg?logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75.svg?logo=plotly&logoColor=white)](https://plotly.com/)
[![Tests](https://img.shields.io/badge/pytest-Passing%20(9%2F9)-brightgreen.svg?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-4F46E5.svg?logo=github&logoColor=white)](https://Affan676767.github.io/student-marks-analyzer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 🌐 **Live Interactive Web Demo:** [https://Affan676767.github.io/student-marks-analyzer/](https://Affan676767.github.io/student-marks-analyzer/) — Run and explore all analytics, charts, 360° student profiles, and CSV/Excel exports directly in your browser!

An end-to-end, production-grade **Academic Intelligence & Performance Analytics Engine** developed using **Python, NumPy, Pandas, Plotly, and Streamlit**. 

Designed to process institutional student marks datasets, compute vectorized statistical models, identify academic anomalies, diagnose subject difficulty, flag at-risk students for early pedagogical intervention, and generate individualized 360° competency report cards.

---

## 🌟 Key Highlights & Capabilities

- ⚡ **Vectorized Computation Engine**: Utilizes NumPy arrays and broadcasting for sub-second calculation of total marks, percentages, GPA mapping, dense rankings, and percentile ranks across thousands of records.
- 🔬 **In-Depth Statistical Modeling**:
  - Central tendency and dispersion: Mean, Median, Standard Deviation, Variance, Interquartile Range (IQR), and Skewness.
  - **Subject Difficulty Index (SDI)**: Composite algorithmic score rating subject challenge based on failure ratios and negative score deviations.
  - **Statistical Anomaly & Outlier Detection**: Parametric Z-Score model ($|Z| \ge 2.0$) and non-parametric IQR fence detection to isolate performance outliers.
- ⚠️ **Academic Risk & Early Intervention Radar**: Automated multi-factor heuristic flagging students requiring tutoring based on failing subject count, low attendance ($<75\%$), and bottom 20th percentile scores.
- 🎓 **Student 360° Competency Radar**: Interactive spider/radar charts benchmarking any individual student's subject competencies directly against the class average.
- 🔗 **Inter-Subject & Attendance Correlation**: Pearson correlation matrix and ordinary least squares (OLS) regression analyzing the direct impact of attendance on academic performance.
- 📁 **Data Studio & Export Hub**: Complete missing value imputation pipeline (Mean, Median, Zero) with one-click export to CSV and multi-sheet formatted Excel.

---

## 🏗️ Architecture & Project Structure

```text
student-marks-analyzer/
│
├── data/
│   └── sample_students.csv     # 120-student realistic benchmark dataset
│
├── docs/                       # Live interactive GitHub Pages web app
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── sample_students.csv
│
├── src/
│   ├── __init__.py             # Package init
│   ├── analyzer.py             # Pure NumPy & Pandas calculation engine
│   ├── data_loader.py          # Data ingestion, schema validation, and missing value imputation
│   └── visualizer.py           # Interactive Plotly visual dashboard components
│
├── tests/
│   ├── __init__.py
│   └── test_analyzer.py        # Automated Pytest suite (100% pass)
│
├── app.py                      # Main Streamlit web dashboard application
├── requirements.txt            # Project dependencies
├── .gitignore                  # Git exclusions
├── run_app.bat                 # 1-Click Windows launcher
├── run_tests.bat               # 1-Click Windows test runner
└── README.md                   # Project documentation
```

---

## 📐 Mathematical & Statistical Formulas Implemented

### 1. Vectorized Grade & GPA Allocation
$$GPA = f(\text{Percentage}), \quad \text{Percentage} = \frac{\sum_{i=1}^{k} \text{Mark}_i}{k \times 100} \times 100$$
Evaluated with zero Python loops using `numpy.select` and `numpy.sum(axis=1)`.

### 2. Sample Skewness (Subject Exam Difficulty Assessment)
$$g_1 = \frac{\frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^3}{s^3}$$
Identifies whether exam difficulty yielded positively skewed (hard) or negatively skewed (easy) distributions.

### 3. Z-Score Outlier Detection
$$Z = \frac{X - \mu}{\sigma}$$
Flags statistically anomalous student scores ($|Z| \ge \text{threshold}$) for targeted review.

### 4. Subject Difficulty Index (SDI)
$$SDI = 0.6 \times (100 - \bar{X}_{\text{subject}}) + 0.4 \times (100 - \text{Pass Rate}_{\text{subject}})$$

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Affan676767/student-marks-analyzer.git
cd student-marks-analyzer
```

### 2. Set Up Virtual Environment
```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Automated Tests
```bash
pytest tests/
```

### 5. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
*Or double-click `run_app.bat` on Windows.*

The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 💼 Resume Ready Impact Points (Copy to your CV)

Add this project under your **Projects** section with these high-impact bullet points:

- **Student Marks Analysing System | Python, NumPy, Pandas, Streamlit, Plotly**
  - Engineered an academic performance analytics platform with **Python**, **NumPy**, and **Pandas**, analyzing student cohorts with sub-second vectorized grade allocation and percentile ranking.
  - Implemented parametric **Z-score outlier detection** and **Pearson correlation matrices** to model subject dependencies and quantify the statistical relationship between attendance and marks attainment.
  - Formulated a composite **Subject Difficulty Index (SDI)** and an **Academic Risk Early Warning Radar** to automatically identify at-risk students for proactive academic intervention.
  - Developed an interactive **Streamlit** dashboard featuring 360° individual student competency radar charts, interactive box-and-whisker distributions, and automated multi-format report exports (CSV/Excel).
  - Maintained 100% test pass rate with **Pytest** covering edge cases, missing data imputation, and statistical assertions.

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
