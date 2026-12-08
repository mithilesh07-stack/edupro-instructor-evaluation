# EduPro Instructor Performance & Course Quality Evaluation

Empirical analytics framework, interactive Streamlit dashboard, research paper, executive briefing for **City of Toronto Parks, Forestry & Recreation**, and narrated presentation videos evaluating instructor effectiveness and course quality across EduPro.

## Project Structure

```text
edupro-instructor-evaluation/
├── app.py                              # Live interactive Streamlit dashboard
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud
├── .streamlit/config.toml              # Dashboard theme & server configuration
├── data/
│   └── edupro_dataset.xlsx             # EduPro workbook (Users, Teachers, Courses, Transactions)
├── src/
│   ├── data_loader.py                  # Workbook ingestion, schema & referential integrity validation
│   ├── kpis.py                         # 5 benchmark KPIs & instructor summary aggregations
│   └── analytics.py                    # Correlations, tenure bands, heatmaps, gender & expertise insights
├── scripts/
│   ├── generate_charts.py              # Publication-grade PNG figures (reports/figures/)
│   ├── generate_pdfs.py                # Generates Research Paper & Toronto PFR Executive Summary PDFs
│   └── generate_videos.py              # Generates narrated MP4 videos using edge-tts & moviepy
├── reports/
│   ├── EduPro_Research_Paper.pdf       # Full analytical research paper
│   ├── Executive_Summary_Toronto_PFR.pdf # Government stakeholder briefing
│   ├── Project_Explanation_Video.mp4   # Narrated project walkthrough video
│   ├── Internship_Experience_Video.mp4 # Narrated internship reflection & feedback video
│   └── figures/                        # High-resolution charts used in PDFs and videos
└── tests/
    └── test_analytics.py               # Unit tests validating joins, KPIs, and breakdowns
```

## Key Findings & Core KPIs

| KPI | Value | Key Insight |
|---|---:|---|
| **Average Teacher Rating** | **3.13 / 5.0** | SD = 0.95; 18.3% High (>=4.0), 56.7% Mid (2.5-3.99), 25.0% Low (<2.5) |
| **Average Course Rating** | **3.10 / 5.0** | Intermediate courses lead (3.32) while Advanced courses lag (2.81) |
| **Rating Consistency Index** | **76.3%** | `1 - (SD / 4.0)` across 60 instructors; Data Science is most consistent (SD = 0.50) |
| **Experience Impact Score** | **r = +0.598** | Strong positive correlation (`p < 0.0001`), with an inflection jump at **6+ years** |
| **Enrollment Influence Ratio** | **9.55x** | High-rated instructors average **620** enrollments vs **64.9** for others — driven largely by 2 outliers (**60.9%** of volume) |

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/generate_charts.py
python scripts/generate_pdfs.py
streamlit run app.py
```
