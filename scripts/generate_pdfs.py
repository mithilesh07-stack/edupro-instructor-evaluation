"""Generate the human-authored Research Paper PDF and Toronto PFR Executive Summary PDF."""

from __future__ import annotations

from pathlib import Path
import sys

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    category_level_heatmap_matrix,
    experience_band_breakdown,
    expertise_performance_summary,
    rating_tier_breakdown,
)
from src.data_loader import load_edupro_data
from src.kpis import compute_kpis, compute_teacher_summary

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

NAVY = (27, 73, 101)
TEAL = (42, 157, 143)
SLATE = (71, 85, 105)
DARK = (15, 23, 42)
LIGHT_BG = (241, 245, 249)
BORDER = (203, 213, 225)


class ReportPDF(FPDF):
    """Clean report layout with running header and page footer."""

    def __init__(self, doc_title: str, subtitle_tag: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.doc_title = doc_title
        self.subtitle_tag = subtitle_tag
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(18, 18, 18)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(*SLATE)
        self.cell(0, 6, f"{self.doc_title}  |  {self.subtitle_tag}", align="L")
        self.ln(2)
        self.set_draw_color(*BORDER)
        self.line(18, 15, 192, 15)
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_draw_color(*BORDER)
        self.line(18, self.get_y() - 1, 192, self.get_y() - 1)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*SLATE)
        self.cell(0, 6, f"Page {self.page_no()} of {{nb}}", align="R")

    def add_cover_banner(self, title: str, subtitle: str, meta_lines: list[str]) -> None:
        self.add_page()
        self.set_fill_color(*NAVY)
        self.rect(18, 18, 174, 46, style="F")
        self.set_xy(24, 24)
        self.set_font("Helvetica", "B", 17)
        self.set_text_color(255, 255, 255)
        self.multi_cell(162, 7.5, title)
        self.set_x(24)
        self.set_font("Helvetica", "", 10.5)
        self.set_text_color(226, 232, 240)
        self.multi_cell(162, 5.5, subtitle)

        self.set_y(69)
        self.set_fill_color(*LIGHT_BG)
        self.set_draw_color(*BORDER)
        box_h = 8 + len(meta_lines) * 5.2
        self.rect(18, 69, 174, box_h, style="DF")
        self.set_xy(23, 72.5)
        self.set_font("Helvetica", "", 9.2)
        self.set_text_color(*DARK)
        for line in meta_lines:
            self.set_x(23)
            self.cell(164, 5.0, line, ln=1)
        self.ln(6)

    def section_heading(self, text: str) -> None:
        if self.get_y() > 250:
            self.add_page()
        self.ln(3)
        self.set_font("Helvetica", "B", 12.5)
        self.set_text_color(*NAVY)
        self.cell(0, 7, text, ln=1)
        self.set_draw_color(*TEAL)
        self.set_line_width(0.5)
        self.line(18, self.get_y(), 70, self.get_y())
        self.set_line_width(0.2)
        self.ln(3.5)

    def sub_heading(self, text: str) -> None:
        if self.get_y() > 260:
            self.add_page()
        self.ln(1.5)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(*DARK)
        self.cell(0, 6, text, ln=1)
        self.ln(1)

    def body_para(self, text: str) -> None:
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*DARK)
        self.multi_cell(0, 5.2, text)
        self.ln(2.2)

    def bullet(self, lead: str, text: str) -> None:
        self.set_font("Helvetica", "B", 9.8)
        self.set_text_color(*NAVY)
        self.set_x(21)
        self.write(5.0, f"- {lead}: ")
        self.set_font("Helvetica", "", 9.8)
        self.set_text_color(*DARK)
        self.multi_cell(0, 5.0, text)
        self.ln(1.2)

    def callout(self, title: str, text: str) -> None:
        if self.get_y() > 245:
            self.add_page()
        y_start = self.get_y()
        self.set_fill_color(*LIGHT_BG)
        self.set_draw_color(*NAVY)
        self.set_xy(22, y_start + 3)
        self.set_font("Helvetica", "B", 9.8)
        self.set_text_color(*NAVY)
        self.cell(166, 5.2, title, ln=1)
        self.set_x(22)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*DARK)
        self.multi_cell(166, 4.9, text)
        y_end = self.get_y() + 2.5
        self.rect(18, y_start, 174, y_end - y_start, style="D")
        self.set_fill_color(*NAVY)
        self.rect(18, y_start, 2.2, y_end - y_start, style="F")
        self.set_y(y_end + 3.5)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
        if self.get_y() > 235:
            self.add_page()
        self.set_font("Helvetica", "B", 8.8)
        self.set_fill_color(*NAVY)
        self.set_text_color(255, 255, 255)
        for h, w in zip(headers, col_widths):
            self.cell(w, 6.8, h, border=1, fill=True, align="C")
        self.ln()

        self.set_font("Helvetica", "", 8.6)
        self.set_text_color(*DARK)
        for idx, row in enumerate(rows):
            if self.get_y() > 268:
                self.add_page()
            fill = idx % 2 == 1
            self.set_fill_color(248, 250, 252)
            for c_idx, (val, w) in enumerate(zip(row, col_widths)):
                align = "L" if c_idx == 0 else "C"
                self.cell(w, 6.2, val, border=1, fill=fill, align=align)
            self.ln()
        self.ln(3.5)

    def add_figure(self, filename: str, caption: str, width_mm: float = 170) -> None:
        img_path = FIG_DIR / filename
        if not img_path.exists():
            return
        if self.get_y() > 175:
            self.add_page()
        x_pos = (210 - width_mm) / 2
        self.image(str(img_path), x=x_pos, w=width_mm)
        self.ln(1.5)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(*SLATE)
        self.multi_cell(0, 4.3, caption, align="C")
        self.ln(3.5)


def build_research_paper() -> Path:
    data = load_edupro_data()
    df = data.merged
    kpis = compute_kpis(df)
    tier_df = rating_tier_breakdown(df)
    band_df = experience_band_breakdown(df)

    pdf = ReportPDF(
        "Instructor Performance & Course Quality Evaluation on EduPro",
        "Empirical Research Report",
    )
    pdf.alias_nb_pages()

    pdf.add_cover_banner(
        "Instructor Performance and Course Quality Evaluation on EduPro",
        "An Empirical Analysis of Teaching Effectiveness, Tenure Thresholds, and Demand Concentration",
        [
            "Prepared For: Unified Mentor Internship Program & City of Toronto Parks, Forestry & Recreation",
            "Dataset Scope: 60 Instructors | 60 Courses | 3,000 Learners | 10,000 Enrollment Transactions (2025)",
            "Primary Focus: Shifting evaluation from learner volume alone toward instructor and course effectiveness",
        ],
    )

    pdf.section_heading("Abstract")
    pdf.body_para(
        "Online learning platforms and public recreation divisions routinely track raw enrollment counts, yet enrollment volume "
        "by itself rarely separates great teaching from course popularity or scheduling luck. This study evaluates 10,000 "
        "enrollment transactions across 60 instructors and 60 courses on EduPro to measure how teaching tenure, domain alignment, "
        "and course design interact. Across the faculty, instructor ratings average 3.13 out of 5.0 (SD = 0.95) and course ratings "
        "average 3.10 (SD = 1.17). Teaching tenure shows a strong positive correlation with instructor ratings (Pearson r = 0.598, "
        "p < 0.001; Spearman rho = 0.671), with a visible performance jump once instructors pass six years of experience (from 2.19 "
        "at 3-5 years to 3.71 at 6-10 years). Yet instructor ratings and course ratings are statistically decoupled (r = 0.0005, "
        "p = 0.997) because static course scores are shared across 7 to 30 instructors per course. Most strikingly, demand is "
        "heavily concentrated: High-rated instructors (>=4.0, 18.3% of faculty) capture 68.2% of all enrollments, and just two "
        "veteran instructors (TC00042 Yolanda Levine and TC00040 Kimberly Miller) carry 6,086 of 10,000 enrollments (60.9%) across "
        "55 courses each, reducing cross-platform domain alignment to 41.1%. These findings point to concrete staffing, course "
        "remediation, and capacity-balancing actions for both EduPro and municipal recreation partners."
    )

    pdf.section_heading("1. Background and Problem Statement")
    pdf.body_para(
        "When an education platform or community recreation provider scales its catalog, instructional quality becomes hard to "
        "monitor through informal feedback alone. Popular courses can mask weak facilitation, and strong instructors can get "
        "penalized when assigned to outdated or poorly structured curricula. Without a unified model linking instructor records, "
        "course metadata, and actual enrollment logs, decisions around coaching, scheduling, and curriculum upgrades remain guesswork."
    )
    pdf.body_para(
        "Working with the EduPro operational workbook and aligning reporting priorities with the City of Toronto Parks, Forestry & "
        "Recreation (PFR) division - whose Strategic Policy and Data Analytics unit evaluates community program delivery across "
        "more than 1,500 parks and recreation centres - this analysis addresses five concrete questions: (1) how instructor ratings "
        "are distributed across the faculty; (2) whether years of teaching experience produce higher ratings or hit diminishing "
        "returns; (3) whether instructor ratings correlate with course ratings; (4) which expertise areas and course levels "
        "deliver consistent quality; and (5) how strongly top-rated instructors drive enrollment demand."
    )

    pdf.section_heading("2. Data Integration and Relational Validation")
    pdf.body_para(
        "The EduPro workbook contains four normalized sheets: Users (3,000 records), Teachers (60 records), Courses (60 records), "
        "and Transactions (10,000 records spanning January 1 to December 30, 2025). Rather than treating each sheet in isolation, "
        "Transactions was joined to Teachers on TeacherID and to Courses on CourseID, producing a 10,000-row analytical table "
        "with 20 fields."
    )
    pdf.bullet(
        "Referential Integrity",
        "Zero missing foreign keys and zero null values exist across all sheets. Every one of the 60 teachers and 60 courses "
        "appears in the transaction log.",
    )
    pdf.bullet(
        "Many-to-Many Teaching Structure",
        "Instructors and courses do not map one-to-one. The 10,000 transactions span 887 unique Teacher-Course pairs. On average, "
        "each instructor teaches 14.78 distinct courses (median 15, min 7, max 55), and each course is taught by 14.78 instructors "
        "(min 7, max 30). Because CourseRating is stored at the CourseID level, multiple instructors inherit the same course score.",
    )
    pdf.bullet(
        "Observed Data Quirks",
        "Two demographic anomalies are present in the synthetic source workbook: several instructor records pair traditionally "
        "feminine or masculine first names with the opposite Gender label (for example, TC00040 Kimberly Miller is recorded as "
        "Male and TC00043 John Williams as Female), and 62% of transactions involve Free courses ($0.00 amount, 38 of 60 courses). "
        "All analyses preserve the source labels verbatim and separate free from paid demand where relevant.",
    )

    pdf.section_heading("3. Core Key Performance Indicators (KPIs)")
    kpi_rows = [
        ["Average Teacher Rating", f"{kpis.avg_teacher_rating:.2f} / 5.0", f"Weighted by enrollments: {kpis.weighted_teacher_rating:.2f}; median 3.28"],
        ["Average Course Rating", f"{kpis.avg_course_rating:.2f} / 5.0", f"Weighted by enrollments: {kpis.weighted_course_rating:.2f}; SD = 1.17"],
        ["Rating Consistency Index", f"{kpis.rating_consistency_index:.1f}%", f"1 - (SD / 4.0) across 60 instructors (SD = {kpis.teacher_rating_std:.2f})"],
        ["Experience Impact Score", f"r = +{kpis.experience_impact_r:.3f}", f"+{kpis.experience_slope_per_year:.3f} pts per year of tenure (p < 0.0001)"],
        ["Enrollment Influence Ratio", f"{kpis.enrollment_influence_ratio:.2f}x", f"High tier avg {kpis.high_tier_avg_enrollments:.0f} vs. other {kpis.other_tier_avg_enrollments:.1f} enrollments"],
    ]
    pdf.add_table(
        ["KPI Name", "Observed Value", "Benchmark Interpretation"],
        kpi_rows,
        [48, 36, 90],
    )

    pdf.section_heading("4. Instructor Profile and Rating Distribution")
    pdf.body_para(
        "The 60 instructors range in age from 27 to 50 years (mean 38.5, SD = 7.7) and carry 1 to 24 years of teaching experience "
        "(mean 6.28, median 6.0). Thirty-three instructors are recorded as Male (55.0%) and 27 as Female (45.0%). Digital Marketing "
        "(11 instructors) and Cybersecurity (9 instructors) represent one-third of the faculty, whereas Programming and Marketing "
        "each rely on a single specialist instructor."
    )
    pdf.body_para(
        "Instructor ratings span nearly the full scale from 1.05 to 4.97 with an average of 3.13. Grouping faculty into three "
        "operational tiers exposes a sharp imbalance: 11 High-rated instructors (>=4.0, 18.3%) account for 6,820 of 10,000 enrollments "
        "(68.2%) and $627,330 in gross tuition; 34 Mid-rated instructors (2.50-3.99, 56.7%) handle only 2,000 enrollments (20.0%); "
        "and 15 Low-rated instructors (<2.50, 25.0%) still handle 1,180 enrollments (11.8%), including TC00028 Timothy Bailey "
        "(rating 1.06, 161 enrollments) and TC00031 Brenda Mercer (rating 1.86, 164 enrollments)."
    )
    pdf.add_figure(
        "fig1_rating_distributions.png",
        "Figure 1: Left - Distribution of instructor ratings across n = 60 faculty. Right - Headcount share vs. enrollment share across performance tiers.",
    )

    tier_rows = []
    for _, r in tier_df.iterrows():
        tier_rows.append(
            [
                str(r["RatingTier"]),
                str(int(r["Instructors"])),
                f"{r['AvgTeacherRating']:.2f}",
                f"{r['AvgCourseRating']:.2f}",
                f"{int(r['TotalEnrollments']):,}",
                f"{r['EnrollmentSharePct']:.1f}%",
                f"${r['TotalRevenue']:,.0f}",
            ]
        )
    pdf.add_table(
        ["Rating Tier", "Faculty", "Avg Teacher", "Avg Course", "Enrollments", "Share", "Gross Revenue"],
        tier_rows,
        [32, 18, 24, 24, 26, 20, 30],
    )

    pdf.section_heading("5. Experience vs. Performance and Diminishing Returns")
    pdf.body_para(
        "Does teaching tenure pay off? At the instructor level, YearsOfExperience strongly predicts TeacherRating (Pearson r = 0.598, "
        "p < 0.0001; Spearman rho = 0.671, p < 0.0001). Age shows a milder positive correlation (r = 0.352, p = 0.0058). However, "
        "breaking tenure into five career bands shows the gain is neither linear nor automatic:"
    )
    pdf.bullet(
        "The Early-Career Dip (1-5 Years)",
        "Novice instructors (1-2 years, n = 13) average 2.64, whereas the 3-5 year cohort (n = 15) drops to 2.19. This dip "
        "coincides with instructors expanding course loads before receiving structured pedagogical coaching.",
    )
    pdf.bullet(
        "The 6-Year Inflection Point",
        "Instructors with 6-10 years of experience (n = 23) jump to an average rating of 3.71 (median 3.75) - a +1.52 point lift "
        "over the 3-5 year group.",
    )
    pdf.bullet(
        "Mid-Career Plateau (11-15 Years)",
        "Ratings level off at 3.64 (n = 7), indicating diminishing returns from tenure alone once core classroom habits stabilize.",
    )
    pdf.bullet(
        "Decoupling from Course Quality",
        "Crucially, YearsOfExperience has zero statistical link to mean CourseRating (r = -0.057, p = 0.666), and TeacherRating "
        "has virtually zero correlation with mean CourseRating (r = 0.0005, p = 0.997). Even the highest-rated teachers cannot "
        "lift a static course score when assigned to weak curriculum.",
    )
    pdf.add_figure(
        "fig2_experience_vs_performance.png",
        "Figure 2: Left - Tenure strongly predicts instructor rating (r = 0.598). Right - Tenure has no effect on static course ratings (r = -0.057).",
    )
    pdf.add_figure(
        "fig3_experience_bands_threshold.png",
        "Figure 3: Mean instructor and course ratings across five tenure bands, showing the 6-year inflection point and 11-15 year plateau.",
        width_mm=152,
    )

    band_rows = []
    for _, r in band_df.iterrows():
        band_rows.append(
            [
                str(r["ExperienceBand"]),
                str(int(r["Instructors"])),
                f"{r['AvgTeacherRating']:.2f}",
                f"{r['MedianTeacherRating']:.2f}",
                f"{r['AvgCourseRating']:.2f}",
                f"{int(r['TotalEnrollments']):,}",
                f"{r['AvgEnrollments']:.1f}",
            ]
        )
    pdf.add_table(
        ["Tenure Band", "Faculty", "Avg Teacher", "Med Teacher", "Avg Course", "Enrollments", "Avg Enr / Instr"],
        band_rows,
        [26, 18, 24, 24, 24, 28, 30],
    )

    pdf.section_heading("6. Course Quality Evaluation: Category, Level, and Gender")
    pdf.body_para(
        "Across the 60 distinct courses, quality varies widely by category and difficulty level. Marketing (mean 3.72) and Digital "
        "Marketing (3.66) lead the catalog, while Data Science stands out for consistency (mean 3.32, SD = 0.50 across all 5 courses). "
        "At the low end, Machine Learning (mean 2.66, SD = 1.56) and Business (2.69) lag substantially. By level, Intermediate courses "
        "perform best (3.32 course average), followed by Beginner (3.19), while Advanced courses fall behind at 2.81 - dragged down by "
        "severe bottlenecks in Advanced Project Management (1.23) and Advanced Finance (1.59)."
    )
    pdf.body_para(
        "Comparing instructor Gender across CourseLevel shows minor differences in course assignment and learner reception. Female "
        "instructors hold a slightly higher instructor-level rating (3.23 vs. 3.04 for Male) and average more tenure (6.96 vs. 5.73 "
        "years). In transaction volume, Female-led enrollments skew modestly toward Advanced courses (36.3% vs. 33.2% for Male), "
        "while Male-led enrollments record higher Beginner course ratings (3.37 vs. 3.10) and near-identical ratings at Intermediate "
        "(3.34 vs. 3.33) and Advanced (2.84 vs. 2.80) tiers."
    )
    pdf.add_figure(
        "fig4_course_quality_heatmap.png",
        "Figure 4: Mean course rating across 12 categories and 3 difficulty levels (n = 60 distinct courses; blank cells indicate no offering at that level).",
        width_mm=142,
    )

    pdf.section_heading("7. Superstar Concentration Risk and Expertise Alignment")
    pdf.body_para(
        "A surface-level KPI check suggests high-rated teachers drive 9.55x more enrollments than mid/low-rated peers. Deeper "
        "inspection reveals an operational vulnerability: two instructors - TC00042 Yolanda Levine (Machine Learning, 21 yrs, "
        "rating 4.97, 3,061 enrollments) and TC00040 Kimberly Miller (Cybersecurity, 24 yrs, rating 4.58, 3,025 enrollments) - "
        "generate 6,086 of all 10,000 enrollments (60.86%) and $566,653 of $911,323 in revenue (62.18%). Each teaches 55 of the "
        "platform's 60 courses. Excluding these two outliers, the remaining 58 instructors average just 67.5 enrollments apiece."
    )
    pdf.body_para(
        "Because those two high-volume instructors teach across almost the entire catalog, only 21.1% of Machine Learning instructor "
        "enrollments and 23.7% of Cybersecurity instructor enrollments actually match the course's subject category. Platform-wide, "
        "only 41.1% of transactions pair an instructor with a course inside their declared expertise. Meanwhile, domains such as "
        "Business (avg TeacherRating 2.25), Design (2.29), and Web Development (2.51) suffer from both lower instructor ratings and "
        "under-resourced benches."
    )
    pdf.add_figure(
        "fig6_concentration_risk.png",
        "Figure 5: Cumulative enrollment curve across all 60 instructors, highlighting the 60.9% dependency on two individuals.",
        width_mm=150,
    )
    pdf.add_figure(
        "fig5_expertise_and_gender.png",
        "Figure 6: Left - Instructor rating vs. course rating across all 12 expertise areas. Right - Transaction-weighted course quality by gender and level.",
    )

    pdf.section_heading("8. Recommendations and Limitations")
    pdf.bullet(
        "1. Mitigate Key-Person Dependency",
        "Gradually cap cross-catalog assignment for TC00042 and TC00040, re-routing general enrollments toward strong mid-bench "
        "instructors (for example, TC00004 Kristi Scott at 4.39, TC00037 Debra Escobar at 4.39, and TC00053 Aaron Kirby at 4.29) "
        "who currently receive under 125 enrollments.",
    )
    pdf.bullet(
        "2. Introduce 3-5 Year Coaching Gates",
        "Because ratings dip in years 3-5 before climbing at year 6, pair early-career instructors (1-5 years) with 6-10 year "
        "mentors and observe live sessions before expanding their course load.",
    )
    pdf.bullet(
        "3. Redesign Low-Scoring Advanced Curricula",
        "Audit Advanced Project Management (1.23), Advanced Finance (1.59), and Beginner Machine Learning (1.13). Because static "
        "course quality is independent of instructor talent, replacing outdated syllabi and labs will lift learner scores faster "
        "than swapping teachers.",
    )
    pdf.bullet(
        "4. Measure Course Ratings per Teacher-Course Pair",
        "Future telemetry should record learner ratings per (TransactionID, TeacherID, CourseID) rather than storing a single static "
        "CourseRating per CourseID. Separating facilitation scores from curriculum scores is the main analytical limitation of the "
        "current workbook.",
    )

    pdf.section_heading("References")
    pdf.body_para(
        "1. EduPro Operational Workbook (Teachers, Courses, Transactions, Users sheets, 2025 calendar year dataset).  \n"
        "2. City of Toronto - Parks, Forestry & Recreation Division: Business Units, Community Recreation, and Strategic Policy & "
        "Data Analytics Mandate (toronto.ca/city-government/.../parks-forestry-recreation/).  \n"
        "3. Unified Mentor Data Analytics Capstone Specifications: Instructor Performance & Course Quality Evaluation Framework."
    )

    out_path = REPORTS_DIR / "EduPro_Research_Paper.pdf"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def build_executive_summary() -> Path:
    data = load_edupro_data()
    df = data.merged
    kpis = compute_kpis(df)

    pdf = ReportPDF(
        "Executive Summary: Toronto Parks, Forestry & Recreation",
        "Government Stakeholder Briefing",
    )
    pdf.alias_nb_pages()

    pdf.add_cover_banner(
        "Executive Summary: Instructional Quality & Program Governance",
        "Applying the EduPro Analytics Framework to City of Toronto Parks, Forestry & Recreation",
        [
            "Prepared For: General Manager's Office & Policy/Data Analytics Unit, Toronto Parks & Recreation",
            "Reference Client: City of Toronto Parks, Forestry & Recreation (1,500+ parks, recreation centres, pools & rinks)",
            "Purpose: Translating empirical instructor and course quality metrics into municipal program oversight",
        ],
    )

    pdf.section_heading("1. Strategic Alignment with Toronto Parks, Forestry & Recreation")
    pdf.body_para(
        "City of Toronto Parks, Forestry & Recreation (PFR) delivers community recreation programs for residents of all ages across "
        "hundreds of recreation centres, pools, ice rinks, and parks. Within PFR, the Policy, Data Analytics and Performance Metrics "
        "unit exists specifically to drive evidence-based decision-making and continuous program improvement. Just as EduPro manages "
        "diverse instructors across technical and professional tracks, municipal recreation services depend on consistent frontline "
        "instruction (aquatics, fitness, youth camps, arts, and leadership) to protect public trust and equitable access."
    )
    pdf.callout(
        "Core Takeaway for Public Sector Program Leaders",
        "High enrollment volume does not prove healthy instructional capacity. Across 10,000 EduPro enrollments, 60.9% of all "
        "demand flows through just 2 of 60 instructors, while 25% of instructors sit below a 2.50/5.0 rating yet still teach "
        "1,180 learners. Separating instructor effectiveness from curriculum quality prevents hidden bottlenecks.",
    )

    pdf.section_heading("2. Five Governance KPIs Adapted for Recreation & Learning Services")
    kpi_rows = [
        ["Average Teacher Rating", f"{kpis.avg_teacher_rating:.2f} / 5.0", "Baseline instructor facilitation standard across all sites/cohorts"],
        ["Average Course Rating", f"{kpis.avg_course_rating:.2f} / 5.0", "Program curriculum & facility experience benchmark independent of host"],
        ["Rating Consistency Index", f"{kpis.rating_consistency_index:.1f}%", "Reliability metric flagging uneven delivery across instructors/locations"],
        ["Experience Impact Score", f"r = +{kpis.experience_impact_r:.3f}", "Quantifies tenure lift; shows sharp gain after 6 years (+1.52 pts vs 3-5 yr)"],
        ["Enrollment Influence Ratio", f"{kpis.enrollment_influence_ratio:.2f}x", "Tracks capacity concentration risk between top-rated (>=4.0) and other staff"],
    ]
    pdf.add_table(
        ["KPI", "EduPro Benchmark", "Municipal PFR Operational Meaning"],
        kpi_rows,
        [45, 30, 99],
    )

    pdf.section_heading("3. Three Actionable Findings for Public Program Administration")
    pdf.bullet(
        "Single-Point-of-Failure Staffing Risk",
        "Relying on a handful of veteran 'star' instructors (TC00042 and TC00040 handling 6,086 enrollments across 55 subjects) "
        "inflates aggregate satisfaction scores while leaving 58 colleagues under-utilized (67.5 enrollments each) and pushing "
        "in-domain subject alignment down to 41.1%. For PFR centres, cross-training and workload caps prevent burnout and sudden "
        "service gaps when senior instructors leave.",
    )
    pdf.bullet(
        "Mid-Tenure Coaching Before Year 6",
        "Instructor ratings dip during years 3-5 (2.19 avg) before jumping at 6-10 years (3.71 avg). Public recreation divisions "
        "should focus peer observation and structured mentorship specifically on 2-5 year part-time and seasonal staff rather than "
        "assuming tenure automatically builds skill.",
    )
    pdf.bullet(
        "Decoupled Curriculum vs. Instructor Audits",
        "Because instructor rating and course rating show zero correlation (r = 0.0005), advanced programs with outdated "
        "materials (e.g., Advanced Project Management at 1.23, Advanced Finance at 1.59) drag down learner outcomes regardless of "
        "who teaches them. PFR program managers should audit curriculum standards separately from instructor appraisals.",
    )

    pdf.add_figure(
        "fig6_concentration_risk.png",
        "Figure 1: Enrollment concentration curve showing how two instructors absorb 60.9% of platform volume - a critical resilience risk.",
        width_mm=148,
    )

    pdf.section_heading("4. Recommended 90-Day Implementation Roadmap")
    roadmap_rows = [
        ["Days 1 - 30", "Data Integration & KPI Baseline", "Link instructor rosters, program catalogs, and registration logs; publish live Streamlit KPI dashboard."],
        ["Days 31 - 60", "Capacity & Domain Rebalancing", "Cap multi-subject assignments for top outliers; match instructors to declared certifications (>75% target)."],
        ["Days 61 - 90", "Targeted Coaching & Course Audit", "Pair 1-5 yr instructors with 6+ yr mentors; remediate courses scoring <2.50 starting with Advanced tiers."],
    ]
    pdf.add_table(
        ["Phase", "Workstream", "Deliverable & Governance Action"],
        roadmap_rows,
        [26, 48, 100],
    )

    out_path = REPORTS_DIR / "Executive_Summary_Toronto_PFR.pdf"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def main() -> None:
    p1 = build_research_paper()
    p2 = build_executive_summary()
    print(f"Generated PDFs:\n- {p1}\n- {p2}")


if __name__ == "__main__":
    main()
