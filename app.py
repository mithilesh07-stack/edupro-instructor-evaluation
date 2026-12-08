"""EduPro Instructor Performance & Course Quality Evaluation Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    category_level_heatmap_matrix,
    compute_correlations,
    experience_band_breakdown,
    expertise_match_comparison,
    expertise_performance_summary,
    gender_level_comparison,
    rating_tier_breakdown,
)
from src.data_loader import load_edupro_data
from src.kpis import compute_kpis, compute_teacher_summary

st.set_page_config(
    page_title="EduPro Instructor & Course Quality Analytics",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1B4965;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 2px;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data():
    return load_edupro_data()


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    data = get_data()
    df = data.merged

    st.title("EduPro Instructor Performance & Course Quality Framework")
    st.caption(
        "Empirical evaluation of teaching effectiveness, tenure dynamics, and course quality across "
        "60 instructors, 60 courses, and 10,000 enrollments — prepared with stakeholder alignment for "
        "City of Toronto Parks, Forestry & Recreation."
    )

    # Sidebar Controls
    st.sidebar.header("Analytical Filters")

    all_expertise = sorted(df["Expertise"].unique().tolist())
    selected_expertise = st.sidebar.multiselect(
        "Instructor Expertise",
        options=all_expertise,
        default=all_expertise,
    )

    all_categories = sorted(df["CourseCategory"].unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Course Category",
        options=all_categories,
        default=all_categories,
    )

    all_levels = ["Beginner", "Intermediate", "Advanced"]
    available_levels = [lvl for lvl in all_levels if lvl in df["CourseLevel"].unique()]
    selected_levels = st.sidebar.multiselect(
        "Course Level",
        options=available_levels,
        default=available_levels,
    )

    teacher_rating_range = st.sidebar.slider(
        "Teacher Rating Range",
        min_value=1.0,
        max_value=5.0,
        value=(1.0, 5.0),
        step=0.05,
    )

    course_rating_range = st.sidebar.slider(
        "Course Rating Range",
        min_value=1.0,
        max_value=5.0,
        value=(1.0, 5.0),
        step=0.05,
    )

    exclude_top2 = st.sidebar.checkbox(
        "Exclude Top-2 Volume Outliers (TC00042 & TC00040)",
        value=False,
        help="Yolanda Levine (TC00042) and Kimberly Miller (TC00040) drive 60.9% of all enrollments. "
             "Toggle to inspect the remaining 58 instructors.",
    )

    filtered = df[
        df["Expertise"].isin(selected_expertise)
        & df["CourseCategory"].isin(selected_categories)
        & df["CourseLevel"].isin(selected_levels)
        & df["TeacherRating"].between(teacher_rating_range[0], teacher_rating_range[1])
        & df["CourseRating"].between(course_rating_range[0], course_rating_range[1])
    ].copy()

    if exclude_top2:
        filtered = filtered[~filtered["TeacherID"].isin(["TC00042", "TC00040"])]

    if filtered.empty:
        st.warning("No records match the current filter criteria. Please broaden your selection.")
        return

    kpis = compute_kpis(filtered)
    teacher_df = compute_teacher_summary(filtered)

    # Top 5 Core KPI Strip
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card(
            "Average Teacher Rating",
            f"{kpis.avg_teacher_rating:.2f} / 5.0",
            f"Weighted by enr.: {kpis.weighted_teacher_rating:.2f} | {kpis.active_teachers} instructors",
        )
    with col2:
        render_kpi_card(
            "Average Course Rating",
            f"{kpis.avg_course_rating:.2f} / 5.0",
            f"Weighted by enr.: {kpis.weighted_course_rating:.2f} | {kpis.active_courses} courses",
        )
    with col3:
        render_kpi_card(
            "Rating Consistency Index",
            f"{kpis.rating_consistency_index:.1f}%",
            f"Instructor rating SD: {kpis.teacher_rating_std:.2f}",
        )
    with col4:
        exp_display = f"r = {kpis.experience_impact_r:+.3f}" if kpis.experience_impact_r is not None else "N/A"
        exp_sub = (
            f"Slope: {kpis.experience_slope_per_year:+.3f} pts/yr (p={kpis.experience_impact_p:.4f})"
            if kpis.experience_slope_per_year is not None and kpis.experience_impact_p is not None
            else "Insufficient sample"
        )
        render_kpi_card("Experience Impact Score", exp_display, exp_sub)
    with col5:
        ratio_display = (
            f"{kpis.enrollment_influence_ratio:.2f}x"
            if kpis.enrollment_influence_ratio is not None
            else "N/A"
        )
        ratio_sub = (
            f"High: {kpis.high_tier_avg_enrollments:.0f} vs Other: {kpis.other_tier_avg_enrollments:.0f} enr."
            if kpis.high_tier_avg_enrollments is not None and kpis.other_tier_avg_enrollments is not None
            else f"{kpis.total_enrollments:,} enrollments"
        )
        render_kpi_card("Enrollment Influence Ratio", ratio_display, ratio_sub)

    st.write("")
    st.info(
        f"**Active Slice:** {kpis.total_enrollments:,} enrollments | {kpis.active_teachers} instructors | "
        f"{kpis.active_courses} courses | Gross Tuition Revenue: **${kpis.total_revenue:,.2f}**"
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Overview & Tiers",
            "Instructor Leaderboard",
            "Experience vs Performance",
            "Course Quality & Heatmaps",
            "Expertise & Alignment",
            "Reports & Validation",
        ]
    )

    # TAB 1: Overview & Rating Tiers
    with tab1:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Instructor Rating Distribution")
            fig_hist = px.histogram(
                teacher_df,
                x="TeacherRating",
                nbins=16,
                color="RatingTier",
                color_discrete_map={
                    "High (>=4.0)": "#2A9D8F",
                    "Mid (2.5-3.99)": "#1B4965",
                    "Low (<2.5)": "#D1495B",
                },
                labels={"TeacherRating": "Teacher Rating", "count": "Instructors"},
            )
            fig_hist.add_vline(
                x=kpis.avg_teacher_rating,
                line_dash="dash",
                line_color="#0F172A",
                annotation_text=f"Mean: {kpis.avg_teacher_rating:.2f}",
            )
            fig_hist.update_layout(height=390, margin=dict(t=25, b=20, l=20, r=20))
            st.plotly_chart(fig_hist, use_container_width=True)

        with c_right:
            st.subheader("Enrollment Share by Instructor Rating Tier")
            tier_df = rating_tier_breakdown(filtered)
            tier_df["TeacherSharePct"] = tier_df["Instructors"] / tier_df["Instructors"].sum() * 100.0
            fig_tier = go.Figure()
            fig_tier.add_trace(
                go.Bar(
                    name="% of Instructors",
                    x=tier_df["RatingTier"].astype(str),
                    y=tier_df["TeacherSharePct"],
                    marker_color="#64748B",
                    text=[f"{v:.1f}%" for v in tier_df["TeacherSharePct"]],
                    textposition="outside",
                )
            )
            fig_tier.add_trace(
                go.Bar(
                    name="% of Enrollments",
                    x=tier_df["RatingTier"].astype(str),
                    y=tier_df["EnrollmentSharePct"],
                    marker_color="#2A9D8F",
                    text=[f"{v:.1f}%" for v in tier_df["EnrollmentSharePct"]],
                    textposition="outside",
                )
            )
            fig_tier.update_layout(
                barmode="group",
                yaxis_title="Platform Share (%)",
                yaxis_range=[0, 90],
                height=390,
                margin=dict(t=25, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_tier, use_container_width=True)

        st.subheader("Instructor Rating Tier Summary")
        display_tier = tier_df.copy()
        display_tier["AvgTeacherRating"] = display_tier["AvgTeacherRating"].round(2)
        display_tier["AvgCourseRating"] = display_tier["AvgCourseRating"].round(2)
        display_tier["AvgEnrollmentsPerInstructor"] = display_tier["AvgEnrollmentsPerInstructor"].round(1)
        display_tier["EnrollmentSharePct"] = display_tier["EnrollmentSharePct"].round(1)
        display_tier["TotalRevenue"] = display_tier["TotalRevenue"].round(2)
        st.dataframe(display_tier, use_container_width=True, hide_index=True)

    # TAB 2: Instructor Performance Leaderboard
    with tab2:
        st.subheader("Instructor Performance Leaderboard")
        sort_col = st.selectbox(
            "Sort Leaderboard By",
            options=["TeacherRating", "Enrollments", "AvgCourseRating", "ConsistencyIndex", "TotalRevenue", "YearsOfExperience"],
            index=0,
        )
        lb = teacher_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
        lb.insert(0, "Rank", np.arange(1, len(lb) + 1))

        show_cols = [
            "Rank",
            "TeacherID",
            "TeacherName",
            "Expertise",
            "Gender",
            "YearsOfExperience",
            "TeacherRating",
            "RatingTier",
            "Enrollments",
            "UniqueCourses",
            "AvgCourseRating",
            "ConsistencyIndex",
            "ExpertiseMatchPct",
            "TotalRevenue",
        ]
        st.dataframe(
            lb[show_cols].style.format(
                {
                    "TeacherRating": "{:.2f}",
                    "AvgCourseRating": "{:.2f}",
                    "ConsistencyIndex": "{:.1f}%",
                    "ExpertiseMatchPct": "{:.1f}%",
                    "TotalRevenue": "${:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=420,
        )

        col_top, col_bot = st.columns(2)
        with col_top:
            st.markdown("**Top 10 Instructors (by Teacher Rating)**")
            top10 = teacher_df.nlargest(10, "TeacherRating").sort_values("TeacherRating")
            fig_top = px.bar(
                top10,
                x="TeacherRating",
                y="TeacherName",
                orientation="h",
                color="Expertise",
                text="TeacherRating",
                hover_data=["YearsOfExperience", "Enrollments", "AvgCourseRating"],
            )
            fig_top.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_top.update_layout(xaxis_range=[0, 5.5], height=380, showlegend=False)
            st.plotly_chart(fig_top, use_container_width=True)

        with col_bot:
            st.markdown("**Bottom 10 Instructors (Priority Coaching Cohort)**")
            bot10 = teacher_df.nsmallest(10, "TeacherRating").sort_values("TeacherRating", ascending=False)
            fig_bot = px.bar(
                bot10,
                x="TeacherRating",
                y="TeacherName",
                orientation="h",
                color="Expertise",
                text="TeacherRating",
                hover_data=["YearsOfExperience", "Enrollments", "AvgCourseRating"],
            )
            fig_bot.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_bot.update_layout(xaxis_range=[0, 5.5], height=380, showlegend=False)
            st.plotly_chart(fig_bot, use_container_width=True)

    # TAB 3: Experience vs Performance
    with tab3:
        st.subheader("Does Teaching Experience Translate to Higher Ratings?")
        sc1, sc2 = st.columns(2)
        with sc1:
            fig_sc1 = px.scatter(
                teacher_df,
                x="YearsOfExperience",
                y="TeacherRating",
                size="Enrollments",
                color="RatingTier",
                hover_name="TeacherName",
                hover_data=["Expertise", "AvgCourseRating", "Enrollments"],
                color_discrete_map={
                    "High (>=4.0)": "#2A9D8F",
                    "Mid (2.5-3.99)": "#1B4965",
                    "Low (<2.5)": "#D1495B",
                },
                title="Years of Experience vs. Teacher Rating",
            )
            if len(teacher_df) >= 2 and teacher_df["YearsOfExperience"].nunique() > 1:
                reg = stats.linregress(teacher_df["YearsOfExperience"], teacher_df["TeacherRating"])
                xs = np.linspace(teacher_df["YearsOfExperience"].min(), teacher_df["YearsOfExperience"].max(), 50)
                fig_sc1.add_trace(
                    go.Scatter(
                        x=xs,
                        y=reg.slope * xs + reg.intercept,
                        mode="lines",
                        name=f"OLS Fit (r={reg.rvalue:.3f})",
                        line=dict(color="#0F172A", dash="dash"),
                    )
                )
            fig_sc1.update_layout(height=420, yaxis_range=[0.7, 5.3])
            st.plotly_chart(fig_sc1, use_container_width=True)

        with sc2:
            fig_sc2 = px.scatter(
                teacher_df,
                x="YearsOfExperience",
                y="AvgCourseRating",
                size="UniqueCourses",
                color="Expertise",
                hover_name="TeacherName",
                hover_data=["TeacherRating", "Enrollments"],
                title="Years of Experience vs. Mean Course Rating Taught",
            )
            if len(teacher_df) >= 2 and teacher_df["YearsOfExperience"].nunique() > 1:
                reg2 = stats.linregress(teacher_df["YearsOfExperience"], teacher_df["AvgCourseRating"])
                xs2 = np.linspace(teacher_df["YearsOfExperience"].min(), teacher_df["YearsOfExperience"].max(), 50)
                fig_sc2.add_trace(
                    go.Scatter(
                        x=xs2,
                        y=reg2.slope * xs2 + reg2.intercept,
                        mode="lines",
                        name=f"OLS Fit (r={reg2.rvalue:.3f})",
                        line=dict(color="#475569", dash="dot"),
                    )
                )
            fig_sc2.update_layout(height=420, yaxis_range=[1.5, 4.5])
            st.plotly_chart(fig_sc2, use_container_width=True)

        st.subheader("Career Tenure Bands & Threshold Analysis")
        band_df = experience_band_breakdown(filtered)
        fig_band = go.Figure()
        fig_band.add_trace(
            go.Bar(
                name="Avg Teacher Rating",
                x=band_df["ExperienceBand"].astype(str),
                y=band_df["AvgTeacherRating"],
                marker_color="#1B4965",
                text=[f"{v:.2f}" for v in band_df["AvgTeacherRating"]],
                textposition="outside",
            )
        )
        fig_band.add_trace(
            go.Bar(
                name="Avg Course Rating",
                x=band_df["ExperienceBand"].astype(str),
                y=band_df["AvgCourseRating"],
                marker_color="#2A9D8F",
                text=[f"{v:.2f}" for v in band_df["AvgCourseRating"]],
                textposition="outside",
            )
        )
        fig_band.update_layout(
            barmode="group",
            yaxis_range=[0, 5.5],
            yaxis_title="Mean Rating (1.0 - 5.0)",
            height=380,
        )
        st.plotly_chart(fig_band, use_container_width=True)

        corr_df = compute_correlations(filtered)
        if not corr_df.empty:
            st.markdown("**Formal Correlation Matrix**")
            st.dataframe(corr_df, use_container_width=True, hide_index=True)

    # TAB 4: Course Quality Heatmaps & Gender Comparisons
    with tab4:
        st.subheader("Course Quality Heatmap: Category vs. Course Level")
        heat_mat = category_level_heatmap_matrix(filtered)
        fig_heat = px.imshow(
            heat_mat,
            text_auto=".2f",
            color_continuous_scale="RdYlGn",
            zmin=1.0,
            zmax=5.0,
            aspect="auto",
            labels=dict(x="Course Level", y="Course Category", color="Mean Course Rating"),
        )
        fig_heat.update_layout(height=500)
        st.plotly_chart(fig_heat, use_container_width=True)

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.subheader("Gender vs. Course Level Performance")
            gen_df = gender_level_comparison(filtered)
            fig_gen = px.bar(
                gen_df,
                x="CourseLevel",
                y="AvgCourseRating",
                color="Gender",
                barmode="group",
                text="AvgCourseRating",
                category_orders={"CourseLevel": ["Beginner", "Intermediate", "Advanced"]},
                color_discrete_map={"Female": "#D1495B", "Male": "#1B4965"},
                hover_data=["Enrollments", "ShareWithinGenderPct", "AvgTeacherRating"],
            )
            fig_gen.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_gen.update_layout(yaxis_range=[0, 4.4], height=390)
            st.plotly_chart(fig_gen, use_container_width=True)

        with g_col2:
            st.subheader("Course Rating Spread Across Categories")
            distinct_courses = filtered[
                ["CourseID", "CourseName", "CourseCategory", "CourseLevel", "CourseRating"]
            ].drop_duplicates()
            fig_box = px.box(
                distinct_courses,
                x="CourseRating",
                y="CourseCategory",
                color="CourseCategory",
                points="all",
                hover_name="CourseName",
            )
            fig_box.update_layout(showlegend=False, height=390, xaxis_range=[0.8, 5.2])
            st.plotly_chart(fig_box, use_container_width=True)

    # TAB 5: Expertise-Wise Insights
    with tab5:
        st.subheader("Expertise-Wise Performance & Quality Gaps")
        exp_df = expertise_performance_summary(filtered)

        fig_exp = go.Figure()
        fig_exp.add_trace(
            go.Bar(
                name="Avg Teacher Rating",
                x=exp_df["Expertise"],
                y=exp_df["AvgTeacherRating"],
                marker_color="#1B4965",
            )
        )
        fig_exp.add_trace(
            go.Bar(
                name="Avg Course Rating",
                x=exp_df["Expertise"],
                y=exp_df["AvgCourseRating"],
                marker_color="#E9A03B",
            )
        )
        fig_exp.update_layout(
            barmode="group",
            yaxis_range=[0, 5.2],
            yaxis_title="Mean Rating",
            height=410,
        )
        st.plotly_chart(fig_exp, use_container_width=True)

        m_col1, m_col2 = st.columns([1.2, 1.8])
        with m_col1:
            st.subheader("Domain Expertise Match vs. Mismatch")
            match_df = expertise_match_comparison(filtered)
            fig_match = px.bar(
                match_df,
                x="Alignment",
                y=["AvgTeacherRating", "AvgCourseRating"],
                barmode="group",
                labels={"value": "Mean Rating", "variable": "Metric"},
            )
            fig_match.update_layout(yaxis_range=[0, 5.2], height=350)
            st.plotly_chart(fig_match, use_container_width=True)
            st.dataframe(match_df[["Alignment", "Enrollments", "AvgTeacherRating", "AvgCourseRating"]], use_container_width=True, hide_index=True)

        with m_col2:
            st.subheader("Expertise Domain Benchmark Table")
            show_exp = exp_df.copy()
            for c in ["AvgExperience", "AvgTeacherRating", "TeacherRatingStd", "AvgCourseRating", "AvgMatchPct"]:
                show_exp[c] = show_exp[c].round(2)
            show_exp["TotalRevenue"] = show_exp["TotalRevenue"].round(2)
            st.dataframe(show_exp, use_container_width=True, hide_index=True, height=420)

    # TAB 6: Reports, Downloads & Data Validation
    with tab6:
        st.subheader("Data Integration & Relational Mapping Validation")
        v = data.validation
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Unique Teachers", v["teacher_count"])
        v2.metric("Unique Courses", v["course_count"])
        v3.metric("Total Transactions", f"{v['transaction_count']:,}")
        v4.metric("Unique Teacher-Course Pairs", v["unique_teacher_course_pairs"])

        st.write(
            f"- **Missing Foreign Keys:** Teachers = `{len(v['missing_teacher_ids'])}`, Courses = `{len(v['missing_course_ids'])}`  \n"
            f"- **Null Values Across Sheets:** `{v['null_counts']}`  \n"
            f"- **Mapping Cardinality:** Many-to-Many (Avg `{v['avg_courses_per_teacher']:.2f}` courses/teacher, max `{v['max_courses_per_teacher']}`; "
            f"Avg `{v['avg_teachers_per_course']:.2f}` teachers/course, max `{v['max_teachers_per_course']}`)."
        )

        st.divider()
        st.subheader("Downloadable Deliverables")
        d1, d2 = st.columns(2)
        paper_path = ROOT / "reports" / "EduPro_Research_Paper.pdf"
        exec_path = ROOT / "reports" / "Executive_Summary_Toronto_PFR.pdf"

        with d1:
            st.markdown("**1. Analytical Research Paper (PDF)**")
            st.write("Full EDA, statistical methodology, KPI derivations, concentration risk findings, and recommendations.")
            if paper_path.exists():
                st.download_button(
                    label="Download Research Paper PDF",
                    data=paper_path.read_bytes(),
                    file_name="EduPro_Research_Paper.pdf",
                    mime="application/pdf",
                )
            else:
                st.info("Research Paper PDF is generated via `python scripts/generate_pdfs.py`.")

        with d2:
            st.markdown("**2. Government Stakeholder Executive Summary (PDF)**")
            st.write("Tailored briefing for City of Toronto Parks, Forestry & Recreation leadership and program governance.")
            if exec_path.exists():
                st.download_button(
                    label="Download Toronto PFR Executive Summary PDF",
                    data=exec_path.read_bytes(),
                    file_name="Executive_Summary_Toronto_PFR.pdf",
                    mime="application/pdf",
                )
            else:
                st.info("Executive Summary PDF is generated via `python scripts/generate_pdfs.py`.")


if __name__ == "__main__":
    main()
