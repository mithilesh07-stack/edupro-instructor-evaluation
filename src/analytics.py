"""Analytical aggregations, correlation tests, and segment matrices for EduPro."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
from scipy import stats

from src.kpis import compute_teacher_summary

EXPERIENCE_BAND_ORDER: List[str] = [
    "1-2 yrs",
    "3-5 yrs",
    "6-10 yrs",
    "11-15 yrs",
    "16+ yrs",
]

TIER_ORDER: List[str] = [
    "High (>=4.0)",
    "Mid (2.5-3.99)",
    "Low (<2.5)",
]


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson and Spearman correlation table across key metrics."""
    teacher_df = compute_teacher_summary(df)
    if len(teacher_df) < 3:
        return pd.DataFrame()

    pairs = [
        ("YearsOfExperience", "TeacherRating", "Instructor Level (n=teachers)"),
        ("YearsOfExperience", "AvgCourseRating", "Instructor Level (n=teachers)"),
        ("TeacherRating", "AvgCourseRating", "Instructor Level (n=teachers)"),
        ("TeacherRating", "Enrollments", "Instructor Level (n=teachers)"),
        ("Age", "TeacherRating", "Instructor Level (n=teachers)"),
    ]
    rows: List[Dict[str, object]] = []
    for x_col, y_col, scope in pairs:
        if teacher_df[x_col].nunique() < 2 or teacher_df[y_col].nunique() < 2:
            continue
        r_val, p_val = stats.pearsonr(teacher_df[x_col], teacher_df[y_col])
        rho_val, sp_p = stats.spearmanr(teacher_df[x_col], teacher_df[y_col])
        rows.append(
            {
                "Metric X": x_col,
                "Metric Y": y_col,
                "Scope": scope,
                "Pearson r": round(float(r_val), 4),
                "Pearson p-value": round(float(p_val), 4),
                "Spearman rho": round(float(rho_val), 4),
                "Spearman p-value": round(float(sp_p), 4),
            }
        )
    return pd.DataFrame(rows)


def experience_band_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize performance and volume across instructor experience bands."""
    teacher_df = compute_teacher_summary(df)
    if teacher_df.empty:
        return pd.DataFrame()

    agg = (
        teacher_df.groupby("ExperienceBand", as_index=False)
        .agg(
            Instructors=("TeacherID", "count"),
            AvgTeacherRating=("TeacherRating", "mean"),
            MedianTeacherRating=("TeacherRating", "median"),
            AvgCourseRating=("AvgCourseRating", "mean"),
            TotalEnrollments=("Enrollments", "sum"),
            AvgEnrollments=("Enrollments", "mean"),
        )
    )
    agg["ExperienceBand"] = pd.Categorical(
        agg["ExperienceBand"], categories=EXPERIENCE_BAND_ORDER, ordered=True
    )
    return agg.sort_values("ExperienceBand").reset_index(drop=True)


def rating_tier_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compare High, Mid, and Low instructor rating tiers on quality and enrollments."""
    teacher_df = compute_teacher_summary(df)
    if teacher_df.empty:
        return pd.DataFrame()

    agg = (
        teacher_df.groupby("RatingTier", as_index=False)
        .agg(
            Instructors=("TeacherID", "count"),
            AvgTeacherRating=("TeacherRating", "mean"),
            AvgCourseRating=("AvgCourseRating", "mean"),
            TotalEnrollments=("Enrollments", "sum"),
            AvgEnrollmentsPerInstructor=("Enrollments", "mean"),
            TotalRevenue=("TotalRevenue", "sum"),
        )
    )
    total_enr = agg["TotalEnrollments"].sum()
    agg["EnrollmentSharePct"] = (
        (agg["TotalEnrollments"] / total_enr) * 100.0 if total_enr > 0 else 0.0
    )
    agg["RatingTier"] = pd.Categorical(
        agg["RatingTier"], categories=TIER_ORDER, ordered=True
    )
    return agg.sort_values("RatingTier").reset_index(drop=True)


def category_level_heatmap_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build Category x CourseLevel matrix of distinct course mean CourseRating."""
    if df.empty:
        return pd.DataFrame()
    courses = df[["CourseID", "CourseCategory", "CourseLevel", "CourseRating"]].drop_duplicates()
    pivot = courses.pivot_table(
        index="CourseCategory",
        columns="CourseLevel",
        values="CourseRating",
        aggfunc="mean",
    )
    ordered_cols = [c for c in ["Beginner", "Intermediate", "Advanced"] if c in pivot.columns]
    return pivot[ordered_cols].sort_index()


def gender_level_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare instructor Gender across CourseLevel on enrollment share and ratings."""
    if df.empty:
        return pd.DataFrame()
    grouped = (
        df.groupby(["Gender", "CourseLevel"], as_index=False)
        .agg(
            Enrollments=("TransactionID", "count"),
            AvgCourseRating=("CourseRating", "mean"),
            AvgTeacherRating=("TeacherRating", "mean"),
        )
    )
    totals = grouped.groupby("Gender")["Enrollments"].transform("sum")
    grouped["ShareWithinGenderPct"] = (grouped["Enrollments"] / totals) * 100.0
    return grouped


def expertise_performance_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate instructor expertise domains against course quality and enrollment demand."""
    teacher_df = compute_teacher_summary(df)
    if teacher_df.empty:
        return pd.DataFrame()

    summary = (
        teacher_df.groupby("Expertise", as_index=False)
        .agg(
            Instructors=("TeacherID", "count"),
            AvgExperience=("YearsOfExperience", "mean"),
            AvgTeacherRating=("TeacherRating", "mean"),
            TeacherRatingStd=("TeacherRating", "std"),
            AvgCourseRating=("AvgCourseRating", "mean"),
            TotalEnrollments=("Enrollments", "sum"),
            AvgMatchPct=("ExpertiseMatchPct", "mean"),
            TotalRevenue=("TotalRevenue", "sum"),
        )
        .sort_values("AvgTeacherRating", ascending=False)
        .reset_index(drop=True)
    )
    summary["TeacherRatingStd"] = summary["TeacherRatingStd"].fillna(0.0)
    return summary


def expertise_match_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare transactions where instructor expertise matches vs differs from CourseCategory."""
    if df.empty:
        return pd.DataFrame()
    out = (
        df.groupby("ExpertiseMatch", as_index=False)
        .agg(
            Enrollments=("TransactionID", "count"),
            AvgCourseRating=("CourseRating", "mean"),
            AvgTeacherRating=("TeacherRating", "mean"),
            TotalRevenue=("Amount", "sum"),
        )
    )
    out["Alignment"] = out["ExpertiseMatch"].map(
        {True: "In-Domain (Matched)", False: "Cross-Domain (Mismatched)"}
    )
    return out
