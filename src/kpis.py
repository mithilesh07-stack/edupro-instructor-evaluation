"""Core Key Performance Indicators (KPIs) for EduPro evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class EduProKPIs:
    """Structured container for the five core EduPro evaluation KPIs."""

    avg_teacher_rating: float
    weighted_teacher_rating: float
    avg_course_rating: float
    weighted_course_rating: float
    rating_consistency_index: float
    teacher_rating_std: float
    experience_impact_r: Optional[float]
    experience_impact_p: Optional[float]
    experience_slope_per_year: Optional[float]
    enrollment_influence_ratio: Optional[float]
    high_tier_avg_enrollments: Optional[float]
    other_tier_avg_enrollments: Optional[float]
    total_enrollments: int
    active_teachers: int
    active_courses: int
    total_revenue: float


def compute_teacher_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate merged transactions to one row per active instructor."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(
            [
                "TeacherID",
                "TeacherName",
                "Age",
                "Gender",
                "Expertise",
                "YearsOfExperience",
                "TeacherRating",
                "RatingTier",
                "ExperienceBand",
            ],
            as_index=False,
        )
        .agg(
            Enrollments=("TransactionID", "count"),
            UniqueLearners=("UserID", "nunique"),
            UniqueCourses=("CourseID", "nunique"),
            AvgCourseRating=("CourseRating", "mean"),
            CourseRatingStd=("CourseRating", "std"),
            TotalRevenue=("Amount", "sum"),
            ExpertiseMatchRate=("ExpertiseMatch", "mean"),
        )
    )
    grouped["CourseRatingStd"] = grouped["CourseRatingStd"].fillna(0.0)
    # Scale-normalized course rating reliability for each instructor (0-100%)
    grouped["ConsistencyIndex"] = (
        (1.0 - (grouped["CourseRatingStd"] / 4.0)).clip(lower=0.0, upper=1.0) * 100.0
    )
    grouped["ExpertiseMatchPct"] = grouped["ExpertiseMatchRate"] * 100.0
    return grouped.sort_values(
        ["TeacherRating", "Enrollments"], ascending=[False, False]
    ).reset_index(drop=True)


def compute_kpis(df: pd.DataFrame) -> EduProKPIs:
    """Compute the five benchmark KPIs from a (possibly filtered) merged DataFrame."""
    if df.empty:
        return EduProKPIs(
            avg_teacher_rating=0.0,
            weighted_teacher_rating=0.0,
            avg_course_rating=0.0,
            weighted_course_rating=0.0,
            rating_consistency_index=0.0,
            teacher_rating_std=0.0,
            experience_impact_r=None,
            experience_impact_p=None,
            experience_slope_per_year=None,
            enrollment_influence_ratio=None,
            high_tier_avg_enrollments=None,
            other_tier_avg_enrollments=None,
            total_enrollments=0,
            active_teachers=0,
            active_courses=0,
            total_revenue=0.0,
        )

    teacher_df = compute_teacher_summary(df)
    course_df = df[["CourseID", "CourseRating"]].drop_duplicates()

    avg_tr = float(teacher_df["TeacherRating"].mean())
    weighted_tr = float(df["TeacherRating"].mean())
    avg_cr = float(course_df["CourseRating"].mean())
    weighted_cr = float(df["CourseRating"].mean())

    tr_std = float(teacher_df["TeacherRating"].std(ddof=1)) if len(teacher_df) > 1 else 0.0
    consistency_idx = float(np.clip((1.0 - tr_std / 4.0) * 100.0, 0.0, 100.0))

    exp_r: Optional[float] = None
    exp_p: Optional[float] = None
    exp_slope: Optional[float] = None
    if len(teacher_df) >= 3 and teacher_df["YearsOfExperience"].nunique() > 1:
        r_val, p_val = stats.pearsonr(
            teacher_df["YearsOfExperience"], teacher_df["TeacherRating"]
        )
        reg = stats.linregress(
            teacher_df["YearsOfExperience"], teacher_df["TeacherRating"]
        )
        exp_r = float(r_val)
        exp_p = float(p_val)
        exp_slope = float(reg.slope)

    high_mask = teacher_df["TeacherRating"] >= 4.0
    high_avg: Optional[float] = (
        float(teacher_df.loc[high_mask, "Enrollments"].mean()) if high_mask.any() else None
    )
    other_avg: Optional[float] = (
        float(teacher_df.loc[~high_mask, "Enrollments"].mean())
        if (~high_mask).any()
        else None
    )
    influence_ratio: Optional[float] = (
        float(high_avg / other_avg)
        if (high_avg is not None and other_avg is not None and other_avg > 0)
        else None
    )

    return EduProKPIs(
        avg_teacher_rating=avg_tr,
        weighted_teacher_rating=weighted_tr,
        avg_course_rating=avg_cr,
        weighted_course_rating=weighted_cr,
        rating_consistency_index=consistency_idx,
        teacher_rating_std=tr_std,
        experience_impact_r=exp_r,
        experience_impact_p=exp_p,
        experience_slope_per_year=exp_slope,
        enrollment_influence_ratio=influence_ratio,
        high_tier_avg_enrollments=high_avg,
        other_tier_avg_enrollments=other_avg,
        total_enrollments=int(len(df)),
        active_teachers=int(len(teacher_df)),
        active_courses=int(len(course_df)),
        total_revenue=float(df["Amount"].sum()),
    )
