"""Data loading, schema validation, and relational integration for EduPro."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "edupro_dataset.xlsx"


@dataclass(frozen=True)
class EduProData:
    """Container holding raw sheets, integrated transactions, and entity summaries."""

    teachers: pd.DataFrame
    courses: pd.DataFrame
    transactions: pd.DataFrame
    users: pd.DataFrame
    merged: pd.DataFrame
    validation: Dict[str, object]


def validate_mapping(
    teachers: pd.DataFrame, courses: pd.DataFrame, transactions: pd.DataFrame
) -> Dict[str, object]:
    """Verify referential integrity and summarize Teacher-Course mapping cardinality."""
    missing_teachers = set(transactions["TeacherID"]) - set(teachers["TeacherID"])
    missing_courses = set(transactions["CourseID"]) - set(courses["CourseID"])
    unused_teachers = set(teachers["TeacherID"]) - set(transactions["TeacherID"])
    unused_courses = set(courses["CourseID"]) - set(transactions["CourseID"])

    tc_pairs = transactions[["TeacherID", "CourseID"]].drop_duplicates()
    courses_per_teacher = tc_pairs.groupby("TeacherID")["CourseID"].count()
    teachers_per_course = tc_pairs.groupby("CourseID")["TeacherID"].count()

    return {
        "teacher_count": int(len(teachers)),
        "course_count": int(len(courses)),
        "transaction_count": int(len(transactions)),
        "missing_teacher_ids": sorted(missing_teachers),
        "missing_course_ids": sorted(missing_courses),
        "unused_teacher_ids": sorted(unused_teachers),
        "unused_course_ids": sorted(unused_courses),
        "unique_teacher_course_pairs": int(len(tc_pairs)),
        "avg_courses_per_teacher": float(courses_per_teacher.mean()),
        "max_courses_per_teacher": int(courses_per_teacher.max()),
        "avg_teachers_per_course": float(teachers_per_course.mean()),
        "max_teachers_per_course": int(teachers_per_course.max()),
        "null_counts": {
            "Teachers": int(teachers.isnull().sum().sum()),
            "Courses": int(courses.isnull().sum().sum()),
            "Transactions": int(transactions.isnull().sum().sum()),
        },
    }


def assign_rating_tier(rating: float) -> str:
    """Map numeric TeacherRating into High, Mid, or Low performance tier."""
    if rating >= 4.0:
        return "High (>=4.0)"
    if rating >= 2.5:
        return "Mid (2.5-3.99)"
    return "Low (<2.5)"


def assign_experience_band(years: float) -> str:
    """Group YearsOfExperience into career tenure bands."""
    if years <= 2:
        return "1-2 yrs"
    if years <= 5:
        return "3-5 yrs"
    if years <= 10:
        return "6-10 yrs"
    if years <= 15:
        return "11-15 yrs"
    return "16+ yrs"


def load_edupro_data(data_path: Path | str = DEFAULT_DATA_PATH) -> EduProData:
    """Load the EduPro Excel workbook, validate joins, and enrich merged records."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    teachers = pd.read_excel(path, sheet_name="Teachers")
    courses = pd.read_excel(path, sheet_name="Courses")
    transactions = pd.read_excel(path, sheet_name="Transactions")
    users = pd.read_excel(path, sheet_name="Users")

    validation = validate_mapping(teachers, courses, transactions)

    merged = (
        transactions.merge(teachers, on="TeacherID", how="left")
        .merge(courses, on="CourseID", how="left")
    )
    merged["TransactionDate"] = pd.to_datetime(merged["TransactionDate"])
    merged["RatingTier"] = merged["TeacherRating"].apply(assign_rating_tier)
    merged["ExperienceBand"] = merged["YearsOfExperience"].apply(assign_experience_band)
    merged["ExpertiseMatch"] = merged["Expertise"] == merged["CourseCategory"]

    return EduProData(
        teachers=teachers,
        courses=courses,
        transactions=transactions,
        users=users,
        merged=merged,
        validation=validation,
    )
