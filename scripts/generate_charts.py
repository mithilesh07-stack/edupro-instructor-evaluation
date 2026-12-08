"""Generate publication-quality charts from EduPro analytics for PDFs and videos."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    category_level_heatmap_matrix,
    experience_band_breakdown,
    expertise_performance_summary,
    gender_level_comparison,
    rating_tier_breakdown,
)
from src.data_loader import load_edupro_data
from src.kpis import compute_teacher_summary

OUT_DIR = ROOT / "reports" / "figures"

PALETTE = {
    "navy": "#1B4965",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "coral": "#D1495B",
    "slate": "#475569",
    "light": "#E2E8F0",
    "bg": "#FFFFFF",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
        }
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig1_rating_distributions(df: pd.DataFrame, teacher_df: pd.DataFrame) -> None:
    tier_df = rating_tier_breakdown(df)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    bins = np.linspace(1.0, 5.0, 17)
    ax1.hist(
        teacher_df["TeacherRating"],
        bins=bins,
        color=PALETTE["navy"],
        alpha=0.85,
        edgecolor="white",
    )
    ax1.axvline(
        teacher_df["TeacherRating"].mean(),
        color=PALETTE["coral"],
        linestyle="--",
        linewidth=2,
        label=f"Mean = {teacher_df['TeacherRating'].mean():.2f}",
    )
    ax1.axvline(2.5, color=PALETTE["amber"], linestyle=":", linewidth=1.6, label="Low/Mid Cutoff (2.5)")
    ax1.axvline(4.0, color=PALETTE["teal"], linestyle=":", linewidth=1.6, label="High Tier Cutoff (4.0)")
    ax1.set_title("Distribution of Instructor Ratings (n = 60)")
    ax1.set_xlabel("Teacher Rating (1.0 - 5.0)")
    ax1.set_ylabel("Number of Instructors")
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(frameon=True, fontsize=8.8)

    tiers = tier_df["RatingTier"].astype(str).tolist()
    inst_pct = (tier_df["Instructors"] / tier_df["Instructors"].sum() * 100).tolist()
    enr_pct = tier_df["EnrollmentSharePct"].tolist()

    x = np.arange(len(tiers))
    w = 0.36
    b1 = ax2.bar(x - w / 2, inst_pct, width=w, color=PALETTE["slate"], label="% of Instructors")
    b2 = ax2.bar(x + w / 2, enr_pct, width=w, color=PALETTE["teal"], label="% of Enrollments")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Share (%)")
    ax2.set_title("Instructor Headcount vs. Enrollment Share by Tier")
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(frameon=True, fontsize=9)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig1_rating_distributions.png")


def make_fig2_experience_vs_performance(teacher_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9))

    # Left: Experience vs TeacherRating
    ax1.scatter(
        teacher_df["YearsOfExperience"],
        teacher_df["TeacherRating"],
        s=np.clip(teacher_df["Enrollments"] * 0.16, 40, 360),
        c=PALETTE["navy"],
        alpha=0.78,
        edgecolors="white",
        linewidth=0.8,
    )
    m, b = np.polyfit(teacher_df["YearsOfExperience"], teacher_df["TeacherRating"], 1)
    xs = np.linspace(teacher_df["YearsOfExperience"].min(), teacher_df["YearsOfExperience"].max(), 100)
    ax1.plot(xs, m * xs + b, color=PALETTE["coral"], linewidth=2.0, label="OLS Trend (r = 0.598, p < 0.001)")
    for _, row in teacher_df.nlargest(2, "Enrollments").iterrows():
        ax1.annotate(
            f"{row['TeacherName']}\n({row['Enrollments']:,} enr.)",
            xy=(row["YearsOfExperience"], row["TeacherRating"]),
            xytext=(row["YearsOfExperience"] - 6.8, row["TeacherRating"] - 0.55),
            arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.9},
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF7ED", "ec": PALETTE["amber"]},
        )
    ax1.set_title("Tenure vs. Instructor Rating (Bubble = Enrollments)")
    ax1.set_xlabel("Years of Experience")
    ax1.set_ylabel("Teacher Rating")
    ax1.set_ylim(0.7, 5.3)
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)

    # Right: Experience vs AvgCourseRating
    ax2.scatter(
        teacher_df["YearsOfExperience"],
        teacher_df["AvgCourseRating"],
        s=55,
        c=PALETTE["teal"],
        alpha=0.8,
        edgecolors="white",
        linewidth=0.8,
    )
    m2, b2 = np.polyfit(teacher_df["YearsOfExperience"], teacher_df["AvgCourseRating"], 1)
    ax2.plot(xs, m2 * xs + b2, color=PALETTE["slate"], linestyle="--", linewidth=1.8, label="OLS Trend (r = -0.057, p = 0.666)")
    ax2.set_title("Tenure vs. Mean Course Rating (Decoupled)")
    ax2.set_xlabel("Years of Experience")
    ax2.set_ylabel("Mean Course Rating Taught")
    ax2.set_ylim(1.8, 4.3)
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.8)

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig2_experience_vs_performance.png")


def make_fig3_experience_bands(df: pd.DataFrame) -> None:
    band_df = experience_band_breakdown(df)
    fig, ax1 = plt.subplots(figsize=(9.5, 4.6))

    x = np.arange(len(band_df))
    w = 0.36
    b1 = ax1.bar(x - w / 2, band_df["AvgTeacherRating"], width=w, color=PALETTE["navy"], label="Avg Teacher Rating")
    b2 = ax1.bar(x + w / 2, band_df["AvgCourseRating"], width=w, color=PALETTE["teal"], label="Avg Course Rating")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(band_df["ExperienceBand"], band_df["Instructors"])])
    ax1.set_ylim(0, 5.4)
    ax1.set_ylabel("Mean Rating (1.0 - 5.0)")
    ax1.set_title("Performance Across Career Tenure Bands: The 6-Year Inflection Point")
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.8)

    fig.tight_layout()
    save_fig(fig, "fig3_experience_bands_threshold.png")


def make_fig4_course_heatmap(df: pd.DataFrame) -> None:
    mat = category_level_heatmap_matrix(df)
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=1.0,
        vmax=5.0,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Mean Course Rating"},
        ax=ax,
    )
    ax.set_title("Course Quality Heatmap by Category and Level (Distinct Courses = 60)")
    ax.set_xlabel("Course Level")
    ax.set_ylabel("Course Category")
    fig.tight_layout()
    save_fig(fig, "fig4_course_quality_heatmap.png")


def make_fig5_expertise_and_gender(df: pd.DataFrame) -> None:
    exp_df = expertise_performance_summary(df).sort_values("AvgTeacherRating", ascending=True)
    gen_df = gender_level_comparison(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    y = np.arange(len(exp_df))
    ax1.hlines(y=y, xmin=exp_df["AvgCourseRating"], xmax=exp_df["AvgTeacherRating"], color="#94A3B8", linewidth=2)
    ax1.scatter(exp_df["AvgTeacherRating"], y, color=PALETTE["navy"], s=65, label="Avg Teacher Rating", zorder=3)
    ax1.scatter(exp_df["AvgCourseRating"], y, color=PALETTE["amber"], s=65, marker="D", label="Avg Course Rating", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{e} (n={n})" for e, n in zip(exp_df["Expertise"], exp_df["Instructors"])], fontsize=9)
    ax1.set_xlim(1.8, 4.7)
    ax1.set_xlabel("Mean Rating (1.0 - 5.0)")
    ax1.set_title("Instructor Quality vs. Course Quality by Expertise")
    ax1.grid(axis="x", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)

    levels = ["Beginner", "Intermediate", "Advanced"]
    genders = ["Female", "Male"]
    x = np.arange(len(levels))
    w = 0.35
    for idx, gender in enumerate(genders):
        sub = gen_df[gen_df["Gender"] == gender].set_index("CourseLevel").reindex(levels)
        vals = sub["AvgCourseRating"].values
        offset = -w / 2 if idx == 0 else w / 2
        col = PALETTE["coral"] if gender == "Female" else PALETTE["navy"]
        bars = ax2.bar(x + offset, vals, width=w, color=col, alpha=0.88, label=f"{gender} Instructors")
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=8.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(levels)
    ax2.set_ylim(0, 4.2)
    ax2.set_ylabel("Mean Transaction-Weighted Course Rating")
    ax2.set_title("Course Rating by Instructor Gender & Course Level")
    ax2.grid(axis="y", alpha=0.5)
    ax2.legend(frameon=True, fontsize=9)

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig5_expertise_and_gender.png")


def make_fig6_concentration_risk(teacher_df: pd.DataFrame) -> None:
    ordered = teacher_df.sort_values("Enrollments", ascending=False).reset_index(drop=True)
    ordered["Rank"] = np.arange(1, len(ordered) + 1)
    ordered["CumSharePct"] = ordered["Enrollments"].cumsum() / ordered["Enrollments"].sum() * 100.0

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(ordered["Rank"], ordered["CumSharePct"], color=PALETTE["navy"], linewidth=2.5, marker="o", markersize=3.5)
    ax.fill_between(ordered["Rank"], ordered["CumSharePct"], color=PALETTE["teal"], alpha=0.14)
    top2_share = ordered.loc[1, "CumSharePct"]
    ax.scatter([2], [top2_share], color=PALETTE["coral"], s=80, zorder=5)
    ax.annotate(
        f"Top 2 Instructors (3.3% of faculty)\ndrive {top2_share:.1f}% of all enrollments (6,086 / 10,000)",
        xy=(2, top2_share),
        xytext=(10, 52),
        arrowprops={"arrowstyle": "->", "color": PALETTE["coral"], "lw": 1.4},
        fontsize=9.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFF1F2", "ec": PALETTE["coral"]},
    )
    ax.set_title("Platform Enrollment Concentration Across 60 Instructors")
    ax.set_xlabel("Instructor Rank (Sorted by Enrollment Volume)")
    ax.set_ylabel("Cumulative Enrollment Share (%)")
    ax.set_xlim(0, 61)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.5)
    fig.tight_layout()
    save_fig(fig, "fig6_concentration_risk.png")


def main() -> None:
    setup_style()
    data = load_edupro_data()
    teacher_df = compute_teacher_summary(data.merged)

    make_fig1_rating_distributions(data.merged, teacher_df)
    make_fig2_experience_vs_performance(teacher_df)
    make_fig3_experience_bands(data.merged)
    make_fig4_course_heatmap(data.merged)
    make_fig5_expertise_and_gender(data.merged)
    make_fig6_concentration_risk(teacher_df)
    print(f"Generated 6 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
