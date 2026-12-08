"""Generate narrated HD MP4 presentation videos with edge-tts AI audio and project visuals."""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Tuple

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TMP_DIR = REPORTS_DIR / "tmp_video"

W, H = 1920, 1080
NAVY = (27, 73, 101)
TEAL = (42, 157, 143)
DARK = (15, 23, 42)
SLATE = (71, 85, 105)
BG = (248, 250, 252)
WHITE = (255, 255, 255)
BORDER = (203, 213, 225)
AMBER = (233, 160, 59)

VOICE = "en-CA-LiamNeural"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for word in words:
        test = f"{cur} {word}".strip()
        if draw.textlength(test, font=font) <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def render_slide(
    out_path: Path,
    tag: str,
    title: str,
    bullets: List[str],
    chart_file: Optional[str] = None,
    kpi_badges: Optional[List[Tuple[str, str]]] = None,
) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Top header bar
    draw.rectangle([0, 0, W, 130], fill=NAVY)
    draw.rectangle([0, 130, W, 138], fill=TEAL)

    f_tag = load_font(24, bold=True)
    f_title = load_font(44, bold=True)
    f_body = load_font(31, bold=False)
    f_kpi_lbl = load_font(22, bold=True)
    f_kpi_val = load_font(38, bold=True)
    f_foot = load_font(22, bold=False)

    draw.text((70, 22), tag.upper(), fill=(167, 243, 208), font=f_tag)
    draw.text((70, 58), title, fill=WHITE, font=f_title)

    has_chart = chart_file is not None and (FIG_DIR / chart_file).exists()
    text_max_w = 780 if has_chart else 1740

    y = 185
    if kpi_badges:
        card_w = (1780 - (len(kpi_badges) - 1) * 24) // len(kpi_badges)
        for idx, (lbl, val) in enumerate(kpi_badges):
            cx = 70 + idx * (card_w + 24)
            draw.rounded_rectangle([cx, y, cx + card_w, y + 135], radius=14, fill=WHITE, outline=BORDER, width=2)
            draw.rectangle([cx, y, cx + 10, y + 135], fill=TEAL)
            draw.text((cx + 28, y + 22), lbl, fill=SLATE, font=f_kpi_lbl)
            draw.text((cx + 28, y + 62), val, fill=NAVY, font=f_kpi_val)
        y += 175

    for b in bullets:
        draw.ellipse([72, y + 14, 86, y + 28], fill=TEAL)
        lines = wrap_text(draw, b, f_body, text_max_w)
        for line in lines:
            draw.text((108, y), line, fill=DARK, font=f_body)
            y += 42
        y += 22

    if has_chart and chart_file is not None:
        chart_img = Image.open(FIG_DIR / chart_file).convert("RGB")
        box_x, box_y, box_w, box_h = 910, 180, 940, 770
        draw.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=16, fill=WHITE, outline=BORDER, width=2)
        chart_img.thumbnail((box_w - 40, box_h - 40), Image.Resampling.LANCZOS)
        px = box_x + (box_w - chart_img.width) // 2
        py = box_y + (box_h - chart_img.height) // 2
        img.paste(chart_img, (px, py))

    # Footer
    draw.line([70, H - 65, W - 70, H - 65], fill=BORDER, width=2)
    draw.text(
        (70, H - 48),
        "EduPro Instructor Performance & Course Quality Evaluation  |  Toronto Parks, Forestry & Recreation Stakeholder Alignment",
        fill=SLATE,
        font=f_foot,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


async def synth_audio(text: str, mp3_path: Path) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    comm = edge_tts.Communicate(text=text, voice=VOICE, rate="+4%")
    await comm.save(str(mp3_path))


async def build_video(slides: List[dict], out_mp4: Path, prefix: str) -> None:
    slide_dir = TMP_DIR / prefix
    slide_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    # Synthesize all slide audio tracks concurrently
    audio_tasks = []
    for i, s in enumerate(slides):
        mp3 = slide_dir / f"slide_{i:02d}.mp3"
        audio_tasks.append(synth_audio(s["narration"], mp3))
    await asyncio.gather(*audio_tasks)

    segment_paths: List[Path] = []
    for i, s in enumerate(slides):
        png = slide_dir / f"slide_{i:02d}.png"
        mp3 = slide_dir / f"slide_{i:02d}.mp3"
        seg = slide_dir / f"seg_{i:02d}.mp4"
        render_slide(
            png,
            tag=s["tag"],
            title=s["title"],
            bullets=s["bullets"],
            chart_file=s.get("chart"),
            kpi_badges=s.get("kpis"),
        )
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-loop",
                "1",
                "-framerate",
                "2",
                "-i",
                str(png),
                "-i",
                str(mp3),
                "-c:v",
                "libx264",
                "-tune",
                "stillimage",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-ar",
                "44100",
                "-shortest",
                str(seg),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        segment_paths.append(seg)

    concat_list = slide_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in segment_paths),
        encoding="utf-8",
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def project_explanation_slides() -> List[dict]:
    return [
        {
            "tag": "Project Walkthrough",
            "title": "EduPro Instructor & Course Quality Evaluation",
            "bullets": [
                "Evaluates 60 instructors, 60 courses, 3,000 learners, and 10,000 enrollments from the 2025 operational workbook.",
                "Shifts focus from raw learner traffic toward instructor effectiveness, tenure payoff, and curriculum quality.",
                "Built in Python with modular validation, statistical testing, PDF reporting, and a live Streamlit dashboard.",
                "Aligned with evidence-based program governance at City of Toronto Parks, Forestry & Recreation.",
            ],
            "kpis": [
                ("Avg Teacher Rating", "3.13 / 5.0"),
                ("Avg Course Rating", "3.10 / 5.0"),
                ("Consistency Index", "76.3%"),
                ("Experience Impact", "r = +0.598"),
                ("Influence Ratio", "9.55x"),
            ],
            "narration": (
                "Hello and welcome to the walkthrough of our EduPro Instructor Performance and Course Quality Evaluation project. "
                "Most online platforms look mainly at total sign-ups, which hides whether learners are actually getting consistent instruction. "
                "Using 10,000 enrollment records across 60 instructors and 60 courses, we built an end-to-end analytics pipeline, "
                "a live Streamlit dashboard, a research paper, and an executive briefing tailored for City of Toronto Parks, Forestry and Recreation."
            ),
        },
        {
            "tag": "Data Integration & Tiers",
            "title": "Relational Joins & Rating Distribution",
            "bullets": [
                "Validated 100% referential integrity across Teachers, Courses, and Transactions (887 unique Teacher-Course pairs).",
                "Instructor ratings average 3.13 (SD = 0.95): 18.3% High (>=4.0), 56.7% Mid (2.5-3.99), and 25.0% Low (<2.5).",
                "High-rated instructors capture 68.2% of all enrollments and $627,330 in revenue.",
                "Even Low-rated teachers still absorb 1,180 enrollments, highlighting a clear quality-routing gap.",
            ],
            "chart": "fig1_rating_distributions.png",
            "narration": (
                "First, we joined the Teachers, Courses, and Transactions sheets and verified zero missing keys or null values. "
                "The data forms a many-to-many structure with 887 unique teacher-course pairs. "
                "As shown on the right chart, just 18.3 percent of instructors sit in the High tier of 4.0 or above, "
                "yet they capture 68.2 percent of platform enrollments, while 25 percent of faculty fall below 2.5."
            ),
        },
        {
            "tag": "Experience vs Performance",
            "title": "The 6-Year Inflection Point & Static Course Decoupling",
            "bullets": [
                "Years of Experience strongly correlates with Teacher Rating (Pearson r = 0.598, p < 0.0001).",
                "Ratings dip in years 3-5 (2.19 avg) before jumping sharply at the 6-10 year mark (3.71 avg).",
                "Ratings plateau at 11-15 years (3.64 avg), revealing diminishing returns from tenure alone.",
                "Instructor tenure has zero correlation with static Course Rating (r = -0.057) — curriculum needs separate audits.",
            ],
            "chart": "fig2_experience_vs_performance.png",
            "narration": (
                "Next, we tested whether experience pays off. Instructor tenure strongly predicts teacher rating with a Pearson correlation of 0.598. "
                "Breaking tenure into career bands revealed a dip during years three to five, followed by a sharp jump after year six. "
                "However, the right-hand plot shows a critical finding: neither tenure nor teacher rating correlates with course rating, "
                "because each course shares a single static rating across up to 30 different instructors."
            ),
        },
        {
            "tag": "Course Quality & Concentration Risk",
            "title": "Category Heatmaps & Key-Person Dependency",
            "bullets": [
                "Marketing (3.72) and Digital Marketing (3.66) lead; Advanced courses lag (2.81), especially Project Management (1.23).",
                "Two veteran instructors (TC00042 Yolanda Levine & TC00040 Kimberly Miller) drive 60.9% of all enrollments (6,086 / 10,000).",
                "Teaching 55 courses each drops cross-platform expertise alignment to just 41.1%.",
                "Streamlit app lets stakeholders toggle these 2 outliers on/off, filter by expertise/level, and download PDFs.",
            ],
            "chart": "fig6_concentration_risk.png",
            "narration": (
                "Finally, our heatmap and concentration analysis uncovered two operational bottlenecks. "
                "Advanced courses average just 2.81, dragged down by Advanced Project Management at 1.23 and Finance at 1.59. "
                "Even more striking, just two instructors account for 60.9 percent of all 10,000 enrollments across 55 courses each, "
                "pushing domain expertise alignment down to 41.1 percent. In our Streamlit dashboard, users can filter by expertise, "
                "category, level, and rating range, and even toggle those two outliers off to inspect the remaining 58 instructors. Thank you!"
            ),
        },
    ]


def internship_experience_slides() -> List[dict]:
    return [
        {
            "tag": "Internship Reflection",
            "title": "Internship Experience, Learnings & Feedback",
            "bullets": [
                "Completed end-to-end analytics capstone on EduPro instructor and course quality evaluation.",
                "Translated raw multi-sheet operational logs into tested KPIs, interactive visuals, and government briefings.",
                "Practiced stakeholder framing for City of Toronto Parks, Forestry & Recreation's Policy and Data Analytics mandate.",
            ],
            "narration": (
                "Hi everyone. In this short reflection, I want to share my experience, key technical learnings, and feedback "
                "from building the EduPro Instructor Performance and Course Quality Evaluation project during my internship."
            ),
        },
        {
            "tag": "Technical Learnings",
            "title": "What Working on Real Relational Data Taught Me",
            "bullets": [
                "Lesson 1 — Always validate join cardinality: discovering 887 many-to-many pairs prevented misattributing static course scores.",
                "Lesson 2 — Look past headline averages: a 9.55x enrollment ratio looked like broad merit until Pareto analysis exposed a 60.9% two-person skew.",
                "Lesson 3 — Engineering discipline matters: modular src/ packages, unit tests, and reproducible chart/PDF scripts kept everything verifiable.",
            ],
            "chart": "fig4_course_quality_heatmap.png",
            "narration": (
                "Three technical lessons stood out during this project. First, checking join cardinality early saved us from misinterpreting "
                "static course ratings as individual instructor scores. Second, looking beyond headline KPIs revealed that two veteran "
                "instructors carried 60.9 percent of total enrollment volume, which completely changes staffing recommendations. "
                "Third, structuring the codebase with reusable Python modules and automated unit tests made the Streamlit app and reports consistent."
            ),
        },
        {
            "tag": "Stakeholder Impact & Feedback",
            "title": "Connecting Analytics to Decision-Making",
            "bullets": [
                "Writing both a technical research paper and a 90-day municipal briefing sharpened how I tailor insights for executives.",
                "Feedback for future cohorts: pairing transaction logs with per-session learner feedback would unlock richer causal models.",
                "Overall, this internship strengthened my skills in Python analytics, statistical testing, Streamlit UI, and data storytelling.",
            ],
            "chart": "fig3_experience_bands_threshold.png",
            "narration": (
                "Writing both a detailed research paper and a concise executive briefing for City of Toronto Parks, Forestry and Recreation "
                "taught me how to connect statistical findings—like the six-year tenure inflection point—directly to practical coaching and "
                "curriculum audits. My constructive feedback on the dataset is that capturing ratings per teacher-course pair rather than "
                "a single static course score would make future evaluations even sharper. Overall, it has been a rewarding hands-on internship. Thank you!"
            ),
        },
    ]


def main() -> None:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    asyncio.run(
        build_video(
            project_explanation_slides(),
            REPORTS_DIR / "Project_Explanation_Video.mp4",
            "project_explainer",
        )
    )
    asyncio.run(
        build_video(
            internship_experience_slides(),
            REPORTS_DIR / "Internship_Experience_Video.mp4",
            "internship_exp",
        )
    )
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    print("Generated both narrated MP4 videos in reports/")


if __name__ == "__main__":
    main()
