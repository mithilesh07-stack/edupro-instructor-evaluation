"""Unit tests for EduPro data loading, KPIs, and analytical modules."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    category_level_heatmap_matrix,
    compute_correlations,
    experience_band_breakdown,
    expertise_performance_summary,
    rating_tier_breakdown,
)
from src.data_loader import load_edupro_data
from src.kpis import compute_kpis, compute_teacher_summary


class TestEduProAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_edupro_data()

    def test_referential_integrity(self) -> None:
        v = self.data.validation
        self.assertEqual(v["teacher_count"], 60)
        self.assertEqual(v["course_count"], 60)
        self.assertEqual(v["transaction_count"], 10000)
        self.assertEqual(v["missing_teacher_ids"], [])
        self.assertEqual(v["missing_course_ids"], [])
        self.assertEqual(sum(v["null_counts"].values()), 0)

    def test_core_kpis(self) -> None:
        kpis = compute_kpis(self.data.merged)
        self.assertAlmostEqual(kpis.avg_teacher_rating, 3.125, places=3)
        self.assertAlmostEqual(kpis.avg_course_rating, 3.0978, places=3)
        self.assertGreater(kpis.rating_consistency_index, 70.0)
        self.assertAlmostEqual(kpis.experience_impact_r, 0.5980, places=3)
        self.assertGreater(kpis.enrollment_influence_ratio, 9.0)
        self.assertEqual(kpis.total_enrollments, 10000)

    def test_teacher_summary_concentration(self) -> None:
        ts = compute_teacher_summary(self.data.merged)
        self.assertEqual(len(ts), 60)
        top2 = ts.sort_values("Enrollments", ascending=False).head(2)
        self.assertEqual(int(top2["Enrollments"].sum()), 6086)

    def test_breakdowns_non_empty(self) -> None:
        self.assertFalse(compute_correlations(self.data.merged).empty)
        self.assertEqual(len(experience_band_breakdown(self.data.merged)), 5)
        self.assertEqual(len(rating_tier_breakdown(self.data.merged)), 3)
        self.assertEqual(category_level_heatmap_matrix(self.data.merged).shape, (12, 3))
        self.assertEqual(len(expertise_performance_summary(self.data.merged)), 12)


if __name__ == "__main__":
    unittest.main()
