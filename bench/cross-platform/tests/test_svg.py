"""Tests for the chart primitives (analysis/svg.py).

Run from the repository root: python3 bench/cross-platform/tests/test_svg.py
"""

from __future__ import annotations

import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import svg  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"


class TicksTest(unittest.TestCase):
    def test_ticks_are_round_and_cover_the_range(self) -> None:
        self.assertEqual(svg.nice_ticks(0, 5.65), [0, 2, 4, 6])
        self.assertEqual(svg.nice_ticks(0, 864), [0, 200, 400, 600, 800, 1000])
        self.assertEqual(svg.nice_ticks(0.3, 0.71), [0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        self.assertEqual(svg.nice_ticks(12, 13), [12, 12.2, 12.4, 12.6, 12.8, 13])

    def test_an_empty_range_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            svg.nice_ticks(3, 3)

    def test_tick_labels_use_separators_and_drop_trailing_zeros(self) -> None:
        self.assertEqual([svg.tick_label(v) for v in (0, 1000, 2.5, 0.25, 12.0)], ["0", "1,000", "2.5", "0.25", "12"])


class ScaleTest(unittest.TestCase):
    def test_linear_and_inverted_mapping(self) -> None:
        x = svg.Scale(0, 10, 100, 200)
        y = svg.Scale(0, 10, 300, 100)  # a y axis: larger values sit higher
        self.assertEqual((x(0), x(5), x(10)), (100, 150, 200))
        self.assertEqual((y(0), y(5), y(10)), (300, 200, 100))

    def test_log_mapping_spaces_powers_evenly(self) -> None:
        s = svg.Scale(32, 1024, 0, 500, log=True)
        self.assertAlmostEqual(s(32), 0)
        self.assertAlmostEqual(s(64), 100)
        self.assertAlmostEqual(s(1024), 500)

    def test_bad_domains_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            svg.Scale(1, 1, 0, 1)
        with self.assertRaises(ValueError):
            svg.Scale(0, 1, 0, 1, log=True)


class ShapesTest(unittest.TestCase):
    def test_coordinates_are_short_and_stable(self) -> None:
        self.assertEqual([svg.num(v) for v in (1.0, 1.005, -0.001, 2.345678)], ["1", "1", "0", "2.35"])
        with self.assertRaises(ValueError):
            svg.num(float("nan"))

    def test_a_step_function_holds_each_value_until_the_next_point(self) -> None:
        self.assertEqual(svg.steps_after([(0, 0), (1, 1), (2, 0.5)]),
                         [(0, 0), (1, 0), (1, 1), (2, 1), (2, 0.5)])

    def test_a_band_closes_upper_then_lower_reversed(self) -> None:
        d = svg.band([(0, 1), (1, 2)], [(0, 0), (1, 0.5)], "band s1")
        self.assertIn('d="M0 1 L1 2 L1 0.5 L0 0 Z"', d)

    def test_unknown_marker_shapes_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            svg.marker(0, 0, "dot s1", "star")


class DocumentTest(unittest.TestCase):
    def test_the_document_is_valid_xml_with_an_accessible_name_and_escaped_text(self) -> None:
        body = [svg.text(10, 10, "a < b & c"), *svg.legend(10, 80, [("MetalPuffer", "s1", "line"),
                                                                     ("PufferLib", "s2", "circle")])]
        root = ET.fromstring(svg.document(400, 100, "Title & more", "Sub", "What it shows", body))
        self.assertEqual(root.find(f"{NS}title").text, "Title & more")
        self.assertEqual(root.find(f"{NS}desc").text, "What it shows")
        texts = [t.text for t in root.iter(f"{NS}text")]
        self.assertIn("a < b & c", texts)
        self.assertEqual(texts.count("MetalPuffer") + texts.count("PufferLib"), 2)
        self.assertIn("prefers-color-scheme: dark", root.find(f"{NS}style").text)


if __name__ == "__main__":
    unittest.main()
