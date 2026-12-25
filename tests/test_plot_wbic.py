"""Tests for the SVG and PNG convergence plots."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from xml.etree import ElementTree

from evaluate_wbic import write_results
from plot_wbic import main, read_results, render_svg


SVG = {"svg": "http://www.w3.org/2000/svg"}
ROWS = (
    ("n-theta", 80, 117, 4.0, 0.08, 0.07, 0.02, 0.03, 0.036),
    ("n-p", 160, 59, 4.0, 0.04, 0.14, 0.01, 0.06, 0.061),
    ("baseline", 160, 117, 4.0, 0.04, 0.07, 0.0, 0.03, 0.03),
    ("n-theta", 40, 117, 4.0, 0.16, 0.07, 0.04, 0.03, 0.05),
)


class PlotTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("rsvg-convert"), "rsvg-convert is unavailable")
    def test_cli_creates_both_directions_and_selects_scale_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "wbic.tsv"
            write_results(source, ROWS)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                main([str(source), "--output", str(source.with_suffix(""))])

            self.assertEqual({path.name for path in Path(directory).iterdir()}, {
                "wbic.tsv", "wbic_theta.svg", "wbic_theta.png", "wbic_p.svg", "wbic_p.png",
            })
            self.assertIn("Angular WBIC convergence uses a linear vertical axis", stderr.getvalue())
            self.assertNotIn("Momentum", stderr.getvalue())
            for direction, grid_counts, scale, fixed in [
                ("theta", [40, 80, 160], "linear", "Nₚ = 117"),
                ("p", [59, 117], "logarithmic", "Nθ = 160"),
            ]:
                with self.subTest(direction=direction):
                    svg = ElementTree.parse(Path(directory) / f"wbic_{direction}.svg")
                    grid = svg.find("svg:g[@class='grid']", SVG)
                    self.assertEqual(grid.get("data-x-scale"), "logarithmic")
                    self.assertEqual(grid.get("data-y-scale"), scale)
                    labels = [text.text for text in grid.findall("svg:text[@text-anchor='middle']", SVG)]
                    self.assertEqual([int(label) for label in labels], grid_counts)
                    markers = svg.findall(".//svg:circle", SVG)
                    self.assertEqual(len(markers), len(grid_counts))
                    marker_x = [float(marker.get("cx")) for marker in markers]
                    self.assertEqual(marker_x, sorted(marker_x))
                    if direction == "theta":
                        self.assertAlmostEqual(marker_x[1] - marker_x[0],
                                               marker_x[2] - marker_x[1], places=2)
                        self.assertEqual(float(markers[-1].get("cy")), 422.0)
                    segments = svg.find("svg:polyline", SVG).get("points").split()
                    self.assertEqual(segments, [f"{m.get('cx')},{m.get('cy')}" for m in markers])
                    text = "".join(svg.getroot().itertext())
                    for parameter in (fixed, "pₘₐₓ = 4.0", "e = 0.65", "M₀ = 0.95", "λ = 1"):
                        self.assertIn(parameter, text)
                    png = (Path(directory) / f"wbic_{direction}.png").read_bytes()
                    self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")

    def test_single_point_renders_on_either_vertical_scale(self):
        for distance in (0.0, 0.2):
            with self.subTest(distance=distance):
                rendered = render_svg("Convergence", "θ", "Nₚ = 117", [(80, distance)], distance > 0)
                svg = ElementTree.fromstring(rendered)
                self.assertEqual(len(svg.findall(".//svg:circle", SVG)), 1)
                self.assertNotIn("nan", rendered.lower())

    def test_input_rejects_inconsistent_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "wbic.tsv"
            for rows, message in [
                (ROWS[:2], "one baseline"),
                ((*ROWS, ROWS[2]), "one baseline"),
                ((*ROWS, ROWS[0]), "duplicate grid"),
                ((*ROWS, ("n-theta", 320, 118, 4.0, 0.02, 0.07, 0.01, 0.03, 0.03)),
                 "fixed baseline"),
                ((*ROWS, ("n-p", 160, 233, 5.0, 0.04, 0.04, 0.0, 0.01, 0.01)),
                 "fixed baseline"),
            ]:
                with self.subTest(message=message):
                    write_results(source, rows)
                    with self.assertRaisesRegex(ValueError, message):
                        read_results(source)


if __name__ == "__main__":
    unittest.main()
