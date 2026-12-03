"""Tests for the per-tree directional gap-fraction runner."""

import csv
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from decimal import Decimal
from unittest import mock

import numpy as np

from test_cc_lai_alteration import REAL_GEOMETRY_AVAILABLE

if REAL_GEOMETRY_AVAILABLE:
    from cc_lai_alteration import GapFraction
    from run_tree_gap_fraction import (
        angle_grid,
        calculate_tree,
        read_tree_meshes,
        scene_trees,
    )
    from scene_io import SceneReader


ROOT = pathlib.Path(__file__).resolve().parent
SCRIPT = ROOT / "run_tree_gap_fraction.py"


@unittest.skipUnless(REAL_GEOMETRY_AVAILABLE, "requires Shapely and SciPy")
class TreeGapFractionRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = pathlib.Path(self.temp_dir.name)
        self.scene = self.root / "scene.xml"
        self.wood = self.root / "wood"
        self.leaves = self.root / "leaves"
        self.wood.mkdir()
        self.leaves.mkdir()
        self.output = self.root / "output"

    def write_cube(self, path, shift=0.0):
        vertices = [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ]
        faces = [
            (1, 2, 3),
            (1, 3, 4),
            (5, 6, 7),
            (5, 7, 8),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 4, 8),
            (3, 8, 7),
            (4, 1, 5),
            (4, 5, 8),
        ]
        if path.suffix == ".ply":
            lines = [
                "ply",
                "format ascii 1.0",
                f"element vertex {len(vertices)}",
                "property float x",
                "property float y",
                "property float z",
                f"element face {len(faces)}",
                "property list uchar int vertex_indices",
                "end_header",
            ]
            lines.extend(f"{x + shift} {y} {z}" for x, y, z in vertices)
            lines.extend(f"3 {a - 1} {b - 1} {c - 1}" for a, b, c in faces)
        else:
            lines = [f"v {x + shift} {y} {z}" for x, y, z in vertices]
            lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_scene(self, paths):
        root = ET.Element("scene")
        for path in paths:
            ET.SubElement(
                root,
                "param",
                {"key": "filepath", "value": str(path.relative_to(self.root))},
            )
        ET.ElementTree(root).write(self.scene)

    def command(self):
        return [
            sys.executable,
            str(SCRIPT),
            "--scene",
            str(self.scene),
            "--output-dir",
            str(self.output),
            "--theta-min",
            "-90",
            "--theta-max",
            "90",
            "--theta-step",
            "45",
            "--phi-min",
            "0",
            "--phi-max",
            "360",
            "--phi-step",
            "180",
            "--alpha",
            "2",
            "--cores",
            "2",
        ]

    def run_command(self):
        return subprocess.run(
            self.command(),
            cwd=self.root,
            capture_output=True,
            text=True,
            env=os.environ.copy(),
            timeout=60,
        )

    def test_exact_grid_and_invalid_range(self):
        self.assertEqual(
            angle_grid("-0.2", "0.2", "0.1", "theta"),
            tuple(Decimal(value) for value in ("-0.2", "-0.1", "0.0", "0.1", "0.2")),
        )
        for start, end, step in (("0", "1", "0.3"), ("0", "1", "0"), ("nan", "1", "1")):
            with self.subTest(start=start, step=step), self.assertRaises(ValueError):
                angle_grid(start, end, step, "theta")

    def test_scene_mesh_grouping_requires_one_wood_mesh(self):
        leaf = self.leaves / "tree_3_leaves.obj"
        self.write_cube(leaf)
        self.write_scene([leaf])
        with self.assertRaisesRegex(ValueError, "no wood mesh"):
            scene_trees(self.scene)

        wood = self.wood / "tree_3_mesh.obj"
        self.write_cube(wood)
        self.write_scene([leaf, wood, wood])
        with self.assertRaisesRegex(ValueError, "Multiple wood meshes"):
            scene_trees(self.scene)

    def test_scene_rejects_tree_transformations(self):
        wood = self.wood / "tree_3_mesh.obj"
        self.write_cube(wood)
        self.scene.write_text(
            '<scene><part><filter type="objloader">'
            '<param key="filepath" value="wood/tree_3_mesh.obj"/>'
            '</filter><filter type="rotate"/></part></scene>',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "transformations are not applied"):
            scene_trees(self.scene)

    def test_invalid_face_indices_cannot_reference_the_other_mesh(self):
        wood = self.wood / "tree_1_mesh.obj"
        leaf = self.leaves / "tree_1_leaves.obj"
        wood.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n", encoding="utf-8")
        self.write_cube(leaf)
        with self.assertRaisesRegex(ValueError, "invalid face indices"):
            read_tree_meshes(SceneReader(self.scene), [wood, leaf])

    def test_equivalent_directions_are_calculated_once_per_tree(self):
        wood = self.wood / "tree_1_mesh.obj"
        self.write_cube(wood)
        self.write_scene([wood])
        theta = tuple(map(Decimal, ("-90", "0", "90")))
        phi = tuple(map(Decimal, ("0", "180", "360")))
        with mock.patch.object(
            GapFraction, "calculate_gap_fraction", return_value=(0.5, 1, 2)
        ) as calculate:
            result = calculate_tree(self.scene, [wood], theta, phi, 0.2)
        self.assertEqual(calculate.call_count, 2)
        self.assertEqual(result, [[0.5] * 3] * 3)

    def test_parallel_cli_writes_paired_and_wood_only_trees(self):
        wood1 = self.wood / "tree_1_mesh.obj"
        leaf1 = self.leaves / "tree_1_leaves.obj"
        wood2 = self.wood / "tree_2_mesh.ply"
        unreferenced = self.wood / "tree_3_mesh.obj"
        for path, shift in ((wood1, 0), (leaf1, 0.5), (wood2, 0), (unreferenced, 0)):
            self.write_cube(path, shift)
        self.write_scene([wood1, leaf1, wood2])

        completed = self.run_command()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            sorted(path.name for path in self.output.iterdir()),
            ["tree_1_gap_fraction.csv", "tree_2_gap_fraction.csv"],
        )
        reader = SceneReader(self.scene)
        gap = GapFraction(self.scene)
        for tree_id, meshes in ((1, [wood1, leaf1]), (2, [wood2])):
            path = self.output / f"tree_{tree_id}_gap_fraction.csv"
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[0], ["theta_deg / phi_deg", "0", "180", "360"])
            self.assertEqual(
                [row[0] for row in rows[1:]], ["-90", "-45", "0", "45", "90"]
            )
            vertices, faces = read_tree_meshes(reader, meshes)
            for row in rows[1:]:
                for phi, value in zip((0, 180, 360), row[1:], strict=True):
                    expected = gap.calculate_gap_fraction(
                        vertices, faces, 90 - float(row[0]), phi, alpha_radius=2
                    )[0]
                    self.assertAlmostEqual(float(value), expected, places=10)

        second_run = self.run_command()
        self.assertNotEqual(second_run.returncode, 0)
        self.assertIn("Output already exists", second_run.stderr)

    def test_failed_tree_is_reported_without_incomplete_csv(self):
        good = self.wood / "tree_1_mesh.obj"
        bad = self.wood / "tree_2_mesh.obj"
        self.write_cube(good)
        bad.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n", encoding="utf-8")
        self.write_scene([good, bad])

        completed = self.run_command()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Tree 2 failed", completed.stderr)
        self.assertTrue((self.output / "tree_1_gap_fraction.csv").is_file())
        self.assertFalse((self.output / "tree_2_gap_fraction.csv").exists())


if __name__ == "__main__":
    unittest.main()
