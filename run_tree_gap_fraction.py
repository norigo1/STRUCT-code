"""Calculate directional gap fractions for individual trees in a scene."""

import argparse
import csv
import os
import re
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree as ET

if __name__ == "__main__":
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np

from cc_lai_alteration import GapFraction
from scene_io import SceneReader


def angle_grid(start, end, step, name):
    """Return an inclusive grid, rejecting ranges not divisible by the spacing."""
    try:
        start, end, step = (Decimal(str(value)) for value in (start, end, step))
    except InvalidOperation as exc:
        raise ValueError(f"{name} angles and spacing must be numbers") from exc
    if not all(value.is_finite() for value in (start, end, step)):
        raise ValueError(f"{name} angles and spacing must be finite")
    if step <= 0 or end < start:
        raise ValueError(
            f"{name} spacing must be positive and start must not exceed end"
        )
    intervals = (end - start) / step
    if intervals != intervals.to_integral_value():
        raise ValueError(f"{name} range must be evenly divisible by its spacing")
    return tuple(start + i * step for i in range(int(intervals) + 1))


def scene_trees(scene):
    """Group referenced tree meshes by numeric tree ID."""
    reader = SceneReader(scene)
    trees = {}
    for reference in reader.read_scene():
        path = Path(reader.resolve_filepath(reference))
        parts = {part.lower() for part in path.parts[:-1]}
        match = re.match(r"^tree_(\d+)(?:_|\.|$)", path.name, re.IGNORECASE)
        if not match:
            if parts & {"leaves", "wood", "snags"} and path.suffix.lower() in {
                ".obj",
                ".ply",
            }:
                raise ValueError(f"Cannot identify tree ID from mesh: {path}")
            continue
        if parts & {"leaves"} or re.search(r"_(?:leaf|leaves)(?:\.|_)", path.name):
            kind = "leaves"
        elif parts & {"wood", "snags"} or re.search(
            r"_(?:wood|stem|mesh)(?:\.|_)", path.name
        ):
            kind = "wood"
        else:
            raise ValueError(f"Cannot identify leaf or wood mesh: {path}")
        if path.suffix.lower() not in {".obj", ".ply"}:
            raise ValueError(f"Unsupported tree mesh format: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Referenced tree mesh does not exist: {path}")
        tree_id = int(match.group(1))
        meshes = trees.setdefault(tree_id, {})
        if kind in meshes:
            raise ValueError(f"Multiple {kind} meshes for tree {tree_id}")
        meshes[kind] = path.resolve()

    if not trees:
        raise ValueError("No tree meshes were found in the scene")
    for tree_id, meshes in trees.items():
        if "wood" not in meshes:
            raise ValueError(f"Tree {tree_id} has a leaf mesh but no wood mesh")

    tree_paths = {path for meshes in trees.values() for path in meshes.values()}
    for part in ET.parse(scene).iter("part"):
        references = [
            Path(reader.resolve_filepath(param.get("value"))).resolve()
            for param in part.iter("param")
            if param.get("key") == "filepath"
        ]
        if not tree_paths.intersection(references):
            continue
        for scene_filter in part.iter("filter"):
            filter_type = scene_filter.get("type")
            if filter_type not in {"objloader", "plyloader"}:
                raise ValueError(
                    f"Unsupported tree scene filter {filter_type!r}; "
                    "mesh transformations are not applied"
                )
            for param in scene_filter.iter("param"):
                if param.get("key") == "up" and param.get("value", "").lower() != "z":
                    raise ValueError("Tree meshes must use the Z-up coordinate system")
    return trees


def read_tree_meshes(reader, meshes):
    """Read exactly the meshes referenced for one tree."""
    vertices = []
    faces = []
    offset = 0
    for path in meshes:
        if path.suffix.lower() == ".obj":
            mesh_vertices, mesh_faces = reader.read_obj(path)
        else:
            mesh_vertices, mesh_faces = reader.read_ply(path)
        mesh_vertices = np.asarray(mesh_vertices, dtype=float)
        mesh_faces = np.asarray(mesh_faces, dtype=int)
        if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
            raise ValueError(f"Tree mesh has no valid vertices: {path}")
        if mesh_faces.ndim != 2 or mesh_faces.shape[1] != 3:
            raise ValueError(f"Tree mesh has no valid triangular faces: {path}")
        if np.any(mesh_faces < 1) or np.any(mesh_faces > len(mesh_vertices)):
            raise ValueError(f"Tree mesh has invalid face indices: {path}")
        vertices.append(mesh_vertices)
        faces.append(mesh_faces + offset)
        offset += len(mesh_vertices)
    return np.vstack(vertices), np.vstack(faces)


def canonical_direction(theta, phi):
    """Map equivalent signed-elevation viewing directions to one direction."""
    phi %= Decimal(360)
    if theta < 0:
        theta = -theta
        phi = (phi + 180) % 360
    if theta == 90:
        phi = Decimal(0)
    elif theta == 0:
        phi %= Decimal(180)
    return theta, phi


def calculate_tree(scene, meshes, theta_values, phi_values, alpha_radius):
    """Calculate all requested angles for one tree in a worker process."""
    reader = SceneReader(scene)
    vertices, faces = read_tree_meshes(reader, meshes)
    analysis = GapFraction(scene)
    cache = {}
    result = []
    for theta in theta_values:
        row = []
        for phi in phi_values:
            key = canonical_direction(theta, phi)
            if key not in cache:
                elevation, azimuth = key
                try:
                    gap, _, _ = analysis.calculate_gap_fraction(
                        vertices,
                        faces,
                        90.0 - float(elevation),
                        float(azimuth),
                        alpha_radius=alpha_radius,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Gap calculation failed at theta={theta}, phi={phi}"
                    ) from exc
                cache[key] = gap
            row.append(cache[key])
        result.append(row)
    return result


def write_tree_csv(path, theta_values, phi_values, values):
    """Write a complete CSV without overwriting an existing result."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as temp:
            temp_path = Path(temp.name)
            writer = csv.writer(temp)
            writer.writerow(["theta_deg / phi_deg", *map(str, phi_values)])
            for theta, row in zip(theta_values, values, strict=True):
                writer.writerow([str(theta), *row])
        os.link(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Calculate one directional gap-fraction CSV per tree. "
            "Theta is elevation: +90 above, 0 horizontal, -90 below."
        )
    )
    parser.add_argument("--scene", type=Path, required=True, help="Scene XML file")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory"
    )
    parser.add_argument("--theta-min", required=True, help="Minimum signed elevation")
    parser.add_argument("--theta-max", required=True, help="Maximum signed elevation")
    parser.add_argument(
        "--theta-step", required=True, help="Elevation spacing in degrees"
    )
    parser.add_argument("--phi-min", required=True, help="Minimum azimuth in degrees")
    parser.add_argument("--phi-max", required=True, help="Maximum azimuth in degrees")
    parser.add_argument("--phi-step", required=True, help="Azimuth spacing in degrees")
    parser.add_argument("--cores", type=int, default=1, help="Tree worker processes")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.2,
        help="Alpha-shape maximum circumradius in mesh units (default: 0.2)",
    )
    args = parser.parse_args(argv)
    try:
        theta_values = angle_grid(
            args.theta_min, args.theta_max, args.theta_step, "theta"
        )
        phi_values = angle_grid(args.phi_min, args.phi_max, args.phi_step, "phi")
        if theta_values[0] < -90 or theta_values[-1] > 90:
            raise ValueError("theta must be between -90 and 90 degrees")
        if phi_values[0] < 0 or phi_values[-1] > 360:
            raise ValueError("phi must be between 0 and 360 degrees")
        if args.cores < 1:
            raise ValueError("cores must be at least 1")
        if not np.isfinite(args.alpha) or args.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        scene = args.scene.resolve(strict=True)
        trees = scene_trees(scene)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_dir = args.output_dir.resolve()
        for tree_id in trees:
            path = output_dir / f"tree_{tree_id}_gap_fraction.csv"
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    failures = 0
    with ProcessPoolExecutor(max_workers=args.cores) as pool:
        futures = {
            pool.submit(
                calculate_tree,
                scene,
                tuple(meshes[kind] for kind in ("wood", "leaves") if kind in meshes),
                theta_values,
                phi_values,
                args.alpha,
            ): tree_id
            for tree_id, meshes in sorted(trees.items())
        }
        for future in as_completed(futures):
            tree_id = futures[future]
            try:
                result = future.result()
                path = output_dir / f"tree_{tree_id}_gap_fraction.csv"
                write_tree_csv(path, theta_values, phi_values, result)
            except Exception as exc:
                failures += 1
                print(f"Tree {tree_id} failed:", file=sys.stderr, flush=True)
                traceback.print_exception(exc, file=sys.stderr)
            else:
                print(f"Tree {tree_id}: {path}", flush=True)
    if failures:
        print(f"{failures} of {len(trees)} trees failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
