# Code examples

These examples give a flavour of the simulation, analysis and 3D model processing
that STRUCT-code allows.

To run these examples you will need to have installed the [project dependences](./requirements.txt). 
Replace the example paths and coordinates with values from your data. 
The HELIOS examples only create scene and survey XML files; they do 
not launch simulations.

## HELIOS scene and survey preparation

### Create a radius-limited scene around one scan position

HELIOS++ does not allow cloning of individual scene elements (e.g. trees) and
therefore large scenes can be too large to fit into the available memory. It is
therefore desirable to cut the main scene into smaller chunks to run the
simulation. The example here cuts the scene based on a fixed radius from a scan
position (so effectively a cylinder around that position).
This includes terrain and stems whose mesh centroids are within the requested
radius. A matching leaf file is included when its filename replaces
`_mesh.obj` with `_leaves.obj`.

```python
from pathlib import Path

from helios_simulations import generate_scene_for_radius

data_dir = Path("data/example_plot")
stem_dir = data_dir / "wood"
leaf_dir = data_dir / "leaves"
terrain_dir = data_dir / "terrain"
terrain_files = sorted(terrain_dir.glob("*.obj"))

if not terrain_files:
    raise FileNotFoundError(f"No terrain OBJ found in {terrain_dir}")

parts = generate_scene_for_radius(
    stem_files=sorted(stem_dir.glob("*_mesh.obj")),
    leaf_files=sorted(leaf_dir.glob("*_leaves.obj")),
    terrain_file=terrain_files[0],
    scan_position=(10.0, 20.0),
    radius=8.0,
    outpath="demo_output/scan_001_scene.xml",
    scene_name="scan_001",
)

print(f"Included {len(parts) - 1} vegetation meshes and the terrain.")
```

Coordinates and radius must use the same units as the OBJ meshes. The returned
`parts` list can be used to inspect exactly which mesh paths were included.

### Split a scan grid into small scenes and matching surveys

This creates one radius-limited scene per grid location and a survey with one
leg for each scene. The survey template must contain a `<survey>` element.

```python
from pathlib import Path

from helios_simulations import (
    generate_radius_scenes_from_grid,
    rebuild_survey_leg_from_point,
)

data_dir = Path("data/example_plot")
output_dir = Path("demo_output")
survey_template = Path("data/survey_template.xml")
scene_dir = output_dir / "scenes"
survey_dir = output_dir / "surveys"

scene_paths = generate_radius_scenes_from_grid(
    xmin=0.0,
    xmax=10.0,
    ymin=0.0,
    ymax=10.0,
    x_step=5.0,
    y_step=5.0,
    stem_dir=str(data_dir / "wood"),
    leaf_dir=str(data_dir / "leaves"),
    terrain_dir=str(data_dir / "terrain"),
    radius=4.0,
    outdir=str(scene_dir),
    prefix="plot",
)

survey_dir.mkdir(parents=True, exist_ok=True)
for scene_path_text in scene_paths:
    scene_path = Path(scene_path_text)
    _, x_text, y_text = scene_path.stem.rsplit("_", 2)
    survey_path = survey_dir / f"{scene_path.stem}_survey.xml"

    rebuild_survey_leg_from_point(
        path_survey=str(survey_template),
        outpath=str(survey_path),
        x=float(x_text),
        y=float(y_text),
        scene=str(scene_path),
        scene_name=scene_path.stem,
    )

print(f"Created {len(scene_paths)} scene/survey pairs.")
```

For a single survey that uses one scene at every grid point, use
`rebuild_survey_legs_from_grid` instead, setting its `scene` and `scene_name`
arguments if they are not already present in the template. For real scan
positions in a CSV, `rebuild_survey_legs_from_scanpos` can select scan IDs such
as `[1, 3]`; names in the CSV must follow the `ScanPos###` format.

## Occlusion and point-cloud LAI/PAI

### Read vertical profiles from normalized Occpy grids

In this example, vertical profiles are derived based on Occpy classification
(hit, empty, occluded, or unobserved). The voxels covering a scene are classified
by tracing the points in a point cloud to their scan position.

The `.npy` files must already exist in `merged_voxgrids` under `out_dir`.
`plot_dim` and `vox_dim` should match the grid used to produce them.

```python
import json
import os
from pathlib import Path

from comparing_occlusion_LAI import OccpyAnalysis

output_dir = Path("data/occpy_output").resolve()
config = {
    "out_dir": str(output_dir) + os.sep,
    "plot_dim": [0.0, 0.0, 0.0, 20.0, 20.0, 15.0],
    "vox_dim": 0.5,
}

analysis = OccpyAnalysis(json.dumps(config))
profiles = {
    "occluded": analysis.get_occluded_vertical_profile(),
    "hit": analysis.get_hit_vertical_profile(),
    "empty": analysis.get_empty_vertical_profile(),
    "unobserved": analysis.get_unobserved_vertical_profile(),
}

for name, profile in profiles.items():
    print(f"{name}: first height/profile rows\n{profile[:5]}")

absolute_occluded = analysis.get_occluded_vertical_profile("absolute")
print(f"Absolute occluded-voxel counts:\n{absolute_occluded[:5]}")
```

Each profile contains voxel-center heights in column one and the selected
classification value in column two. The default is percentage; `"absolute"`
returns counts.

### Compare first-return and weighted profiles with a small ground scan

This synthetic scan contains three emitted pulses: one with two returns, one
with no return, and one with a single return. The no-return pulse stays in the
denominator for the gap estimate.

```python
from dataclasses import replace

import numpy as np

from comparing_occlusion_LAI import (
    CaldersProfileInput,
    CaldersScan,
    PointCloudVegetationAnalysis,
)

scan = CaldersScan(
    pulse_zenith=np.array([52.5, 52.5, 52.5]),
    pulse_azimuth=np.array([0.0, 0.0, 0.0]),
    pulse_return_count=np.array([2, 0, 1]),
    return_pulse_index=np.array([0, 0, 2]),
    return_height=np.array([0.5, 1.5, 1.5]),
    return_number=np.array([1, 2, 1]),
    return_classification=np.array([1, 2, 1]),
    min_zenith=50.0,
    max_zenith=55.0,
)
settings = CaldersProfileInput(
    scans=(scan,),
    max_height=3.0,
    height_bin_size=1.0,
    zenith_bin_size=5.0,
)
analysis = PointCloudVegetationAnalysis(
    "synthetic scan",
    source="real",
    platform="ground",
)

first_return = analysis.calculate_pavd_profile(settings)
weighted_settings = replace(settings, weighted=True)
weighted = analysis.calculate_pavd_profile(weighted_settings)
filtered_settings = replace(weighted_settings, excluded_classes=(2,))
filtered = analysis.calculate_pavd_profile(filtered_settings)

print("First-return gap probabilities:", first_return["pgap"])
print("Weighted gap probabilities:", weighted["pgap"])
print("Weighted, class-filtered probabilities:", filtered["pgap"])
print("Weighted hinge PAI:", analysis.calculate_pai(weighted)["hinge"]["pai"])
```

This small example uses one zenith bin, so it is intended to illustrate pulse
counting and return weighting, not to compare all PAI estimators. For a meaningful
hinge-versus-linear comparison, use a scan with sufficient zenith-angle coverage.

### Run the complete workflow on HELIOS++ LAS and pulse outputs

This expects an uncompressed LAS file with the `fullwaveIndex` extra dimension
and a matching HELIOS++ pulse file containing every emitted pulse, including
pulses with no detected return. The pulse file and LAS must come from the same
single-position ground scan.

```python
from pathlib import Path

from comparing_occlusion_LAI import (
    CaldersProfileInput,
    PointCloudVegetationAnalysis,
)

analysis = PointCloudVegetationAnalysis(
    point_cloud_path=Path("data/scan_001.las"),
    source="simulated",
    platform="ground",
    pulse_path=Path("data/scan_001_pulses.txt"),
    ground_elevation=0.0,
    calders_settings=CaldersProfileInput(
        scans=(),
        min_height=0.0,
        max_height=25.0,
        height_bin_size=0.5,
        zenith_bin_size=5.0,
    ),
)
pavd_profile, pai = analysis.run()

print("PAVD profile shape:", pavd_profile["hinge_pavd"].shape)
for method, result in pai.items():
    print(f"{method} PAI:", result["pai"])
```

Set `ground_elevation` to the ground reference in the levelled coordinate frame;
for uneven ground, supply one elevation per LAS return. A LAS file alone is not
enough for this workflow because it does not include emitted pulses with no
return. The linear estimator can also be unavailable (NaN) when the scan has
insufficient zenith-angle coverage.

## Canopy cover and scene area indices

### Compare canopy-cover ground-area definitions

Multiple options exist for the definition of crown cover in STRUCT-code, and
these will have an impact on the canopy cover produced. This example demonstrates
the difference between the three options.

This example assumes scene mesh names such as `tree_1_leaves.obj` and
`tree_1_mesh.obj`, stored in `leaves` and `wood` directories. Adapt the tree
pattern and IDs to match the scene.

```python
from pathlib import Path

from cc_lai_alteration import CanopyCover

scene_path = Path("data/example_plot/scene.xml")
tree_ids = range(1, 5)
mesh_directories = [
    str(scene_path.parent / "leaves"),
    str(scene_path.parent / "wood"),
]
analysis = CanopyCover(str(scene_path))

for ground_method in ("max_extent", "convexhull", "can_outline"):
    canopy_area, ground_area, cover, outlines, ground_outline = (
        analysis.calculate_canopy_cover(
            directories=mesh_directories,
            globstring="tree_{iter}_*",
            iterable=tree_ids,
            ga=ground_method,
        )
    )
    print(
        f"{ground_method}: cover={cover:.3f}, "
        f"canopy_area={canopy_area:.2f}, ground_area={ground_area:.2f}"
    )
```

`can_outline` uses the canopy outline as the ground area; for disconnected
canopy components, the method may fall back to a convex hull and issue a
warning.

### Calculate directional gap fraction for one tree

The crown is the filled alpha shape of the tree's projected leaf and wood
vertices on the viewing plane. Only projected vegetation inside that crown
contributes to the vegetation area; material outside it is excluded. The alpha
radius uses the mesh's distance units and affects the resulting boundary.

```python
from pathlib import Path

from cc_lai_alteration import GapFraction
from scene_io import SceneReader

scene_path = Path("data/example_plot/scene.xml")
reader = SceneReader(str(scene_path))
vertices, faces = reader.read_tree(
    [scene_path.parent / "leaves", scene_path.parent / "wood"],
    "tree_1_*",
)
analysis = GapFraction(str(scene_path))

for zenith, azimuth in ((0, 0), (45, 90), (80, 180)):
    gap, vegetation_area, crown_area = analysis.calculate_gap_fraction(
        vertices, faces, zenith, azimuth, alpha_radius=0.2
    )
    print(zenith, azimuth, gap, vegetation_area, crown_area)
```

The zenith and azimuth specify the viewing direction in degrees. A projection
that produces no crown area raises an error rather than reporting zero gap.

### Calculate directional gap fractions for every tree

The separate runner processes whole trees in a queue, using one worker per
tree. It reads referenced meshes named `tree_<number>_...` from `wood`,
`snags`, or `leaves` directories, or with `_mesh`, `_stem`, `_wood`, `_leaf`,
or `_leaves` in their names. Each tree must have one wood mesh and may have
one leaf mesh; OBJ and ASCII PLY are supported. Tree mesh coordinates must
already be Z-up: scene transformations are not applied, and transformed tree
parts are rejected.

```bash
python run_tree_gap_fraction.py \
  --scene data/example_plot/scene.xml \
  --output-dir data/example_plot/gap_fraction \
  --theta-min -90 --theta-max 90 --theta-step 10 \
  --phi-min 0 --phi-max 360 --phi-step 10 \
  --cores 4 --alpha 0.2
```

In this runner **theta is signed elevation**, not the zenith angle used by
`GapFraction`: +90° is directly above, 0° horizontal, and -90° directly below.
Azimuth phi follows the existing `GapFraction` convention. Both range endpoints
are included, so each range must be evenly divisible by its spacing. Equivalent
viewing directions, including phi 0° and 360°, are calculated once per tree.

Each `tree_<number>_gap_fraction.csv` has theta values in rows and phi values in
columns. The alpha value is the maximum alpha-shape triangle circumradius in
mesh distance units. Existing result files are never overwritten. A failed tree
is reported, no result file is written for it, and the command exits nonzero
after the other queued trees finish; completed files remain in the output
directory.

### Reduce LAI and verify the generated scene

A big application of STRUCT-code is to be able to change 3D models to correspond
with other parameters. The main parameters targetted so far are leaf area index
and canopy cover. We've already seen how canopy cover is calculated in the example
above. 

This example calculates the existing LAI of the model and reduces that to a specific
target LAI, then writing the scene to a separate set of files. Note that this can
only reduce leaves. Therefore it is recommended that the original scene is made with
the largest amount of leaves you are interested in and then reduced here.

Run this on a working copy of the scene and meshes: generated leaf PLY files are
written alongside the original leaf meshes. Set `target_lai` to a value below
the current LAI of the scene.

```python
from cc_lai_alteration import LeafAreaIndexNewScene

scene_path = "data/example_plot/scene.xml"
target_lai = 1.0

reducer = LeafAreaIndexNewScene(
    scene=scene_path,
    new_lai=target_lai,
    height_bins=10,
)
reducer.reduce_lai()
reduced_scene = reducer.create_new_scene()
measured_lai, measured_pai = reducer.calculate_new_indices()

print("Reduced scene:", reduced_scene)
print(
    f"Original LAI: {reducer.orig_lai:.3f}; "
    f"target LAI: {target_lai:.3f}; measured LAI: {measured_lai:.3f}"
)
print(f"Measured PAI: {measured_pai:.3f}")
```

The reduction retains whole connected leaf components while distributing the
thinning across height bands, so the resulting LAI is an approximation to the
requested target.

## Building an Eradiate canopy

The previous examples have focused on the Lidar component. Here Eradiate is
brought in to handle optical sensors (e.g. cameras, satellites, etc.).

The following examples use `build_canopy.py`. Set `ERADIATE_PROJECT_DIR` before
importing that module.

### Combine tree meshes and leaf and wood spectra

This builds one canopy instance from two existing meshes. The text files have
no header: the leaf file has wavelength in nanometres, reflectance and
transmittance columns; the wood file has wavelength and reflectance columns.
Replace the example spectra and mesh paths with your own data.

```python
import os
from pathlib import Path

import numpy as np

project = Path("data/example_plot").resolve()
os.environ["ERADIATE_PROJECT_DIR"] = str(project) + os.sep

from build_canopy import Canopy, JsonManipulation

leaf_mesh = project / "meshes" / "tree_leaves.obj"
wood_mesh = project / "meshes" / "tree_wood.obj"
leaf_spectrum = np.loadtxt(project / "spectra" / "leaf.txt")
wood_spectrum = np.loadtxt(project / "spectra" / "wood.txt")
for mesh in (leaf_mesh, wood_mesh):
    if not mesh.is_file():
        raise FileNotFoundError(mesh)

builder = Canopy()
leaf_reflectance = builder.spectra(leaf_spectrum[:, 0], leaf_spectrum[:, 1])
leaf_transmittance = builder.spectra(
    leaf_spectrum[:, 0], leaf_spectrum[:, 2], "transmittance"
)
wood_reflectance = builder.spectra(wood_spectrum[:, 0], wood_spectrum[:, 1])

elements = [
    builder.make_mesh_tree_element(
        str(leaf_mesh),
        "tree0",
        builder.spectra_wrapper(leaf_reflectance, leaf_transmittance),
    ),
    builder.make_mesh_tree_element(
        str(wood_mesh), "tree1", builder.spectra_wrapper(wood_reflectance)
    ),
]
instances = builder.make_instanced_canopy_element(
    elements, np.array([[0.0, 0.0, 0.0]])
)
canopy = builder.create_canopy(size=(20, 20, 20), padding=0, elements=instances)

config_dir = project / "config"
config_dir.mkdir(parents=True, exist_ok=True)
JsonManipulation().write_json(canopy, config_dir / "canopy.json")
print("Wrote", config_dir / "canopy.json")
```

The mesh geometry is assumed to already be positioned in a common coordinate
system. The instance position applies an additional translation to both
components. Choose the canopy size to suit the scene.

### Save illumination, atmosphere and camera settings

This creates separate JSON inputs for a directional light, a simple
monochromatic atmosphere and a perspective camera with a 550 nm response. It
also writes a JSON `null` background surface. These settings are illustrative;
adjust the camera geometry, wavelength and illumination for your experiment.

```python
import os
from pathlib import Path

project = Path("data/example_plot").resolve()
os.environ["ERADIATE_PROJECT_DIR"] = str(project) + os.sep

from build_canopy import Atmosphere, Camera, Illumination, JsonManipulation

config_dir = project / "config"
config_dir.mkdir(parents=True, exist_ok=True)

Illumination(out_json=str(config_dir / "illumination.json")).directional(
    zenith=30.0, azimuth=180.0, override_name_change=True
)
Atmosphere(out_json=str(config_dir / "atmosphere.json")).simple_atmosphere(
    mode="mono", override_name_change=True
)
Camera(out_json=str(config_dir / "measure.json")).perspective_camera(
    spp=16,
    npix=(32, 32),
    fov=45.0,
    camloc=(0.0, -30.0, 15.0),
    tarloc=(0.0, 0.0, 5.0),
    srf={"type": "multi_delta", "wavelengths": [550.0]},
    idd="example_camera",
    override_name_change=True,
)
JsonManipulation().write_json(None, config_dir / "background.json")
print("Wrote scene settings to", config_dir)
```

`override_name_change=True` keeps the supplied filenames rather than adding
parameter suffixes.

For a hemispherical image, use `Camera.hemispherical_camera` instead. It
creates an Eradiate fisheye measure, defaulting to a 180° field of view and an
equisolid projection. The image is circular, with pixels outside the image circle
marked invalid in the result. For an upward-looking camera, choose an `up`
vector that is not parallel to its viewing direction:

```python
import os
from pathlib import Path

project = Path("data/example_plot").resolve()
os.environ["ERADIATE_PROJECT_DIR"] = str(project) + os.sep

from build_canopy import Camera

config_dir = project / "config"
config_dir.mkdir(parents=True, exist_ok=True)
camera = Camera(out_json=str(config_dir / "hemispherical.json"))
measure = camera.hemispherical_camera(
    spp=16,
    npix=(128, 128),
    camloc=(0.0, 0.0, 1.5),
    tarloc=(0.0, 0.0, 2.5),
    up=(0.0, 1.0, 0.0),
    srf={"type": "multi_delta", "wavelengths": [550.0]},
    projection_model="equidistant",
    idd="hemispherical_camera",
    override_name_change=True,
)
```

The optional `fov` uses the camera's angle units. `projection_model` also
supports `"equisolid"`, `"stereographic"`, `"orthographic"`, and
`"polynomial"`; the latter requires `lens_coefficients`, ordered by increasing
power of the angle in radians. Set `image_circle_radius`, `center_x`, and
`center_y` in pixels to describe a calibrated image circle.
`calibration_resolution=(width, height)` specifies their pixel frame and
defaults to `npix`; its aspect ratio must match the film's. If no ID is
provided, non-default fisheye settings add a short hash to the generated ID and
filename to distinguish configurations.

### Convert a GeoTIFF elevation raster to a terrain mesh

```python
import os
from pathlib import Path

project = Path("data/example_plot").resolve()
os.environ["ERADIATE_PROJECT_DIR"] = str(project) + os.sep

from build_canopy import DEMFromTiff

terrain = project / "terrain" / "elevation.tif"
output = project / "meshes" / "terrain.ply"
output.parent.mkdir(parents=True, exist_ok=True)

dem = DEMFromTiff(str(terrain), resolution=1, outfile=str(output))
print("Wrote", dem.outfile)
```

Use a single-band elevation raster with valid elevations and square 1 m pixels,
or change `resolution` to match. The mesh is centred on the raster and uses
the supplied resolution; the GeoTIFF's georeferencing and NoData mask are not
applied. This example creates a mesh but does not add it to the canopy above.

## Running a prepared Eradiate scene

The commands below run a simulation using the five prepared JSON inputs.

### Run a scene from the command line

```bash
project="$(cd data/example_plot && pwd)"
python run_simulation.py \
    "$project/config/canopy.json" \
    "$project/config/background.json" \
    "$project/config/atmosphere.json" \
    "$project/config/illumination.json" \
    "$project/config/measure.json" \
    "$project" \
    --results_dir "$project/results"
```

The runner generates the output name from the input basenames. For these inputs
it writes `canopy__illumination__background__atmosphere__measure.nc` in the
results directory. The optional `--results_dir` defaults to the current
working directory. Use unique input names to avoid overwriting previous simulations.

The naming of the individual files here is a great example of how using non-specific 
filenames will lead to generic and non-specific output filenames where it is difficult 
to know, without file introspection, what the simulation parameters were.

### Submit the same scene with SLURM

You can save the following as `run_example.slurm`, adjust the resources and environment
activation to your cluster, and submit it with `sbatch run_example.slurm`.

```bash
#!/bin/bash
#SBATCH --job-name=canopy-demo
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --output=canopy-demo-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Activate the Eradiate environment here using your cluster's instructions.
project="$(cd data/example_plot && pwd)"

python run_simulation.py \
    "$project/config/canopy.json" \
    "$project/config/background.json" \
    "$project/config/atmosphere.json" \
    "$project/config/illumination.json" \
    "$project/config/measure.json" \
    "$project" \
    --results_dir "$project/results"
```