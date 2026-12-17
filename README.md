<div align="center">

# 🧶 KnittedHand 🧶
### Phone Photos → Watertight, To-Scale 3D Hand Mesh → Fitted Knitted Glove

<img src="docs/turntable.gif" width="353" alt="The example result, example/hand.ply, turning">

</div>

**KnittedHand** turns about 80 phone photos of a hand into a watertight 3D mesh of the hand and wrist, in real
millimetres, then into a machine-knitting program for a fingerless glove that fits it (see [Glove](#glove)).

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)
![gsplat](https://img.shields.io/badge/gsplat-1.5.3-6A5ACD)
![SAM](https://img.shields.io/badge/SAM-2.1-0467DF?logo=meta&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hands-0097A7?logo=google&logoColor=white)
![Open3D](https://img.shields.io/badge/Open3D-0.20-1F6FEB)
![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-orange)

## Quick start

```bat
git clone https://github.com/colingalbraith/KnittedHand
cd KnittedHand
:: one-time setup: see Setup below
.venv\Scripts\python run.py example\photos
```

This rebuilds the example hand from its 80 photos and writes `hand.ply`, `hand.obj`, `hand.stl` (the solid) and
`hand_scan.ply` (the measured surface) to `output\`. For your own hand, pass your own photo folder. To just look
at a result, open [`example/hand.ply`](example/hand.ply) in MeshLab or Blender.

The example photos are blurred everywhere except the checkerboard and the hand, since the room had other people in
it; 11 photos where step 1 can't use the board are blurred whole. The blur changes how much of the board OpenCV
finds in a few photos, so step 1 uses 61 of the 80 (69 with the unblurred originals); the hand comes out typically
within 0.25 mm of the one the originals give.

## How it works

```mermaid
flowchart LR
    A["📷 ~80 photos"] --> B["calib.py<br/>camera positions (mm)"]
    B --> C["masks.py<br/>hand outlines"]
    C --> D["splat.py<br/>2D Gaussian splatting"]
    D --> E["solid.py<br/>cut · fill · smooth · close"]
    E --> F["✋ hand.ply / .obj / .stl"]
```

1. **`src/calib.py`** finds the checkerboard under the hand in every photo and solves the lens and each camera position in mm. Fingers hide part of the board, so it matches what's visible against the full board and keeps the camera path smooth.
2. **`src/masks.py`** finds the hand with MediaPipe and outlines it in every photo with SAM 2.1.
3. **`src/splat.py`** fits 2D Gaussian splats to the outlined photos and fuses their depth into one surface.
4. **`src/solid.py`** cuts past the wrist and at the board, fills the holes, smooths the noise and rebuilds the mesh closed.

| Measured surface | Filled in | Watertight solid |
|:---:|:---:|:---:|
| <img src="docs/scan.jpg" width="260" alt="The measured surface, open at the fingertips"> | <img src="docs/filled.jpg" width="260" alt="Measured (grey), filled in (orange) and cut (blue)"> | <img src="docs/solid.jpg" width="260" alt="The final watertight solid"> |
| open where no camera could see | grey measured · **orange** filled · **blue** cut | closed, smoothed, coloured |

**Result** on the example photos: 61 of 80 photos used, 470k triangles, **0 holes**, 337 cm³, and **94%** of the
surface measured (1% filled in, 5% flat cuts). About 7½ minutes on an RTX 3080, most of it in step 3. Each step caches its results in
`output\work\`, so one step can be re-run on its own, e.g. `python src\solid.py`.

## Glove

`glove/` turns the hand mesh into a fingerless glove with a knit/purl bands pattern for a Shima Seiki SWG091N2
(15 gauge): `output/glove.ks` (KnitScript) and `output/glove.k` (knitout). It needs its own Python 3.12–3.13
environment:

```bash
python -m venv .venv-glove
.venv-glove/bin/python -m pip install -r glove/requirements.txt
.venv-glove/bin/python glove/run.py example/hand.ply
```

1. **`glove/scan.py`** finds the wrist and reads the hand as a tree of tubes (fingers, joins, palm) with their girths.
2. **`glove/glove.py`** sizes every tube (10 % ease), places it on the needles, writes the KnitScript program and
   compiles it to knitout.

[`example/glove_bands.ks`](example/glove_bands.ks) and [`.k`](example/glove_bands.k) were knitted from
`example/hand.ply` and came off clean (carrier 1, stitch number 5). A fresh run can differ from them by a round or
two, from small numerical differences between machines. Where the fingers join, the fabric is a bit rough.

## Setup

Windows, Python 3.10, an NVIDIA GPU, the CUDA 12 toolkit and Visual Studio 2022 (C++ build tools).

```bat
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt

:: gsplat: compile its CUDA kernels once, from a VS x64 prompt (8.6 = RTX 30-series, 8.9 = RTX 40-series)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set TORCH_CUDA_ARCH_LIST=8.6
set DISTUTILS_USE_SDK=1
.venv\Scripts\python -m pip install --no-build-isolation --no-binary gsplat --no-deps gsplat==1.5.3

:: SAM 2.1 and MediaPipe, without their own dependencies (models download on first run)
set SAM2_BUILD_CUDA=0
.venv\Scripts\python -m pip install --no-build-isolation --no-deps sam2==1.1.0
.venv\Scripts\python -m pip install --no-deps mediapipe
```

PyTorch 2.5.1 with CUDA 12.1 is taken from the system Python here.

## Taking the photos

Print a [calib.io](https://calib.io/pages/camera-calibration-pattern-generator) checkerboard of 18 × 25 squares,
7.5 mm each. Rest the fingertips on the middle of it and take about 80 photos in one smooth circle around the hand
(developed with a Pixel 9 Pro XL's ultrawide camera, one photo every 0.5 s).

> [!IMPORTANT]
> Not yet checked against tape or caliper measurements, and so far developed on one hand and one phone. The
> fingertips come out about 1.5 mm above the board, and spots no camera saw are filled in, not measured.

## Project layout

```
KnittedHand/
├── run.py              runs the four steps in order
├── src/
│   ├── calib.py        1 · camera positions from the checkerboard
│   ├── masks.py        2 · hand outlines (MediaPipe + SAM 2.1)
│   ├── splat.py        3 · 2D Gaussian splatting + depth fusion
│   └── solid.py        4 · cut, fill, smooth, close
├── glove/
│   ├── run.py          hand mesh → glove
│   ├── scan.py         tube tree and girths
│   ├── glove.py        sizes, needles, KnitScript, knitout
│   └── requirements.txt
├── example/
│   ├── photos/         80 photos (blurred except the board and hand)
│   ├── hand.ply        what run.py makes from them
│   └── glove_bands.*   the glove knitted from it
├── docs/               README images
├── requirements.txt
├── CITATION.cff
└── LICENSE.md
```

Running it adds `output\` with the `hand.*` results, the step cache (`work\`) and the MediaPipe hand model;
git ignores it.

<details>
<summary><b>Settings</b></summary>

| Setting | File | Default | |
| :--- | :--- | :--- | :--- |
| `SQUARE` `NX` `NY` | `src/calib.py` | `7.5` `24` `17` | Square size (mm) and inner corners of the board |
| `SCALE` | `src/calib.py` | `0.5` | Photo resize before processing |
| `ITERS` | `src/splat.py` | `15000` | Splatting training steps |
| `KEEP` `VOXEL` | `src/splat.py` | `260` `0.75` | Cube kept around the hand, depth-fusion detail (mm) |
| `WRIST_MARGIN` | `src/solid.py` | `20` | Forearm kept past the wrist (mm) |
| `VOXEL` | `src/solid.py` | `0.5` | Detail of the solid (mm) |
| `SMOOTH` | `src/solid.py` | `1.25` | Smoothing (mm); `0` turns it off |
| `GROW` | `src/solid.py` | `0.12` | Moves the smoothed surface back out (mm), so fingers keep their size |

</details>

<details>
<summary><b>References</b></summary>

1. Z. Zhang (2000). [*A Flexible New Technique for Camera Calibration*](https://doi.org/10.1109/34.888718). IEEE TPAMI 22(11).
2. F. Zhang et al. (2020). [*MediaPipe Hands: On-device Real-time Hand Tracking*](https://arxiv.org/abs/2006.10214). arXiv:2006.10214.
3. N. Ravi et al. (2024). [*SAM 2: Segment Anything in Images and Videos*](https://arxiv.org/abs/2408.00714). arXiv:2408.00714.
4. B. Huang et al. (2024). [*2D Gaussian Splatting for Geometrically Accurate Radiance Fields*](https://doi.org/10.1145/3641519.3657428). SIGGRAPH 2024.
5. V. Ye et al. (2024). [*gsplat: An Open-Source Library for Gaussian Splatting*](https://arxiv.org/abs/2409.06765). arXiv:2409.06765.
6. B. Curless and M. Levoy (1996). [*A Volumetric Method for Building Complex Models from Range Images*](https://doi.org/10.1145/237170.237269). SIGGRAPH '96.
7. M. Kazhdan, M. Bolitho and H. Hoppe (2006). [*Poisson Surface Reconstruction*](https://doi.org/10.2312/SGP/SGP06/061-070). SGP 2006.

</details>

## Citation

If you use KnittedHand, please cite it (GitHub's **Cite this repository** button gives other formats):

```bibtex
@software{knittedhand,
  author = {colingalbraith},
  title  = {KnittedHand: Phone Photos to a Watertight, To-Scale 3D Hand Mesh},
  year   = {2026},
  url    = {https://github.com/colingalbraith/KnittedHand}
}
```

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md): free for research, teaching and personal projects, keeping the
`Required Notice` credit line. Commercial use needs permission; open an issue to ask. Uses
[gsplat](https://github.com/nerfstudio-project/gsplat), [SAM 2](https://github.com/facebookresearch/sam2) and
[MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0).
