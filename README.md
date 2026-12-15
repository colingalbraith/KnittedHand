<div align="center">

# 🧶 KnittedHand 🧶
### Phone Photos → Watertight, To-Scale 3D Hand Mesh

<img src="docs/hand.jpg" width="900" alt="The example result, hand.ply: palm, three-quarter and back views">

</div>

**KnittedHand** turns about 80 phone photos of a hand into a watertight 3D mesh of the hand and wrist, in real
millimetres. A printed checkerboard under the hand gives every camera position and the scale, MediaPipe and SAM 2.1
cut the hand out of each photo, 2D Gaussian splatting recovers its shape, and the result is closed into a clean,
print-ready solid.

The mesh comes out as `.ply`, `.obj` and `.stl`, and is the starting point for knitting a glove that fits that hand.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)
![gsplat](https://img.shields.io/badge/gsplat-1.5.3-6A5ACD)
![SAM](https://img.shields.io/badge/SAM-2.1-0467DF?logo=meta&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hands-0097A7?logo=google&logoColor=white)
![Open3D](https://img.shields.io/badge/Open3D-0.20-1F6FEB)
![OpenCV](https://img.shields.io/badge/OpenCV-4-5C3EE8?logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)
![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-orange)

**Contents** — [Features](#features) · [Gallery](#gallery) · [How it works](#how-it-works) · [Results](#results) · [Dependencies](#dependencies) · [Setup](#setup) · [Usage](#usage) · [Taking the photos](#taking-the-photos) · [Settings](#settings) · [Output](#output) · [Limits](#limits) · [Project layout](#project-layout) · [Acknowledgments](#acknowledgments) · [References](#references)

---

## Features

| Feature | Description |
| :--- | :--- |
| **Real scale from a checkerboard**<br>![calibrate](https://img.shields.io/badge/calibrate-1E88E5?style=for-the-badge) | The lens and every camera position are solved from a printed board of 7.5 mm squares, so the mesh is in millimetres with the board at z = 0. |
| **Fingers may cover the board**<br>![robust](https://img.shields.io/badge/robust-27AE60?style=for-the-badge) | Each photo sees only part of the board. Every placement of that part on the full board is scored against the image, and a smooth-camera-path solve picks the placements that agree across all photos. |
| **Automatic hand masks**<br>![masks](https://img.shields.io/badge/masks-0097A7?style=for-the-badge) | MediaPipe finds the hand touching the board; its 21 keypoints prompt SAM 2.1, which tracks the outline forwards and backwards around the whole orbit. |
| **2D Gaussian splatting**<br>![shape](https://img.shields.io/badge/shape-8E44AD?style=for-the-badge) | Flat Gaussian surfels are fitted to the masked photos (gsplat), and their rendered depth is fused into one surface at 0.75 mm. |
| **Watertight, print-ready solid**<br>![solid](https://img.shields.io/badge/solid-BE0000?style=for-the-badge) | Cut past the wrist and at the board, holes filled, noise smoothed, rebuilt closed at 0.5 mm: no holes, manifold, faces pointing out. |
| **Measured vs filled report**<br>![report](https://img.shields.io/badge/report-F39C12?style=for-the-badge) | Prints holes before and after, volume, and how much of the surface was measured by the cameras and how much was filled in. |
| **Cached steps**<br>![cache](https://img.shields.io/badge/cache-546E7A?style=for-the-badge) | Each step saves its results to `work/`, so any single step can be re-run on its own. |

## Gallery

<div align="center">

| Measured surface | Filled in | Watertight solid |
|:---:|:---:|:---:|
| <img src="docs/scan.jpg" width="280" alt="The measured surface, open at the fingertips and running up the forearm"> | <img src="docs/filled.jpg" width="280" alt="The solid coloured by where it was measured (grey), filled in (orange) and cut (blue)"> | <img src="docs/solid.jpg" width="280" alt="The final watertight solid with skin colour"> |
| `hand_scan.ply`: what the cameras saw, open where they couldn't see | grey measured · <b>orange</b> filled in · <b>blue</b> flat cut | `hand.ply`: closed, smoothed, coloured |

</div>

## How it works

```mermaid
flowchart LR
    A["📷 ~80 photos"] --> B["calib.py<br/>camera positions (mm)"]
    B --> C["masks.py<br/>hand outlines"]
    C --> D["splat.py<br/>2D Gaussian splatting<br/>+ depth fusion"]
    D --> E["solid.py<br/>cut · fill · smooth · close"]
    E --> F["✋ hand.ply / .obj / .stl"]
```

| Step | Method |
| :--- | :--- |
| **1. Where was the camera?** `calib.py`<br>![calibrate](https://img.shields.io/badge/calibrate-1E88E5?style=for-the-badge) | Finds the largest visible part of the checkerboard in each photo (OpenCV). Because fingers hide the board's edges, it tries all 8 rotations and mirrors at every offset on the full 18 × 25 board, scoring each against the black and white squares and the white border. A Viterbi pass over all photos then chooses the placements that keep the camera moving smoothly. With those, it calibrates the lens and every camera pose, and writes undistorted photos. |
| **2. Where is the hand?** `masks.py`<br>![masks](https://img.shields.io/badge/masks-0097A7?style=for-the-badge) | MediaPipe looks for hands in every photo and keeps the one whose fingertips are near the middle of the board. Its 21 keypoints from the photo with the most confident detection prompt SAM 2.1, which treats the photos as a video and tracks the hand's outline forwards and backwards through the orbit. |
| **3. What shape is it?** `splat.py`<br>![shape](https://img.shields.io/badge/shape-8E44AD?style=for-the-badge) | Seeds Gaussians inside the visual hull of the masks, then trains 2D Gaussian splatting for 15,000 steps on the masked photos (colour, structure and mask losses, a random background, and depth-distortion and normal-consistency terms). Each camera's rendered depth, inside a slightly shrunk mask, is fused into one surface (TSDF, 0.75 mm voxels) within a 260 mm cube around the fingertips, and the largest piece is kept. |
| **4. Make it a solid.** `solid.py`<br>![solid](https://img.shields.io/badge/solid-BE0000?style=for-the-badge) | Triangulates the wrist from the keypoints and finds the forearm's direction from the scan. The forearm is closed with a disc of points 20 mm past the wrist and a Poisson surface fills every hole. Its signed distance on a 0.5 mm grid is smoothed (0.75 mm), cut by the wrist plane and the board, and re-meshed with marching cubes, so the cuts come out as flat caps and the mesh is closed by construction. Colour comes from the nearest scanned point. |

## Results

On the 80 development photos (Pixel 9 Pro XL ultrawide, one full turn):

| | |
| :--- | :--- |
| Photos calibrated | 69 of 80 (11 skipped: board not found or unreliable corners) |
| Hand found by MediaPipe | 60 photos; SAM 2.1 masks for all 69 |
| Measured surface (`hand_scan.ply`) | 391,976 triangles, 843 holes |
| Solid (`hand.ply`) | 469,344 triangles, **0 holes**, manifold, 333 cm³, 52 × 145 × 190 mm |
| Surface of the solid | **95% measured** (within 1 mm of the scan) · 0.6% filled in · 5% flat cuts |

> [!NOTE]
> About 30 minutes on an RTX 3080, almost all of it in `splat.py`.

## Dependencies

| Library | | Purpose |
| :--- | :---: | :--- |
| [PyTorch](https://pytorch.org/) 2.5.1 + CUDA 12.1 | ![gpu](https://img.shields.io/badge/gpu-EE4C2C) | Runs splatting and SAM 2.1 on the GPU |
| [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 | ![shape](https://img.shields.io/badge/shape-8E44AD) | 2D Gaussian splatting rasterizer and densification |
| [SAM 2.1](https://github.com/facebookresearch/sam2) | ![masks](https://img.shields.io/badge/masks-0097A7) | Tracks the hand's outline through the photos (`sam2.1-hiera-large`) |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | ![keypoints](https://img.shields.io/badge/keypoints-0097A7) | Hand Landmarker: finds the hand and its 21 keypoints |
| [OpenCV](https://opencv.org/) 4 | ![calibrate](https://img.shields.io/badge/calibrate-1E88E5) | Checkerboard detection, calibration, undistortion |
| [Open3D](https://github.com/isl-org/Open3D) 0.20 | ![mesh](https://img.shields.io/badge/mesh-27AE60) | Depth fusion, Poisson surface, ray casting, mesh files |
| [SciPy](https://scipy.org/) · [scikit-image](https://scikit-image.org/) | ![solid](https://img.shields.io/badge/solid-BE0000) | Smoothing, triangulation, marching cubes |
| [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) | ![i/o](https://img.shields.io/badge/i%2Fo-546E7A) | Arrays and images |

## Setup

Windows, with Python 3.10, an NVIDIA GPU, the CUDA 12 toolkit and Visual Studio 2022 (C++ build tools, to compile
gsplat's CUDA kernels).

```bat
:: PyTorch with CUDA (torch 2.5.1+cu121, torchvision 0.20.1), here taken from the system Python
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt

:: gsplat: compile its CUDA kernels once, from a VS x64 prompt
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set TORCH_CUDA_ARCH_LIST=8.6
set DISTUTILS_USE_SDK=1
.venv\Scripts\python -m pip install --no-build-isolation --no-binary gsplat --no-deps gsplat==1.5.3

:: SAM 2.1 without its optional CUDA extension (its weights download on first run)
set SAM2_BUILD_CUDA=0
.venv\Scripts\python -m pip install --no-build-isolation --no-deps sam2==1.1.0

:: MediaPipe without its own dependencies, which would replace OpenCV 4 with OpenCV 5
:: (its hand model downloads on first run)
.venv\Scripts\python -m pip install --no-deps mediapipe
```

> [!NOTE]
> `TORCH_CUDA_ARCH_LIST=8.6` is for RTX 30-series cards; use `8.9` for RTX 40-series.

## Usage

```bat
.venv\Scripts\python run.py path\to\photos
```

`run.py` clears `work\` and runs the four steps in order. Each step reads the previous step's results from `work\`,
so any one of them can be re-run on its own after changing a setting:

```bat
:: e.g. after changing SMOOTH or WRIST_MARGIN
.venv\Scripts\python solid.py
```

## Taking the photos

- **Board:** a [calib.io](https://calib.io/pages/camera-calibration-pattern-generator) checkerboard of 18 × 25 squares, 7.5 mm each, printed flat.
- **Pose:** rest the fingertips on the middle of the board, fingers spread.
- **Path:** move the camera around the hand in one smooth circle, a rig or turntable arm helps. When fingers hide part of the board, the smooth path is what tells which part each photo shows.
- **Count:** about 80 photos over one full turn. Developed with a Pixel 9 Pro XL's ultrawide camera (4032 × 3024), one photo every 0.5 s.

## Settings

Constants at the top of each step:

| Setting | File | Default | |
| :--- | :--- | :--- | :--- |
| `SQUARE` `NX` `NY` | `calib.py` | `7.5` `24` `17` | Board square size (mm) and inner corners along its long and short side |
| `SCALE` | `calib.py` | `0.5` | Photos are resized by this before everything else (4032 × 3024 → 2016 × 1512) |
| `SCORE_PER_MM` | `calib.py` | `5.0` | How much image agreement outweighs camera-path smoothness when placing the board |
| `ITERS` | `splat.py` | `15000` | Splatting training steps |
| `KEEP` `VOXEL` | `splat.py` | `260` `0.75` | Size of the cube kept around the hand, and depth-fusion detail (mm) |
| `WRIST_MARGIN` | `solid.py` | `20` | Forearm kept past the wrist (mm) |
| `VOXEL` | `solid.py` | `0.5` | Detail of the solid (mm) |
| `SMOOTH` | `solid.py` | `0.75` | Smoothing blur (mm); `0` turns it off |
| `FILLED` | `solid.py` | `1.0` | Surface farther than this from the scan counts as filled in, for the report (mm) |

## Output

| File | Contents |
| :--- | :--- |
| `hand.ply`<br>![solid](https://img.shields.io/badge/solid-BE0000?style=for-the-badge) | The watertight solid with skin colour (millimetres, board at z = 0). The one in this repo is the example result. |
| `hand.obj` · `hand.stl`<br>![solid](https://img.shields.io/badge/solid-BE0000?style=for-the-badge) | The same solid; `.obj` keeps the colour, `.stl` is geometry only, for printing. |
| `hand_scan.ply`<br>![scan](https://img.shields.io/badge/scan-8E44AD?style=for-the-badge) | The measured surface before its holes are filled. |
| `work\`<br>![cache](https://img.shields.io/badge/cache-546E7A?style=for-the-badge) | `cameras.json` (lens and poses), `keypoints.json`, undistorted `images\`, `masks\`, `splat.pt` (trained Gaussians), `surface.ply` (fused surface). |

## Limits

> [!IMPORTANT]
> Not yet checked against tape or caliper measurements, and so far developed on one hand and one phone.

- The fingertips come out about 1.5 mm above the board (the masks are shrunk 3 px before fusing), and the pads resting on it are cut flat.
- Spots no camera saw, mainly the fingertip pads, are filled in smoothly rather than measured.
- A shaky handheld capture can confuse step 1, which expects the camera to move smoothly.

## Project layout

<details>
<summary><b>📂 Project structure</b> — click to expand</summary>

<pre>
KnittedHand/
├── <a href="README.md">README.md</a>
├── <a href="LICENSE.md">LICENSE.md</a>
├── <a href="requirements.txt">requirements.txt</a>
├── <a href=".gitignore">.gitignore</a>
├── <a href="run.py">run.py</a>              # runs the four steps in order
├── <a href="calib.py">calib.py</a>            # 1 · camera positions from the checkerboard
├── <a href="masks.py">masks.py</a>            # 2 · hand masks (MediaPipe + SAM 2.1)
├── <a href="splat.py">splat.py</a>            # 3 · 2D Gaussian splatting + depth fusion
├── <a href="solid.py">solid.py</a>            # 4 · cut, fill, smooth, close
├── <a href="hand.ply">hand.ply</a>            # example result
└── <a href="docs">docs/</a>               # README images
</pre>

</details>

## Acknowledgments

- Gaussian splatting: [gsplat](https://github.com/nerfstudio-project/gsplat) from the nerfstudio project
- Video segmentation: [SAM 2](https://github.com/facebookresearch/sam2) from Meta
- Hand keypoints: [MediaPipe](https://github.com/google-ai-edge/mediapipe) from Google
- Geometry: [Open3D](https://github.com/isl-org/Open3D)
- Calibration board: [calib.io pattern generator](https://calib.io/pages/camera-calibration-pattern-generator)

## References

1. Z. Zhang (2000).
   [*A Flexible New Technique for Camera Calibration*](https://doi.org/10.1109/34.888718).
   IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(11).

2. F. Zhang et al. (2020).
   [*MediaPipe Hands: On-device Real-time Hand Tracking*](https://arxiv.org/abs/2006.10214).
   arXiv:2006.10214.

3. N. Ravi et al. (2024).
   [*SAM 2: Segment Anything in Images and Videos*](https://arxiv.org/abs/2408.00714).
   arXiv:2408.00714.

4. B. Huang et al. (2024).
   [*2D Gaussian Splatting for Geometrically Accurate Radiance Fields*](https://doi.org/10.1145/3641519.3657428).
   SIGGRAPH 2024 Conference Papers.

5. V. Ye et al. (2024).
   [*gsplat: An Open-Source Library for Gaussian Splatting*](https://arxiv.org/abs/2409.06765).
   arXiv:2409.06765.

6. B. Curless and M. Levoy (1996).
   [*A Volumetric Method for Building Complex Models from Range Images*](https://doi.org/10.1145/237170.237269).
   SIGGRAPH '96.

7. M. Kazhdan, M. Bolitho and H. Hoppe (2006).
   [*Poisson Surface Reconstruction*](https://doi.org/10.2312/SGP/SGP06/061-070).
   Symposium on Geometry Processing.

8. W. E. Lorensen and H. E. Cline (1987).
   [*Marching Cubes: A High Resolution 3D Surface Construction Algorithm*](https://doi.org/10.1145/37402.37422).
   SIGGRAPH '87.

## License

PolyForm Noncommercial 1.0.0 — see [`LICENSE.md`](LICENSE.md). gsplat, SAM 2.1 and MediaPipe are Apache 2.0.
