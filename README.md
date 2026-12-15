# KnittedHand

Turns about 80 phone photos of a hand into a watertight 3D mesh of the hand and wrist, accurate to scale in millimetres. The mesh is the starting point for knitting a glove that fits that hand.

![The example result, hand.ply: palm, three-quarter and back views](docs/hand.jpg)

## How it works

1. **Where was the camera?** The hand rests on a printed checkerboard of known square size. Finding the board in every photo gives the lens and the position of the camera for each shot, in millimetres (`calib.py`).
2. **Where is the hand?** MediaPipe finds the hand in the photos and SAM 2.1 outlines it in every one (`masks.py`).
3. **What shape is it?** A 3D model is fitted to the outlined photos with 2D Gaussian splatting, and its depth from every camera is fused into one surface (`splat.py`). That surface has holes where no camera could see, such as under the fingertips.
4. **Make it a solid.** The arm is cut off just past the wrist and the hand is cut flat at the board. The holes are filled and the surface is smoothed and rebuilt as a closed mesh (`solid.py`).

`hand.ply` is the result from the photos it was developed on: 469k triangles, no holes, 333 cm³, with 95% of its surface within 1 mm of what the cameras measured. Of the rest, 0.6% was filled in and 5% is the flat cuts at the wrist and board.

## Use

```
.venv\Scripts\python run.py path\to\photos
```

This writes `hand.ply`, `hand.obj` and `hand.stl` (the same solid; ply and obj keep the skin colour) and `hand_scan.ply` (the measured surface, before its holes are filled). It takes about 30 minutes on an RTX 3080, almost all of it in step 3. Each step caches its results in `work\`, so a single step can be re-run on its own, for example `python solid.py`. `run.py` clears `work\` first.

## Taking the photos

- Board: a calib.io checkerboard of 18 × 25 squares, 7.5 mm each. For another board, change `SQUARE`, `NX` and `NY` in `calib.py`.
- Rest the fingertips on the board and move the camera around the hand in one smooth circle (a rig or turntable arm helps). When fingers hide part of the board, the smooth path is what tells which part of the board a photo shows.
- Developed on 80 photos from a Pixel 9 Pro XL's ultrawide camera (4032 × 3024), one every 0.5 s over one full turn. `calib.py` halves the photos (`SCALE`) and starts from that lens's focal length.

## Files

| File | Step |
|---|---|
| `run.py` | Runs the four steps in order. |
| `calib.py` | Finds the visible part of the board in each photo and where it sits on the full board, then calibrates the lens and every camera position. Writes undistorted photos and `work\cameras.json`. |
| `masks.py` | Finds the hand whose fingertips touch the board (MediaPipe) and uses its 21 keypoints to outline it in every photo (SAM 2.1). Writes `work\masks\` and `work\keypoints.json`. |
| `splat.py` | Fits 2D Gaussians to the outlined photos (gsplat), then fuses their rendered depth into a surface (Open3D), kept within a 260 mm cube around the fingertips (`KEEP`). Writes `work\surface.ply`. |
| `solid.py` | Finds the wrist from the keypoints, cuts 20 mm past it (`WRIST_MARGIN`) and at the board, fills the holes (Poisson surface), smooths away noise (0.75 mm, `SMOOTH`; 0 turns it off) and rebuilds the mesh closed. Prints what was measured and what was filled in. |

## Setup (Windows)

Needs Python 3.10, an NVIDIA GPU, the CUDA 12 toolkit and Visual Studio 2022 (C++ build tools, to compile gsplat).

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

:: MediaPipe without its own dependencies, which would replace OpenCV 4 with OpenCV 5 (its hand model downloads on first run)
.venv\Scripts\python -m pip install --no-deps mediapipe
```

`TORCH_CUDA_ARCH_LIST=8.6` is for RTX 30-series cards; use 8.9 for RTX 40-series.

## Limits

- The fingertips come out about 1.5 mm above the board, and the pads resting on it are cut flat.
- Spots no camera saw, mainly the fingertip pads, are filled in smoothly rather than measured.
- A shaky handheld capture can confuse step 1, which expects the camera to move smoothly.
- Not yet checked against tape or caliper measurements, and so far developed on one hand and one phone.

## License

PolyForm Noncommercial 1.0.0, see `LICENSE.md`. Uses gsplat, SAM 2.1 and MediaPipe, all Apache 2.0.
