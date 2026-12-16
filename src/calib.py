"""Stage 1: intrinsics + metric camera poses from the 7.5 mm checkerboard; writes undistorted images.

World frame: board plane z=0, units mm, z up toward the cameras.
Fingers hide part of the board, so each image shows only a sub-grid of a plain checkerboard. We score
every placement of that sub-grid on the full 18x25 board against the image (black/white squares + white
border). When the board's edges are hidden the scores tie, so placements are chosen jointly over all
frames to keep the camera path smooth (constant-velocity prior).
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "output"  # results, cache and downloaded model; git ignores it
WORK = OUT / "work"
SQUARE, NX, NY = 7.5, 24, 17  # mm; inner corners along the long / short side of the board
SCALE = 0.5  # 4032x3024 -> 2016x1512
SCORE_PER_MM = 5.0  # image-score points worth 1 mm/frame^2 of camera acceleration

# The 8 rotations/mirrors that can map a detected grid's (col, row) axes onto the board's (x, y).
SYMS = [np.array(m) for m in ([[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
                              [[1, 0], [0, -1]], [[-1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]])]
# Square centres (corner units) with expected colour: -1 black, +1 white; the outer ring is white border.
_i, _j = np.meshgrid(np.arange(-2, NX + 1), np.arange(-2, NY + 1), indexing="ij")
SAMPLES = np.c_[_i.ravel(), _j.ravel()] + 0.5
_board = (_i >= -1) & (_i < NX) & (_j >= -1) & (_j < NY)
EXPECT = np.where(_board, np.where((_i + _j) % 2 == 0, -1, 1), 1).ravel()


def detect(gray):
    """Largest visible sub-grid: corners (N,2) and local (col,row) coords (N,2)."""
    best = None
    for size in [(10, 8), (6, 5)]:
        ok, c, meta = cv2.findChessboardCornersSBWithMeta(gray, size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_LARGER)
        if ok and min(meta.shape) >= 5 and (best is None or len(c) > len(best[0])):
            rows, cols = meta.shape
            best = c.reshape(-1, 2), np.stack(np.meshgrid(np.arange(cols), np.arange(rows)), -1).reshape(-1, 2)
    return best


def placements(gray, corners, local, top=40):
    """[(score, board xy of the corners)] for the best-matching placements, best first."""
    H, _ = cv2.findHomography(local.astype(np.float64), corners)
    inner = cv2.perspectiveTransform((local[None] + 0.5).astype(np.float64), H)[0].astype(int)
    lo, hi = np.percentile(gray[inner[:, 1].clip(0, gray.shape[0] - 1), inner[:, 0].clip(0, gray.shape[1] - 1)], [10, 90])
    out = []
    for G in SYMS:
        g = local @ G.T
        for ox in range(-g[:, 0].min(), NX - g[:, 0].max()):
            for oy in range(-g[:, 1].min(), NY - g[:, 1].max()):
                p = cv2.perspectiveTransform(((SAMPLES - (ox, oy)) @ G)[None], H)[0]
                ok = (p[:, 0] >= 0) & (p[:, 0] < gray.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < gray.shape[0])
                q = p[ok].astype(int)
                out.append(((EXPECT[ok] * np.sign(gray[q[:, 1], q[:, 0]] - (lo + hi) / 2)).sum(), g + (ox, oy)))
    return sorted(out, key=lambda s: -s[0])[:top]


def pnp(obj, img, K):
    _, r, t = cv2.solvePnP(obj, img, K, None)
    err = np.linalg.norm(cv2.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2) - img, axis=1).mean()
    return -cv2.Rodrigues(r)[0].T @ t.ravel(), err


def smooth_path(t, frames):
    """Viterbi over (current, previous) candidate pairs: image score vs. camera acceleration."""
    C = [np.array([c for _, _, c in cands]) for _, _, cands in frames]
    U = [np.array([(cands[0][0] - s) / SCORE_PER_MM for s, _, _ in cands]) for _, _, cands in frames]
    dp, back = U[1][:, None] + U[0][None], []  # dp[i, j]: frame k at candidate i, frame k-1 at j
    for k in range(2, len(frames)):
        v1 = (C[k][:, None] - C[k - 1][None]) / (t[k] - t[k - 1])  # [i, j, 3] mm/frame
        v0 = (C[k - 1][:, None] - C[k - 2][None]) / (t[k - 1] - t[k - 2])  # [j, l, 3]
        total = dp[None] + np.linalg.norm(v1[:, :, None] - v0[None], axis=-1)  # [i, j, l]
        back.append(total.argmin(2))
        dp = total.min(2) + U[k][:, None]
    pick = list(np.unravel_index(dp.argmin(), dp.shape))
    for b in reversed(back):
        pick.append(b[pick[-2], pick[-1]])
    return pick[::-1]


def guess_K(w, h):
    return np.array([[0.365 * w, 0, w / 2], [0, 0.365 * w, h / 2], [0, 0, 1]])


def analyse(f):
    """One photo: (name, image size, corners, candidates [(score, obj, camera centre)]), or why it can't be used."""
    raw = WORK / "raw"
    name = f.stem + ".jpg"
    if not (raw / name).exists():
        cv2.imwrite(str(raw / name), cv2.resize(cv2.imread(str(f)), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))
    gray = cv2.imread(str(raw / name), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    K0 = guess_K(w, h)
    det = detect(gray)
    if det is None:
        return name, (w, h), None, "board not found"
    corners, cands = det[0].astype(np.float32), []
    for score, xy in placements(gray, *det):
        obj = np.c_[xy * SQUARE, np.zeros(len(xy))].astype(np.float32)
        c, err = pnp(obj, corners, K0)
        if c[2] < 0:  # board colours are mirror-symmetric in x; the mirror puts the camera under the board
            obj[:, 0] = (NX - 1) * SQUARE - obj[:, 0]
            c, err = pnp(obj, corners, K0)
        cands.append((score, obj, c))
    if err > 1.5:  # same corners for every candidate, so this flags a bad detection
        return name, (w, h), None, f"unreliable corners ({err:.1f}px)"
    return name, (w, h), (corners, cands), None


def main(src):
    raw, out = WORK / "raw", WORK / "images"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    photos = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:  # photos are independent; 8 keeps memory modest
        results = list(pool.map(analyse, photos))
    frames, t = [], []  # (name, corners, candidates), frame index
    for idx, (name, (w, h), found, why) in enumerate(results):
        if found is None:
            print(f"{name}: {why}, skipped")
            continue
        frames.append((name, *found))
        t.append(idx)
    K0 = guess_K(w, h)

    objs = [cands[p][1] for (_, _, cands), p in zip(frames, smooth_path(t, frames))]
    imgs = [corners for _, corners, _ in frames]
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    rms, K, dist, rvecs, tvecs, _, _, per_view = cv2.calibrateCameraExtended(objs, imgs, (w, h), K0, None, flags=flags)
    print(f"calibrated {len(frames)} views: rms {rms:.2f}px  f={K[0, 0]:.1f}px  dist={dist.ravel()[:2].round(4)}")

    cams = []
    for (name, _, _), r, t, e in zip(frames, rvecs, tvecs, per_view.ravel()):
        R = cv2.Rodrigues(r)[0]
        c = -R.T @ t.ravel()
        print(f"{name}: err {e:.2f}px  camera at ({c[0]:5.0f},{c[1]:5.0f},{c[2]:4.0f}) mm")
        cams.append({"name": name, "w2c": np.r_[np.c_[R, t], [[0, 0, 0, 1]]].tolist()})
        cv2.imwrite(str(out / name), cv2.undistort(cv2.imread(str(raw / name)), K, dist), [cv2.IMWRITE_JPEG_QUALITY, 95])
    json.dump({"width": w, "height": h, "K": K.tolist(), "frames": cams}, open(WORK / "cameras.json", "w"), indent=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "example" / "photos")
