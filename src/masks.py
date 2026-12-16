"""Stage 2: hand masks. MediaPipe finds the hand whose fingertips touch the board; its 21 keypoints
prompt SAM 2.1, which tracks the hand forwards and backwards through the whole orbit."""
import json
import shutil
import urllib.request
from pathlib import Path
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image
from sam2.sam2_video_predictor import SAM2VideoPredictor
from calib import NX, NY, SQUARE

ROOT = Path(__file__).parent.parent
OUT = ROOT / "output"  # results, cache and downloaded model; git ignores it
WORK, MODEL = OUT / "work", OUT / "models" / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
BOARD_CENTRE = np.array([(NX - 1) * SQUARE / 2, (NY - 1) * SQUARE / 2, 0.0])  # mm
TIPS = [4, 8, 12, 16, 20]  # MediaPipe fingertip keypoints


def find_hand(cams):
    """{frame index: (score, 21 keypoints)} for the hand whose fingertips are near the board centre."""
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    K, found = np.array(cams["K"]), {}
    options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=4)
    with vision.HandLandmarker.create_from_options(options) as detector:
        for k, f in enumerate(cams["frames"]):
            img = mp.Image.create_from_file(str(WORK / "images" / f["name"]))
            E = np.array(f["w2c"])
            p = K @ (E[:3, :3] @ BOARD_CENTRE + E[:3, 3])
            result = detector.detect(img)
            for marks, side in zip(result.hand_landmarks, result.handedness):
                pts = np.array([[m.x * img.width, m.y * img.height] for m in marks])
                near = np.linalg.norm(pts[TIPS] - p[:2] / p[2], axis=1).min() < 0.1 * img.width
                if near and side[0].score > found.get(k, (0.0,))[0]:
                    found[k] = (side[0].score, pts)
    if not found:
        raise SystemExit("No hand found touching the board in any photo.")
    return found


def main():
    cams = json.load(open(WORK / "cameras.json"))
    names = [f["name"] for f in cams["frames"]]
    found = find_hand(cams)
    json.dump({names[k]: pts.tolist() for k, (_, pts) in found.items()}, open(WORK / "keypoints.json", "w"))
    start = max(found, key=lambda k: found[k][0])
    keypoints = found[start][1]
    print(f"hand found in {len(found)} photos; prompting SAM 2 on {names[start]}")

    frames, mask_dir = WORK / "sam_frames", WORK / "masks"
    frames.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    for i, n in enumerate(names):  # SAM 2 wants frames named 00000.jpg, 00001.jpg, ...
        shutil.copy(WORK / "images" / n, frames / f"{i:05d}.jpg")

    predictor = SAM2VideoPredictor.from_pretrained("facebook/sam2.1-hiera-large")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(str(frames), offload_video_to_cpu=True)
        predictor.add_new_points_or_box(state, frame_idx=start, obj_id=1, points=keypoints.astype(np.float32),
                                        labels=np.ones(len(keypoints), np.int32))
        for reverse in (False, True):
            for idx, _, logits in predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse):
                mask = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
                Image.fromarray(mask).save(mask_dir / (Path(names[idx]).stem + ".png"))
    shutil.rmtree(frames)


if __name__ == "__main__":
    main()
