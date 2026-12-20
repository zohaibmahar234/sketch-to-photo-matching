"""
Align every CUFS photo and sketch to 160x160 with the eyes in the same place,
using MediaPipe Face Landmarker to find the eye landmarks.

    python preprocess.py --raw_dir data/cufs_raw --out_dir data/cufs

Requires: pip install mediapipe opencv-python-headless
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

LEFT_EYE, RIGHT_EYE = 33, 263  # MediaPipe face-mesh landmark ids
OUT_SIZE = 160
EYE_Y_FRAC = 0.4  # where the eye line should sit, fraction of image height


def align(image_path: Path, detector, out_size: int = OUT_SIZE):
    import cv2
    import mediapipe as mp

    img = cv2.imread(str(image_path))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]
    h, w = img.shape[:2]
    lx, ly = lm[LEFT_EYE].x * w, lm[LEFT_EYE].y * h
    rx, ry = lm[RIGHT_EYE].x * w, lm[RIGHT_EYE].y * h
    eye_dx, eye_dy = rx - lx, ry - ly
    angle = np.degrees(np.arctan2(eye_dy, eye_dx))
    eye_dist = (eye_dx ** 2 + eye_dy ** 2) ** 0.5
    scale = (out_size * 0.3) / max(eye_dist, 1e-6)
    center = ((lx + rx) / 2, (ly + ry) / 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += out_size / 2 - center[0]
    M[1, 2] += out_size * EYE_Y_FRAC - center[1]
    return cv2.warpAffine(img, M, (out_size, out_size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True,
                     help="expects raw_dir/photos/*.png and raw_dir/sketches/*.png")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--landmarker_model", default="face_landmarker.task")
    args = ap.parse_args()

    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.landmarker_model),
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    detector = mp_vision.FaceLandmarker.create_from_options(options)

    out_dir = Path(args.out_dir)
    for kind in ["photos", "sketches"]:
        (out_dir / kind).mkdir(parents=True, exist_ok=True)
        for path in sorted((Path(args.raw_dir) / kind).glob("*.png")):
            aligned = align(path, detector)
            if aligned is None:
                print(f"skip {path.name}: no face detected")
                continue
            cv2.imwrite(str(out_dir / kind / path.name), aligned)
            print(f"ok {kind}/{path.name}")


if __name__ == "__main__":
    main()
