import json
import os
import cv2
import numpy as np
from tqdm import tqdm

# ---------------- CONFIG ----------------

IMAGE_DIR = "/DATA/yash22590/CountGD/FSC147_384_V2/images_384_VarV2"

ORIG_ANN = "annotation_FSC147_384.json"
REFINED_ANN = "annotation_FSC147_384_refined_19mar.json"

OUT_DIR = "refinement_visualizations_19mar"
os.makedirs(OUT_DIR, exist_ok=True)

# Radius for points
R_ORIG = 3
R_NEW = 4

# Colors (BGR for OpenCV)
COLOR_ORIG = (255, 0, 0)    # Blue = original GT
COLOR_NEW  = (0, 0, 255)    # Red  = new verified points

# ---------------------------------------


def load_json(p):
    with open(p, "r") as f:
        return json.load(f)


def draw_points(img, points, color, radius):
    for x, y in points:
        cv2.circle(
            img,
            (int(round(x)), int(round(y))),
            radius,
            color,
            thickness=-1
        )


def main():
    print("[INFO] Loading annotations...")
    orig = load_json(ORIG_ANN)
    refined = load_json(REFINED_ANN)

    images_with_new = 0
    total_new_points = 0

    for img_key in tqdm(refined.keys(), desc="Visualizing"):
        # Match keys: "1050.jpg" vs "1050"
        ann_orig = orig.get(img_key)
        ann_ref = refined.get(img_key)

        if ann_orig is None:
            base = os.path.splitext(img_key)[0]
            ann_orig = orig.get(base)
            ann_ref = refined.get(base)

        if ann_orig is None or ann_ref is None:
            continue

        orig_pts = ann_orig.get("points", [])
        ref_pts = ann_ref.get("points", [])

        if len(ref_pts) <= len(orig_pts):
            continue  # nothing new here

        # Identify NEW points
        orig_set = set((round(p[0], 2), round(p[1], 2)) for p in orig_pts)
        new_pts = [
            p for p in ref_pts
            if (round(p[0], 2), round(p[1], 2)) not in orig_set
        ]

        if not new_pts:
            continue

        img_path = ann_ref.get("img_path")
        if not img_path or not os.path.exists(img_path):
            img_path = os.path.join(IMAGE_DIR, img_key)

        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # Draw original + new points
        draw_points(img, orig_pts, COLOR_ORIG, R_ORIG)
        draw_points(img, new_pts, COLOR_NEW, R_NEW)

        # Legend
        cv2.putText(img, "Blue: Original GT", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORIG, 2)
        cv2.putText(img, "Red: New Verified", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_NEW, 2)

        out_path = os.path.join(OUT_DIR, img_key)
        cv2.imwrite(out_path, img)

        images_with_new += 1
        total_new_points += len(new_pts)

    print("\n=== Visualization Summary ===")
    print(f"Images with new annotations: {images_with_new}")
    print(f"Total new points visualized: {total_new_points}")
    print(f"Saved to folder: {OUT_DIR}")


if __name__ == "__main__":
    main()
