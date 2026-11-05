import json
import os
import cv2
from tqdm import tqdm

# ---------------- CONFIG ----------------

IMAGE_DIR = "/DATA/yash22590/CountGD/FSC147_384_V2/images_384_VarV2"

REFINED_ANN = "annotation_FSC147_384_refined_mar12.json"

OUT_DIR = "refined_all_points_visualization_mar12"
os.makedirs(OUT_DIR, exist_ok=True)

# Visualization params
POINT_RADIUS = 4
POINT_COLOR = (0, 0, 255)  # Red (BGR)

# --------------------------------------


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def draw_points(img, points):
    for x, y in points:
        cv2.circle(
            img,
            (int(round(x)), int(round(y))),
            POINT_RADIUS,
            POINT_COLOR,
            thickness=-1
        )


def main():
    print("[INFO] Loading refined annotations...")
    refined = load_json(REFINED_ANN)

    total_points = 0
    total_images = 0

    for img_key, ann in tqdm(refined.items(), desc="Plotting refined points"):
        points = ann.get("points", [])
        if not points:
            continue

        # Locate image
        img_path = ann.get("img_path")
        if not img_path or not os.path.exists(img_path):
            img_path = os.path.join(IMAGE_DIR, img_key)

        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # Draw ALL points
        draw_points(img, points)

        # Optional overlay text
        cv2.putText(
            img,
            f"Total points: {len(points)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            POINT_COLOR,
            2
        )

        out_path = os.path.join(OUT_DIR, img_key)
        cv2.imwrite(out_path, img)

        total_points += len(points)
        total_images += 1

    print("\n=== Refined Annotation Visualization ===")
    print(f"Images visualized: {total_images}")
    print(f"Total points plotted: {total_points}")
    print(f"Saved to folder: {OUT_DIR}")


if __name__ == "__main__":
    main()
