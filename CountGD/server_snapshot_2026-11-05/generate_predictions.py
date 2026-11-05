# generate_predictions_fixed.py
# Adapted to follow the working patterns from final_visualiser.py
# - normalized dummy exemplar (avoids tensor stack crash)
# - safer checkpoint loading (map_location)
# - robust token / postprocessing guards
# - consistent device handling
# - logging and periodic saves
#
# Original (for comparison): :contentReference[oaicite:1]{index=1}

import torch
from PIL import Image
import numpy as np
import os
import json
import logging
import datasets.transforms as T
from util.slconfig import SLConfig
from util.misc import nested_tensor_from_tensor_list
import scipy.ndimage as ndimage
from tqdm import tqdm

# --- CONFIGURATION ---
CONFIG_PATH = "/DATA/yash22590/CountGD/config/cfg_fsc147_vit_b.py"
CHECKPOINT_PATH = "/DATA/yash22590/CountGD/dec21/checkpoint_best_regular.pth"
DATA_ROOT = "/DATA/yash22590/CountGD/FSC147_384_V2"
IMAGE_DIR = os.path.join(DATA_ROOT, "images_384_VarV2")
OUTPUT_JSON = "model_predictions_final.json"

# Constants from reference
CONF_THRESH = 0.1
DEFAULT_IMAGE_SIZE = 800
MAX_IMAGE_SIZE = 1333

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_image_text_map(txt_path):
    mapping = {}
    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, label = line.split("\t", 1)
            mapping[name] = label
    return mapping
class ObjectCounter:
    def __init__(self, config_path=None, checkpoint_path=None):
        self.config_path = config_path or CONFIG_PATH
        self.checkpoint_path = checkpoint_path or CHECKPOINT_PATH
        # follow final_visualiser.py: use cuda:1 if available, otherwise cpu
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        self.model = None
        self.transform = None

    def _build_transforms(self):
        # Match final_visualiser transforms: RandomResize + Normalize
        normalize = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        return T.Compose([
            T.RandomResize([DEFAULT_IMAGE_SIZE], max_size=MAX_IMAGE_SIZE),
            normalize,
        ])

    def initialize(self):
        try:
            torch.manual_seed(42)
            np.random.seed(42)

            if not os.path.exists(self.config_path):
                raise FileNotFoundError(f"Config file not found: {self.config_path}")

            cfg = SLConfig.fromfile(self.config_path)
            # Ensure config device is a string
            cfg.device = str(self.device)

            # Use same registry build approach as final_visualiser
            from models.registry import MODULE_BUILD_FUNCS
            build_func = MODULE_BUILD_FUNCS.get(cfg.modelname)
            if build_func is None:
                raise ValueError(f"Model {cfg.modelname} not found in registry")

            self.model, _, _ = build_func(cfg)

            if not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

            # Load checkpoint to the chosen device
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            # Some checkpoints store state under different keys; attempt common ones:
            state_dict = None
            if isinstance(checkpoint, dict):
                if "model" in checkpoint:
                    state_dict = checkpoint["model"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    # assume checkpoint is already a state_dict
                    state_dict = checkpoint

            if state_dict is None:
                raise RuntimeError("Couldn't find model weights in checkpoint file")

            # Load weights (non-strict to allow minor mismatch)
            self.model.load_state_dict(state_dict, strict=False)
            self.model.eval()
            self.model.to(self.device)

            self.transform = self._build_transforms()
            logger.info("Model initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Error initializing model: {str(e)}")
            return False

    def _build_dummy_exemplar(self, image_w, image_h, pixel_size=16):
        """
        Build a normalized dummy exemplar box in [x1, y1, x2, y2] or
        depending on your model expectations. final_visualiser used pixel boxes;
        earlier pipeline used normalized --- normalized is safer for variable sizes.
        We will provide normalized [x1, y1, x2, y2] in 0..1.
        """
        x1 = 0.0
        y1 = 0.0
        x2 = min(1.0, float(pixel_size) / float(image_w)) if image_w > 0 else 0.01
        y2 = min(1.0, float(pixel_size) / float(image_h)) if image_h > 0 else 0.01
        # Many parts of the repo expect exemplar format [x1, y1, x2, y2]
        return torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)

    def _get_ind_to_filter(self, text, word_ids, keywords=""):
        # Identical to final_visualiser helper but guarded
        if word_ids is None:
            # Fallback: accept all token positions
            return list(range(1))  # will be treated gracefully downstream

        if len(keywords) <= 0:
            return list(range(len(word_ids)))

        input_words = text.split()
        keywords = [k.strip() for k in keywords.split(",")]

        word_inds = []
        for keyword in keywords:
            if keyword in input_words:
                if len(word_inds) <= 0:
                    word_inds.append(input_words.index(keyword))
                else:
                    word_inds.append(input_words.index(keyword, word_inds[-1]))
            else:
                return []

        return [i for i, word_id in enumerate(word_ids) if word_id in word_inds]

    def _run_inference(self, image, exemplar_boxes, text):
        """Helper to run the actual model forward pass. exemplar_boxes is expected as torch.Tensor (N,4)"""
        # Transform (the transform expects a dict like {"exemplars": tensor})
        input_image, _ = self.transform(image, {"exemplars": exemplar_boxes})
        input_image = input_image.to(self.device)
        input_image_nested = nested_tensor_from_tensor_list([input_image])

        # Prepare targets - labels length must match number of exemplars
        exemplar_boxes_device = exemplar_boxes.to(self.device)
        labels = torch.zeros(exemplar_boxes_device.size(0), dtype=torch.long, device=self.device)

        targets = [{
            "caption": text,
            "exemplars": exemplar_boxes_device,
            "labels": labels
        }]

        # Forward
        predictions = self.model(
            input_image_nested,
            [t["exemplars"] for t in targets],
            [t["labels"] for t in targets],
            captions=[t["caption"] for t in targets]
        )

        return predictions

    def process_image(self, image_path, text=""):
        if not os.path.exists(image_path):
            logger.warning(f"Image not found: {image_path}")
            return []

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Could not open image {image_path}: {e}")
            return []

        w, h = image.size

        if not text.endswith('.'):
            text = text + ' in the image.'

        # Try zero-shot first with zero-length exemplar tensor (may crash)
        exemplar_boxes = torch.zeros((0, 4), dtype=torch.float32)

        predictions = None
        try:
            with torch.no_grad():
                predictions = self._run_inference(image, exemplar_boxes, text)
        except RuntimeError as e:
            # Detect the specific crash message
            msg = str(e)
            if "stack expects a non-empty TensorList" in msg or "stack(): expected at least one tensor" in msg:
                logger.debug(f"Zero-shot exemplar crash on {os.path.basename(image_path)} — retrying with dummy exemplar.")
                dummy_box = self._build_dummy_exemplar(w, h, pixel_size=16)
                try:
                    with torch.no_grad():
                        predictions = self._run_inference(image, dummy_box, text)
                except Exception as e2:
                    logger.error(f"Retry with dummy exemplar also failed: {e2}")
                    return []
            else:
                # unknown runtime error — re-raise / return
                logger.error(f"Runtime error during inference on {image_path}: {e}")
                return []
        except Exception as e:
            logger.error(f"Unexpected error during inference on {image_path}: {e}")
            return []

        # POST-PROCESSING: extract boxes & filter by token indices + confidence threshold
        try:
            # Some model builds provide tokens under a key "token", else None
            word_ids = None
            if "token" in predictions and len(predictions["token"]) > 0:
                # token[0] should have word_ids attribute in the repo's token structure
                token0 = predictions["token"][0]
                word_ids = getattr(token0, "word_ids", None)

            ind_to_filter = self._get_ind_to_filter(text, word_ids)

            # pred_logits shape: [batch, num_boxes, num_classes?] — final_visualiser used .sigmoid() then max across classes
            pred_logits = predictions.get("pred_logits", None)
            pred_boxes = predictions.get("pred_boxes", None)
            if pred_logits is None or pred_boxes is None:
                logger.error("Model output missing pred_logits or pred_boxes")
                return []

            # apply sigmoid to logits
            logits_sig = pred_logits.sigmoid()[0]  # first batch item

            # if we have logical token indices to filter on, pick those columns
            if ind_to_filter and logits_sig.ndim >= 2 and logits_sig.shape[-1] >= max(ind_to_filter) + 1:
                logits_sel = logits_sig[:, ind_to_filter]
            else:
                logits_sel = logits_sig

            # compute confidence score per box
            if logits_sel.ndim == 2:
                # multiple class/token dims -> take max
                confidence_scores = logits_sel.max(dim=-1).values
            else:
                # single-dim logits
                confidence_scores = logits_sel.squeeze()

            boxes = pred_boxes[0]  # shape [num_boxes, 4] in cx,cy,w,h normalized

            # Ensure tensors are same length
            if boxes.shape[0] != confidence_scores.shape[0]:
                # align by taking min length
                L = min(boxes.shape[0], confidence_scores.shape[0])
                boxes = boxes[:L]
                confidence_scores = confidence_scores[:L]

            mask = confidence_scores > CONF_THRESH
            selected_boxes = boxes[mask].cpu().numpy()

            # Convert selected boxes (cx,cy,w,h normalized) to pixel points (cx*w, cy*h)
            pixel_points = []
            for b in selected_boxes:
                cx, cy = float(b[0]), float(b[1])
                x_abs = cx * w
                y_abs = cy * h
                pixel_points.append([x_abs, y_abs])

            return pixel_points

        except Exception as e:
            logger.error(f"Post-processing failed for {image_path}: {e}")
            return []


def main():
    counter = ObjectCounter(CONFIG_PATH, CHECKPOINT_PATH)
    txt_path = "/DATA/yash22590/ImageClasses_FSC147.txt"
    image_text_map = load_image_text_map(txt_path)
    if not counter.initialize():
        logger.error("Model initialization failed; aborting.")
        return

    if not os.path.exists(IMAGE_DIR):
        logger.error(f"Image dir not found: {IMAGE_DIR}")
        return

    raw_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    all_images = sorted(raw_files)

    logger.info(f"Found {len(all_images)} images. Starting batch inference...")

    all_predictions = {}
    os.makedirs(os.path.dirname(OUTPUT_JSON) or ".", exist_ok=True)

    for i, filename in enumerate(tqdm(all_images, desc="Images")):
        text = image_text_map[filename] if filename in image_text_map else ""
        image_path = os.path.join(IMAGE_DIR, filename)
        points = counter.process_image(image_path, text=text)  # generic text -> " in the image."
        all_predictions[filename] = points

        # periodic logging
        if (i + 1) % 50 == 0:
            logger.info(f"Processed {i+1}/{len(all_images)} images...")
            # save intermediate results
            try:
                with open(OUTPUT_JSON + ".partial", "w") as f:
                    json.dump(all_predictions, f)
            except Exception:
                logger.debug("Could not write partial output (continuing)")

    # final save
    try:
        with open(OUTPUT_JSON, "w") as f:
            json.dump(all_predictions, f)
        logger.info(f"Success! Predictions saved to {os.path.abspath(OUTPUT_JSON)}")
    except Exception as e:
        logger.error(f"Failed to save predictions: {e}")


if __name__ == "__main__":
    main()
