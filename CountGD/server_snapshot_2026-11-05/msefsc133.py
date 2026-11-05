import torch
import PIL
from PIL import Image
import torchvision.transforms.functional as F
import numpy as np
import random
import datasets.transforms as T
from util.slconfig import SLConfig
from util.misc import nested_tensor_from_tensor_list
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
import io
import os
import logging
import json

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
CONF_THRESH = 0.1
DEFAULT_IMAGE_SIZE = 800
MAX_IMAGE_SIZE = 1333
torch.cuda.set_device(0)

class ObjectCounter:
    def __init__(self, config_path=None, checkpoint_path=None):
        """
        Initialize the object counter with config and checkpoint paths
        """
        self.config_path = config_path or "config/cfg_fsc147_vit_b.py"
        self.checkpoint_path = checkpoint_path or "train8.pth"
        self.device = self._get_device()
        self.model = None
        self.transform = None

    def _get_device(self):
        """Get the appropriate device (GPU/CPU)"""
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        return device

    def _build_transforms(self):
        """Build image transformation pipeline"""
        normalize = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        return T.Compose([
            T.RandomResize([DEFAULT_IMAGE_SIZE], max_size=MAX_IMAGE_SIZE),
            normalize,
        ])

    def initialize(self):
        """Initialize the model and transforms"""
        try:
            # Set random seeds
            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)

            # Check config file
            if not os.path.exists(self.config_path):
                raise FileNotFoundError(f"Config file not found: {self.config_path}")

            # Load config
            cfg = SLConfig.fromfile(self.config_path)
            cfg.device = str(self.device)

            # Build model
            from models.registry import MODULE_BUILD_FUNCS
            build_func = MODULE_BUILD_FUNCS.get(cfg.modelname)
            if build_func is None:
                raise ValueError(f"Model {cfg.modelname} not found in registry")

            # Initialize model
            self.model, _, _ = build_func(cfg)

            # Check checkpoint file
            if not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

            # Load checkpoint
            checkpoint = torch.load(self.checkpoint_path, map_location=str(self.device))["model"]

            self.model.load_state_dict(checkpoint, strict=False)
            self.model.eval()
            self.model = self.model.to(self.device)

            # Initialize transforms
            self.transform = self._build_transforms()

            logger.info("Model initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Error initializing model: {str(e)}")
            return False

    def process_image(self, image_path, text, exemplar_boxes=None, output_dir=None):
        """
        Process an image to count and visualize objects
        """
        try:
            # Validate inputs
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")

            if self.model is None:
                raise RuntimeError("Model not initialized. Call initialize() first.")

            # Load and prepare image (converting to RGB ensures 3 channels)
            image = Image.open(image_path).convert("RGB")

            # Prepare exemplar boxes
            if exemplar_boxes is None or len(exemplar_boxes) == 0:
                exemplar_boxes = torch.zeros((0, 4), dtype=torch.float32)
            else:
                exemplar_boxes = torch.tensor(exemplar_boxes, dtype=torch.float32)

            # Transform image
            input_image, _ = self.transform(image, {"exemplars": exemplar_boxes})
            
            # --- THE FIX: Pad image BEFORE creating the nested tensor ---
            # input_image shape is [Channels(3), Height, Width]
            c, h, w = input_image.shape
            pad_bottom = (224 - (h % 224)) % 224
            pad_right = (224 - (w % 224)) % 224
            
            if pad_bottom > 0 or pad_right > 0:
                # Pad only Right and Bottom borders
                input_image = torch.nn.functional.pad(input_image, (0, pad_right, 0, pad_bottom))
            # ------------------------------------------------------------

            input_image = input_image.to(self.device)
            
            # Now the nested tensor handles the padded image perfectly
            input_image_nested = nested_tensor_from_tensor_list([input_image])

            # Prepare text prompt
            if not text.endswith('.'):
                text = text + ' in the image.'

            # Prepare targets
            targets = [{
                "caption": text,
                "exemplars": exemplar_boxes.to(self.device),
                "labels": torch.zeros(exemplar_boxes.size(0), dtype=torch.long, device=self.device)
            }]

            # Get predictions
            with torch.no_grad():
                predictions = self.model(
                    input_image_nested,
                    [t["exemplars"] for t in targets],
                    [t["labels"] for t in targets],
                    captions=[t["caption"] for t in targets]
                )

            # Process predictions
            ind_to_filter = self._get_ind_to_filter(text, predictions["token"][0].word_ids)
            logits = predictions["pred_logits"].sigmoid()[0][:, ind_to_filter]
            boxes = predictions["pred_boxes"][0]

            # Filter boxes by confidence
            confidence_scores = logits.max(dim=-1).values
            box_mask = confidence_scores > CONF_THRESH
            boxes = boxes[box_mask, :].cpu().numpy()
            count = boxes.shape[0]

            # Create visualization
            vis_path = None
            if output_dir is not None:
                vis_path = self._create_visualization(image, boxes, image_path, output_dir)

            return count, vis_path

        except Exception as e:
            logger.error(f"Error processing {os.path.basename(image_path)}: {str(e)}")
            raise
        

    def _get_ind_to_filter(self, text, word_ids, keywords=""):
        """Get indices to filter predictions"""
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
                raise Exception("Keywords must be present in input text")
                
        return [i for i, word_id in enumerate(word_ids) if word_id in word_inds]

    def _create_visualization(self, image, boxes, image_path, output_dir=None):
        """Create and save visualization of detections"""
        w, h = image.size
        det_map = np.zeros((h, w))
        det_map[(h * boxes[:, 1]).astype(int), (w * boxes[:, 0]).astype(int)] = 1
        det_map = ndimage.gaussian_filter(det_map, sigma=(w // 200, w // 200), order=0)

        plt.figure(figsize=(12, 8))
        plt.imshow(image)
        plt.imshow(det_map[None, :].transpose(1, 2, 0), 'jet', 
                  interpolation='none', alpha=0.7)
        plt.axis('off')

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            input_filename = os.path.basename(image_path)
            output_filename = f"counted_{input_filename.split('.')[0]}.png"
            output_path = os.path.join(output_dir, output_filename)
            plt.savefig(output_path, bbox_inches='tight', dpi=300)
        else:
            output_path = None

        plt.close()
        return output_path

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

def load_target_images(txt_path):
    """Helper function to parse the text file containing image names."""
    images = []
    with open(txt_path, 'r') as f:
        for line in f:
            # Strip quotes, commas, and whitespace
            clean_name = line.strip(' ",\r\n')
            if clean_name.endswith('.jpg'):
                images.append(clean_name)
    return images

def main():
    counter = ObjectCounter(
        config_path="/DATA/yash22590/CountGD/config/cfg_fsc147_vit_b.py",
        #checkpoint_path="/DATA/yash22590/CountGD/dec21/checkpoint.pth"
        checkpoint_path="/DATA/yash22590/CountGD/checkpoints/checkpoint_fsc147_best.pth"
    )

    if not counter.initialize():
        logger.error("Failed to initialize counter")
        return

    txt_path = "/DATA/yash22590/ImageClasses_FSC147.txt"
    image_text_map = load_image_text_map(txt_path)
    
    # Set this to None to drastically speed up evaluation (disables visualization saving)
    output_dir = None 

    # --- Setup paths for evaluation files ---
    # Update these paths if they are located elsewhere in your directory
    removed_images_txt = "removed_from_fsc147_test.txt" 
    annotation_json = "annotation_FSC147_384.json"     
    
    # Load the specific images to test
    if not os.path.exists(removed_images_txt):
        logger.error(f"Text file missing: {removed_images_txt}")
        return
        
    images_to_process = load_target_images(removed_images_txt)
    logger.info(f"Loaded {len(images_to_process)} target images to evaluate.")

    # Load the ground truth annotations
    if not os.path.exists(annotation_json):
        logger.error(f"Annotation file missing: {annotation_json}")
        return
        
    with open(annotation_json, "r") as f:
        ground_truth_data = json.load(f)

    # Variables to track error
    total_abs_error = 0.0
    processed_count = 0
    # ---------------------------------------------

    # Iterate over the specific removed images instead of the range
    for image_name in images_to_process:
        image_path = f"/DATA/yash22590/CountGD/FSC147_384_V2/images_384_VarV2/{image_name}"

        # 1. Skip if image doesn't exist
        if not os.path.exists(image_path):
            logger.warning(f"Image {image_name} not found on disk, skipping.")
            continue

        # 2. Skip if we don't have the text prompt
        if image_name not in image_text_map:
            logger.warning(f"No text class found for {image_name}, skipping.")
            continue
            
        # 3. Skip if we don't have ground truth points
        if image_name not in ground_truth_data:
            logger.warning(f"No ground truth annotations found for {image_name}, skipping.")
            continue

        text = image_text_map[image_name]
        
        # Ground Truth count is simply the length of the 'points' array for that image
        gt_count = len(ground_truth_data[image_name]['points'])

        try:
            pred_count, vis_path = counter.process_image(
                image_path=image_path,
                text=text,
                output_dir=output_dir 
            )
            
            # Calculate error
            abs_error = abs(pred_count - gt_count)
            total_abs_error += abs_error
            processed_count += 1
            
            # Print the comparison
            print(f"[{image_name}] Pred: {pred_count:4d} | GT: {gt_count:4d} | Abs Error: {abs_error:4d}")

        except Exception as e:
            logger.error(f"Error processing {image_name}: {e}")
            continue

    # Print the final MAE after the loop finishes
    if processed_count > 0:
        mae = total_abs_error / processed_count
        print(f"\n--- Final Results ---")
        print(f"Total Images Evaluated : {processed_count}")
        print(f"Mean Absolute Error    : {mae:.2f}")
    else:
        print("\nNo images were processed successfully.")

if __name__ == "__main__":
    main()