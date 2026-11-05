from inference import Model
import cv2
import supervision as sv

CONFIG_PATH = "config\cfg_fsc147_test.py"
WEIGHTS_PATH = "train1.pth"

model = Model(model_config_path=CONFIG_PATH, model_checkpoint_path=WEIGHTS_PATH, device="cuda" if torch.cuda.is_available() else "cpu")

# Load the image
IMAGE_PATH = "FSC147_384_V2\images_384_VarV2\35.jpg"
image = cv2.imread(IMAGE_PATH)

# Set the caption and thresholds
caption = "apple"  # The objects you want to detect
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

# Predict
detections, phrases = model.predict_with_caption(
    image=image,
    caption=caption,
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD
)

# Annotate the image with detections
box_annotator = sv.BoxAnnotator()
annotated_image = box_annotator.annotate(scene=image, detections=detections, labels=phrases)

# Save or display the annotated image
cv2.imwrite("output.jpg", annotated_image)
cv2.imshow("Detections", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

