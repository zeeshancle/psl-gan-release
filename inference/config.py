import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE ="cuda"
# Flags to control preparation steps
RUN_PREPARE_SUBFOLDERS    = False    # organize loose frames into subfolders
RUN_GENERATE_OUTPUT_JSON  = False   # copy corresponding keypoints JSONs
ENABLE_HAND_METRICS       = False   # run hand-region SSIM/PSNR via OpenPose JSONs; set False if JSONs unavailable
OUTPUT_JSON_DIR           = "data/output_json"  # saved json folders
KEYPOINTS_SOURCE_ROOT     = "data/keypoints_json"
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
TEST_DIR = "data/merged"
EVAL_FOLDER = "results"
LEARNING_RATE = 2e-4
BATCH_SIZE = 16
NUM_WORKERS = 2
IMAGE_SIZE = 1024
CHANNELS_IMG = 3
L1_LAMBDA = 50
LAMBDA_GP = 10
NUM_EPOCHS = 20
LOAD_MODEL = False
SAVE_MODEL = True
CHECKPOINT_DISC = "models/disc.pth.tar"
CHECKPOINT_GEN = "models/gen.pth.tar"
MIN_LR = 1e-6
TEST_JSON_DIR="data/output_json"
IMAGE_HEIGHT = 512
IMAGE_WIDTH = 1024

# === Output control flags (for save_results folder) ===
SAVE_GROUND_TRUTH_IMAGES     = False      #true to get the bounding box and hands ssim and psnr
SAVE_GENERATED_IMAGES         = True          # true to get the bounding box and hands ssim and psnr
SAVE_VIDEO_FOLDERS            = True       # includes videos needed for clasify

# === Extra debug / intermediate images in the root of each video subfolder ===
SAVE_INPUT_IMAGES             = False
SAVE_LABEL_IMAGES             = True        # make true if wanna classify all videos 
SAVE_Y_GEN_IMAGES             = True         #  make true if wanna classify all videos

# === Always generated (cannot be turned off) ===
# - combined_*.png  (input | label | generated side-by-side with text labels)
# - metrics.csv     (per-video + overall if you extend it)
# Thresholds for categorizing image quality

BEST_SSIM_RANGE = (0.9, 1.0)
BEST_PSNR_RANGE = (30, 100)

WORST_SSIM_RANGE = (0.0, 0.6)
WORST_PSNR_RANGE = (0, 18)

AVERAGE_SSIM_RANGE = (0.6, 0.9)
AVERAGE_PSNR_RANGE = (18, 30)

BEST_FOLDER = "categorized_results/best"
WORST_FOLDER = "categorized_results/worst"
AVERAGE_FOLDER = "categorized_results/average"
# config.py
ENABLE_IMAGE_CATEGORIZATION = False   # set False to disable best/avg/worst image saving

# [2026-06-30] Added for IEEE Access reviewer response (computational evaluation):
# Enables reporting of model size, inference speed, and FLOPs so readers can
# judge deployment feasibility on everyday / real-time devices.
REPORT_COMPUTATIONAL_METRICS = True   # set False to skip the stats block entirely
NUM_WARMUP_RUNS               = 3     # dummy forward passes before timing (removes cold-start noise)

both_transform = A.Compose(
    [A.Resize(width=1024, height=512)], additional_targets={"image0": "image"}
)

transform_only_input = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(p=0.2),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ]
)

transform_only_mask = A.Compose(
    [
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ]
)
