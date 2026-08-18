import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
TEST_DIR = "data/test"
EVAL_FOLDER = "saved_results"

# === Learning Rates ===
LR_GEN = 2e-4      # Generator learning rate
LR_DISC = 2e-4     # Discriminator learning rate
LEARNING_RATE = 2e-4
BATCH_SIZE = 16
NUM_WORKERS = 2
CHANNELS_IMG = 3
L1_LAMBDA = 100
LAMBDA_GP = 10
NUM_EPOCHS = 300
LOAD_MODEL = True
SAVE_MODEL = True
CHECKPOINT_DISC = "disc.pth.tar"
CHECKPOINT_GEN = "gen.pth.tar"
MIN_LR = 1e-6


IMAGE_HEIGHT = 512
IMAGE_WIDTH = 1024
# Thresholds for categorizing image quality

BEST_SSIM_RANGE = (0.7, 1.0)
BEST_PSNR_RANGE = (30, 100)

WORST_SSIM_RANGE = (0.0, 0.4)
WORST_PSNR_RANGE = (0, 18)

AVERAGE_SSIM_RANGE = (0.4, 0.7)
AVERAGE_PSNR_RANGE = (18, 30)

BEST_FOLDER = "categorized_results/best"
WORST_FOLDER = "categorized_results/worst"
AVERAGE_FOLDER = "categorized_results/average"

both_transform = A.Compose(
    [A.Resize(width=IMAGE_WIDTH, height=IMAGE_HEIGHT)], additional_targets={"image0": "image"}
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
