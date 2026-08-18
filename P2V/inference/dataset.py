import numpy as np
import config
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision.utils import save_image

class MapDataset(Dataset):
    def __init__(self, root_dir=None, image_files=None, transform=None):
        """
        Unified dataset for both training and testing.

        :param root_dir: directory where image pairs are stored (scans subfolders).
        :param image_files: optional list of image paths (overrides root_dir if given).
        :param transform: torchvision/albumentations transform
        """
        self.transform = transform

        # If explicit file list is given, use it
        if image_files is not None:
            self.image_files = image_files
        else:
            if root_dir is None:
                raise ValueError("Either root_dir or image_files must be provided")
            self.image_files = []
            for root, _, files in os.walk(root_dir):
                for f in files:
                    if f.lower().endswith((".png", ".jpg", ".jpeg")):
                        self.image_files.append(os.path.join(root, f))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        img_path = self.image_files[index]
        filename = os.path.basename(img_path)      # <<<<<<  NEW: return original filename

        image = np.array(Image.open(img_path).convert("RGB"))

        h, w, c = image.shape
        w_half = w // 2

        # Split image into left (GT), right (input)
        target_image = image[:, :w_half, :]      # Left = Ground Truth
        input_image  = image[:, w_half:, :]      # Right = Input

        # ------- TEST MODE (torchvision transforms) -------
        if self.transform:
            input_image  = self.transform(Image.fromarray(input_image))
            target_image = self.transform(Image.fromarray(target_image))

        # ------- TRAIN MODE (albumentations from config) -------
        else:
            augmented = config.both_transform(image=input_image, image0=target_image)
            input_image  = augmented["image"]
            target_image = augmented["image0"]

            input_image  = config.transform_only_input(image=input_image)["image"]
            target_image = config.transform_only_mask(image=target_image)["image"]

        # ------ return filename too ------
        return input_image, target_image, filename


if __name__ == "__main__":
    dataset = MapDataset("data/train/")
    loader = DataLoader(dataset, batch_size=5)
    for x, y in loader:
        print(f"x shape: {x.shape}, y shape: {y.shape}")
        save_image(x, "x.png")
        save_image(y, "y.png")
        import sys
        sys.exit()
