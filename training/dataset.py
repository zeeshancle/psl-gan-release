import numpy as np
import config
import os
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision.utils import save_image
import torch


def unnormalize(t):
    """Undo normalization: x * std + mean"""
    if not hasattr(config, "mean") or not hasattr(config, "std"):
        # Default if user didn't define custom values
        mean = torch.tensor([0.5, 0.5, 0.5], device=t.device).view(3,1,1)
        std  = torch.tensor([0.5, 0.5, 0.5], device=t.device).view(3,1,1)
    else:
        mean = torch.tensor(config.mean, device=t.device).view(3,1,1)
        std  = torch.tensor(config.std, device=t.device).view(3,1,1)

    return t * std + mean


class MapDataset(Dataset):
    def __init__(self, root_dir=None, image_files=None, transform=None,
                 save_debug=False):
        """
        Unified dataset with optional saving of before/after transformed images.
        """
        self.transform = transform
        self.save_debug = save_debug

        # Debug directories
        if save_debug:
            self.debug_root = "debug_transforms"
            os.makedirs(self.debug_root, exist_ok=True)
            os.makedirs(f"{self.debug_root}/original", exist_ok=True)
            os.makedirs(f"{self.debug_root}/split_input", exist_ok=True)
            os.makedirs(f"{self.debug_root}/split_target", exist_ok=True)
            os.makedirs(f"{self.debug_root}/transformed_input", exist_ok=True)
            os.makedirs(f"{self.debug_root}/transformed_target", exist_ok=True)
            os.makedirs(f"{self.debug_root}/transformed_input_unnorm", exist_ok=True)
            os.makedirs(f"{self.debug_root}/transformed_target_unnorm", exist_ok=True)

        # Load files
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
        filename = os.path.splitext(os.path.basename(img_path))[0]

        # ---------------------------
        # Load image safely
        # ---------------------------
        try:
            full_img = Image.open(img_path).convert("RGB")
            np_img = np.array(full_img)
        except Exception as e:
            print(f"[WARNING] Skipping broken file {img_path}: {e}")
            return self.__getitem__((index + 1) % len(self.image_files))

        h, w, c = np_img.shape
        w_half = w // 2

        # -------------------------------------
        # SPLIT IMAGES
        # -------------------------------------
        target_np = np_img[:, :w_half, :]   # left side = GT
        input_np  = np_img[:, w_half:, :]   # right side = input

        # Save original/split images (before transformation)
        if self.save_debug:
            full_img.save(f"{self.debug_root}/original/{filename}.png")
            Image.fromarray(input_np).save(f"{self.debug_root}/split_input/{filename}.png")
            Image.fromarray(target_np).save(f"{self.debug_root}/split_target/{filename}.png")

        # -------------------------------------
        # APPLY TRANSFORMS
        # -------------------------------------
        if self.transform:
            inp_t  = self.transform(Image.fromarray(input_np))
            tar_t  = self.transform(Image.fromarray(target_np))
        else:
            # Albumentations for training
            augmented = config.both_transform(image=input_np, image0=target_np)
            inp = augmented["image"]
            tar = augmented["image0"]

            inp_t = config.transform_only_input(image=inp)["image"]
            tar_t = config.transform_only_mask(image=tar)["image"]

        # -------------------------------------
        # SAVE NORMALIZED + UN-NORMALIZED IMAGES
        # -------------------------------------
        if self.save_debug:
            # Save normalized (dark) version
            save_image(inp_t, f"{self.debug_root}/transformed_input/{filename}.png")
            save_image(tar_t, f"{self.debug_root}/transformed_target/{filename}.png")

            # UNNORMALIZE and save (looks normal)
            inp_unnorm = unnormalize(inp_t).clamp(0,1)
            tar_unnorm = unnormalize(tar_t).clamp(0,1)

            save_image(inp_unnorm, f"{self.debug_root}/transformed_input_unnorm/{filename}.png")
            save_image(tar_unnorm, f"{self.debug_root}/transformed_target_unnorm/{filename}.png")

        return inp_t, tar_t

