import os
import shutil
import numpy as np
import cv2
import torch
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import config
import re
import pandas as pd

MAIN_DIR = "image_categories"

GLOBAL_BEST = os.path.join(MAIN_DIR, "global_best")
GLOBAL_AVERAGE = os.path.join(MAIN_DIR, "global_average")
GLOBAL_WORST = os.path.join(MAIN_DIR, "global_worst")

if config.ENABLE_IMAGE_CATEGORIZATION:
    os.makedirs(GLOBAL_BEST, exist_ok=True)
    os.makedirs(GLOBAL_AVERAGE, exist_ok=True)
    os.makedirs(GLOBAL_WORST, exist_ok=True)


# ================= SAVE IMAGE WITH METRICS =================

def save_with_metrics(image_path, save_folder, video_name, frame_name, ssim_score, psnr_score):
    """
    Loads image, writes SSIM + PSNR text on it, saves to global folder.
    """
    img = cv2.imread(image_path)

    if img is None:
        print(f" Could not load: {image_path}")
        return

    text = f"SSIM: {ssim_score:.4f} | PSNR: {psnr_score:.2f}dB"
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)

    save_name = f"{video_name}_{frame_name}"
    save_path = os.path.join(save_folder, save_name)
    cv2.imwrite(save_path, img)


# ================= GLOBAL IMAGE CATEGORIZATION =================

def categorize_image(path, ssim_score, psnr_score):
    video_name = os.path.basename(os.path.dirname(path))
    frame_name = os.path.basename(path)

    def in_range(val, r):
        return r[0] <= val <= r[1]

    if in_range(ssim_score, config.BEST_SSIM_RANGE) and in_range(psnr_score, config.BEST_PSNR_RANGE):
        save_with_metrics(path, GLOBAL_BEST, video_name, frame_name, ssim_score, psnr_score)

    elif in_range(ssim_score, config.WORST_SSIM_RANGE) and in_range(psnr_score, config.WORST_PSNR_RANGE):
        save_with_metrics(path, GLOBAL_WORST, video_name, frame_name, ssim_score, psnr_score)

    elif in_range(ssim_score, config.AVERAGE_SSIM_RANGE) and in_range(psnr_score, config.AVERAGE_PSNR_RANGE):
        save_with_metrics(path, GLOBAL_AVERAGE, video_name, frame_name, ssim_score, psnr_score)


# ================= METRIC CALCULATION =================

def calculate_metrics(gen, loader, folder):
    gen.eval()

    total_ssim, total_psnr = 0.0, 0.0
    num_samples = 0

    os.makedirs(folder, exist_ok=True)
    # ── Use CSV instead of txt ────────────────────────────────
    results_csv = os.path.join(folder, "metrics_per_image.csv")
    metrics_rows = []   # collect here

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(loader, desc="Calculating metrics")):

            # ✅ CAPTURE ORIGINAL IMAGE PATH
            if len(batch) == 3:
                x, y, original_paths = batch
            else:
                x, y = batch
                original_paths = [None]

            x = x.to(config.DEVICE)
            y = y.to(config.DEVICE)

            y_fake = gen(x)

            y_fake = y_fake * 0.5 + 0.5
            y = y * 0.5 + 0.5

            y_fake_np = y_fake.squeeze().cpu().numpy().transpose(1, 2, 0)
            y_np = y.squeeze().cpu().numpy().transpose(1, 2, 0)

            y_fake_np = (y_fake_np * 255).astype(np.uint8)
            y_np = (y_np * 255).astype(np.uint8)

            if y_np.shape[2] == 3:
                y_fake_np = cv2.cvtColor(y_fake_np, cv2.COLOR_RGB2GRAY)
                y_np = cv2.cvtColor(y_np, cv2.COLOR_RGB2GRAY)

            ssim_score = ssim(y_np, y_fake_np, data_range=255)
            psnr_score = psnr(y_np, y_fake_np, data_range=255)

            # ================= WRITE ORIGINAL IMAGE NAME =================
            orig_path = original_paths[0] if original_paths[0] is not None else "UNKNOWN"
            orig_name = os.path.basename(orig_path)

            # Collect row for CSV
            metrics_rows.append({
                "Image_Name": orig_name,
                "SSIM": round(ssim_score, 4),
                "PSNR": round(psnr_score, 2)
            })

            # ── Only categorize / annotate if the generated image exists ───────────────────────
            gen_img_path = os.path.join(folder, f"y_gen_{idx}.png")  # relative path is usually enough
            gen_img_abs  = os.path.abspath(gen_img_path)

            if os.path.isfile(gen_img_abs) and os.path.getsize(gen_img_abs) > 0:
                categorize_image(gen_img_abs, ssim_score, psnr_score)
            else:
                print(f"Skipping categorization — file not found or empty: {gen_img_path}")

            total_ssim   += ssim_score
            total_psnr   += psnr_score
            num_samples  += 1
    # Write CSV once — after the loop
    if metrics_rows:
        df = pd.DataFrame(metrics_rows)
        df.to_csv(results_csv, index=False, float_format="%.4f")
        print(f"Per-image metrics saved: {results_csv}")
    else:
        print(f"No metrics collected → no CSV created in {folder}")
    avg_ssim = total_ssim / num_samples if num_samples > 0 else 0.0
    avg_psnr = total_psnr / num_samples if num_samples > 0 else 0.0

    print(f"\n Video Average SSIM: {avg_ssim:.4f}")
    print(f" Video Average PSNR: {avg_psnr:.2f} dB")

    gen.train()

    return total_ssim, total_psnr, num_samples


# ================= VIDEO CLASSIFICATION =================

def classify_videos(video_metrics, eval_folder):
    classify_root = os.path.join(eval_folder, "classify")
    best_dir  = os.path.join(classify_root, "best")
    avg_dir   = os.path.join(classify_root, "average")
    worst_dir = os.path.join(classify_root, "worst")

    for d in [best_dir, avg_dir, worst_dir]:
        os.makedirs(d, exist_ok=True)

    def in_range(val, r):
        return r[0] <= val <= r[1]

    for v in video_metrics:
        video_name = v["name"]
        ssim_val = v["avg_ssim"]
        psnr_val = v["avg_psnr"]
        video_path = v["video_path"]

        if in_range(ssim_val, config.BEST_SSIM_RANGE) and in_range(psnr_val, config.BEST_PSNR_RANGE):
            shutil.copy(video_path, os.path.join(best_dir, os.path.basename(video_path)))
            print(f" {video_name} → BEST")

        elif in_range(ssim_val, config.WORST_SSIM_RANGE) and in_range(psnr_val, config.WORST_PSNR_RANGE):
            shutil.copy(video_path, os.path.join(worst_dir, os.path.basename(video_path)))
            print(f" {video_name} → WORST")

        elif in_range(ssim_val, config.AVERAGE_SSIM_RANGE) and in_range(psnr_val, config.AVERAGE_PSNR_RANGE):
            shutil.copy(video_path, os.path.join(avg_dir, os.path.basename(video_path)))
            print(f" {video_name} → AVERAGE")

        else:
            print(f" {video_name} did not match any category")

    print(f"\n Video classification saved in {classify_root}")

