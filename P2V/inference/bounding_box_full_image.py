import os
import json
import cv2
import numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# -------------------------------------------------------------
# RESOLUTION DEFINITIONS
# -------------------------------------------------------------
SRC_W, SRC_H = 1920, 1080      # original
CROP_W, CROP_H = 1180, 1080    # after center crop
DST_W, DST_H = 512, 512       # final resized

CROP_START_X = (SRC_W - CROP_W) // 2  # center crop offset

sx = DST_W / CROP_W
sy = DST_H / CROP_H

# -------------------------------------------------------------
# GLOBAL OUTPUT FOLDERS
# -------------------------------------------------------------
# Parent folder
PARENT_FOLDER = "hands_categorization"

# Subfolders
GLOBAL_BEST = os.path.join(PARENT_FOLDER, "global_best_hands")
GLOBAL_AVG = os.path.join(PARENT_FOLDER, "global_average_hands")
GLOBAL_WORST = os.path.join(PARENT_FOLDER, "global_worst_hands")

# Create all folders
for f in [GLOBAL_BEST, GLOBAL_AVG, GLOBAL_WORST]:
    os.makedirs(f, exist_ok=True)



# -------------------------------------------------------------
# JSON LOADER
# -------------------------------------------------------------
def load_json_keypoints(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    people = data.get("people", [])
    if len(people) == 0:
        return None, None

    person = people[0]
    left = person.get("hand_left_keypoints_2d", [])
    right = person.get("hand_right_keypoints_2d", [])

    left = np.array(left).reshape(-1, 3) if len(left) > 0 else None
    right = np.array(right).reshape(-1, 3) if len(right) > 0 else None

    return left, right

# -------------------------------------------------------------
# SCALE JSON KEYPOINTS
# -------------------------------------------------------------
def scale_points(points):
    if points is None:
        return None
    scaled = points.copy()
    scaled[:, 0] -= CROP_START_X
    scaled[:, 0] = np.clip(scaled[:, 0], 0, CROP_W)
    scaled[:, 0] *= sx
    scaled[:, 1] *= sy
    return scaled

# -------------------------------------------------------------
# BBOX & UTILITIES
# -------------------------------------------------------------
def hand_bbox(points, pad=10):
    if points is None:
        return None
    if np.all(points[:, :2] == 0):
        return None
    valid = points[:, :2]
    x_min = int(np.min(valid[:, 0]) - pad)
    y_min = int(np.min(valid[:, 1]) - pad)
    x_max = int(np.max(valid[:, 0]) + pad)
    y_max = int(np.max(valid[:, 1]) + pad)
    x_min, y_min = max(x_min, 0), max(y_min, 0)
    return x_min, y_min, x_max, y_max

def draw_bbox(image, bbox, color):
    if bbox is None:
        return image
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    return image

def crop_bbox(image, bbox):
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]

# -------------------------------------------------------------
# SAVE ANNOTATED FRAME WITH METRICS
# -------------------------------------------------------------
def save_full_frame_global(video_name, frame_name, full_img, left_box, right_box, ssim_score, psnr_score):
    # Define ranges
    BEST_SSIM_RANGE = (0.7, 1.0)
    BEST_PSNR_RANGE = (25, 100)

    WORST_SSIM_RANGE = (0.0, 0.4)
    WORST_PSNR_RANGE = (0, 18)

    AVERAGE_SSIM_RANGE = (0.4, 0.7)
    AVERAGE_PSNR_RANGE = (18, 25)

    # ---------------- FIXED BUCKET LOGIC ----------------
    if (BEST_SSIM_RANGE[0] <= ssim_score <= BEST_SSIM_RANGE[1] and
        BEST_PSNR_RANGE[0] <= psnr_score <= BEST_PSNR_RANGE[1]):

        out_dir = GLOBAL_BEST

    elif (WORST_SSIM_RANGE[0] <= ssim_score <= WORST_SSIM_RANGE[1] and
          WORST_PSNR_RANGE[0] <= psnr_score <= WORST_PSNR_RANGE[1]):

        out_dir = GLOBAL_WORST

    elif (AVERAGE_SSIM_RANGE[0] <= ssim_score <= AVERAGE_SSIM_RANGE[1] and
          AVERAGE_PSNR_RANGE[0] <= psnr_score <= AVERAGE_PSNR_RANGE[1]):

        out_dir = GLOBAL_AVG

    else:
        # Optional: handle out-of-range cases explicitly
        out_dir = GLOBAL_AVG   # or create GLOBAL_UNCLASSIFIED / skip saving


    os.makedirs(out_dir, exist_ok=True)
    annotated = full_img.copy()
    annotated = draw_bbox(annotated, left_box, (0,255,0))
    annotated = draw_bbox(annotated, right_box, (255,0,0))
    text = f"SSIM:{ssim_score:.3f}  PSNR:{psnr_score:.2f}"
    cv2.putText(annotated, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
    save_name = f"{video_name}_{frame_name}"
    cv2.imwrite(os.path.join(out_dir, save_name), annotated)

def build_frame_map(folder):
    """Builds a map: '000118' → 'p000000_w025.apple_01_frame000118_m.png'"""
    frame_map = {}
    for fname in os.listdir(folder):
        if not fname.endswith("_m.png"):
            continue
        idx = fname.find("_frame")
        if idx != -1:
            start = idx + 6  # after "_frame"
            if (start + 12 == len(fname) and
                fname[start:start + 6].isdigit() and
                fname[start + 6:] == "_m.png"):
                frame_6digit = fname[start:start + 6]
                frame_map[frame_6digit] = fname
    return frame_map
# -------------------------------------------------------------
# MAIN PROCESS
# -------------------------------------------------------------
def calculate_hand_metrics(json_root, saved_results_root, output_root):
    os.makedirs(output_root, exist_ok=True)
    all_video_metrics = {}

    # For overall averages across all videos
    overall_ssim_total, overall_psnr_total, overall_count = 0, 0, 0

    for video_name in os.listdir(saved_results_root):
        video_path = os.path.join(saved_results_root, video_name)
        if not os.path.isdir(video_path):
            continue

        gt_folder = os.path.join(video_path, "ground_truth")
        gen_folder = os.path.join(video_path, "generated")
        json_folder = os.path.join(json_root, video_name)

        if not os.path.exists(json_folder):
            print(f"Missing JSON folder for: {video_name}")
            continue

        out_gt = os.path.join(output_root, video_name, "gt_bbox")
        out_gen = os.path.join(output_root, video_name, "gen_bbox")
        os.makedirs(out_gt, exist_ok=True)
        os.makedirs(out_gen, exist_ok=True)

        metrics_log = os.path.join(output_root, video_name, "metrics.txt")
        f_log = open(metrics_log, "w")
        f_log.write("Frame\tSSIM\tPSNR\n")
        ssim_total, psnr_total, count = 0, 0, 0

        # === NEW: Build frame mappings from actual filenames ===
        gt_map = build_frame_map(gt_folder)
        gen_map = build_frame_map(gen_folder)

        for json_file in sorted(os.listdir(json_folder)):
            if not json_file.endswith("_keypoints.json"):
                continue

            # Extract frame number from JSON (handles 000000000118 → 118)
            base = json_file.replace("_keypoints.json", "")
            if not base.isdigit():
                continue

            frame_num = int(base)
            frame_6digit = f"{frame_num:06d}"   # → "000118"

            if frame_6digit not in gt_map or frame_6digit not in gen_map:
                print(f"⚠️  Missing images for frame {frame_6digit} in {video_name}")
                continue

            # Get the REAL filenames
            gt_img_name = gt_map[frame_6digit]
            gen_img_name = gen_map[frame_6digit]

            gt_img_path = os.path.join(gt_folder, gt_img_name)
            gen_img_path = os.path.join(gen_folder, gen_img_name)
            json_path = os.path.join(json_folder, json_file)
            frame_name = gt_img_name   # Use real filename for logs & global saves
            # Read raw images
            gt_img = cv2.imread(gt_img_path)
            gen_img = cv2.imread(gen_img_path)

            # JSON keypoints transform
            left, right = load_json_keypoints(json_path)
            left = scale_points(left)
            right = scale_points(right)

            left_box = hand_bbox(left)
            right_box = hand_bbox(right)

            # Draw bboxes
            gt_img_box = draw_bbox(gt_img.copy(), left_box, (0,255,0))
            gt_img_box = draw_bbox(gt_img_box, right_box, (255,0,0))
            gen_img_box = draw_bbox(gen_img.copy(), left_box, (0,255,0))
            gen_img_box = draw_bbox(gen_img_box, right_box, (255,0,0))

            cv2.imwrite(os.path.join(out_gt, frame_name), gt_img_box)
            cv2.imwrite(os.path.join(out_gen, frame_name), gen_img_box)

            # -------- METRICS CALCULATION --------
            crops = []
            for bbox in [left_box, right_box]:
                gt_crop = crop_bbox(gt_img, bbox)
                gen_crop = crop_bbox(gen_img, bbox)
                if gt_crop is not None and gen_crop is not None and gt_crop.size > 0 and gen_crop.size > 0:
                    crops.append((gt_crop, gen_crop))

            frame_ssim, frame_psnr, num_crops = 0, 0, 0

            for gt_crop, gen_crop in crops:
                h, w = gt_crop.shape[:2]
                gen_crop_resized = cv2.resize(gen_crop, (w, h))
                gt_gray = cv2.cvtColor(gt_crop, cv2.COLOR_BGR2GRAY)
                gen_gray = cv2.cvtColor(gen_crop_resized, cv2.COLOR_BGR2GRAY)

                # Safe SSIM window
                min_dim = min(gt_gray.shape[0], gt_gray.shape[1])
                if min_dim < 3:
                    continue
                win = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
                win = max(win, 3)

                ssim_score = ssim(gt_gray, gen_gray, data_range=255, win_size=win)
                psnr_score = psnr(gt_gray, gen_gray, data_range=255)

                frame_ssim += ssim_score
                frame_psnr += psnr_score
                num_crops += 1

            if num_crops > 0:
                frame_ssim /= num_crops
                frame_psnr /= num_crops
                ssim_total += frame_ssim
                psnr_total += frame_psnr
                count += 1

                # Only include non-zero scores for overall average
                if frame_ssim > 0 and frame_psnr > 0:
                    overall_ssim_total += frame_ssim
                    overall_psnr_total += frame_psnr
                    overall_count += 1
            else:
                frame_ssim, frame_psnr = 0, 0

            save_full_frame_global(video_name, frame_name, gen_img, left_box, right_box,
                                   frame_ssim, frame_psnr)

            f_log.write(f"{frame_name}\t{frame_ssim:.4f}\t{frame_psnr:.2f}\n")

        f_log.close()

        avg_ssim = ssim_total / count if count > 0 else 0
        avg_psnr = psnr_total / count if count > 0 else 0
        all_video_metrics[video_name] = (avg_ssim, avg_psnr)
        print(f"{video_name} => SSIM: {avg_ssim:.4f}, PSNR: {avg_psnr:.2f} dB")

    # Compute overall averages across all videos
    overall_avg_ssim = overall_ssim_total / overall_count if overall_count > 0 else 0
    overall_avg_psnr = overall_psnr_total / overall_count if overall_count > 0 else 0
    print(f"\n=== OVERALL AVERAGE ===\nSSIM: {overall_avg_ssim:.4f}, PSNR: {overall_avg_psnr:.2f} dB")

    return all_video_metrics

# -------------------------------------------------------------
# ENTRY POINT
# -------------------------------------------------------------
if __name__ == "__main__":
    json_root = "output_json"
    saved_results_root = "saved_results"
    output_root = "bbox_results"

    all_metrics = calculate_hand_metrics(json_root, saved_results_root, output_root)
    print("Done!")

