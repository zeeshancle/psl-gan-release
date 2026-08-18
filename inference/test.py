import torch
import torchvision
from utils import load_checkpoint
from generator_model import Generator
from dataset import MapDataset
from torch.utils.data import DataLoader
import config
import os
import torchvision.transforms as transforms
import time
from datetime import datetime
from evaluation import calculate_metrics, classify_videos
import re
import shutil
from tqdm import tqdm
import numpy as np
import cv2
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# === Import hands_ssim functions ===
from bounding_box_full_image import calculate_hand_metrics

# Device is read from config.py (DEVICE = "cpu" or "cuda") — do not override here


# ==========================================
# [2026-06-30] Computational evaluation block
# Added to address IEEE Access reviewer feedback: "Details about model size,
# inference speed, and computational cost would help readers understand whether
# the system can run on everyday devices."
# ==========================================
def report_model_stats(gen, output_folder):
    """
    Measures and saves:
      - Total / trainable parameter count
      - Model memory footprint (MB)
      - Checkpoint file size on disk (MB)
      - GMACs / FLOPs (via torchinfo or thop; skipped gracefully if neither installed)
      - Warmup + single-image latency on the configured DEVICE
    Results are printed to console and saved to <output_folder>/computational_metrics.csv
    """
    # ── Parameter count ──────────────────────────────────────────────
    total_params     = sum(p.numel() for p in gen.parameters())
    trainable_params = sum(p.numel() for p in gen.parameters() if p.requires_grad)

    # ── In-memory size (parameters + buffers) ────────────────────────
    param_bytes  = sum(p.nelement() * p.element_size() for p in gen.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in gen.buffers())
    model_mem_mb = (param_bytes + buffer_bytes) / (1024 ** 2)

    # ── Checkpoint file size on disk ─────────────────────────────────
    ckpt_disk_mb = 0.0
    if os.path.isfile(config.CHECKPOINT_GEN):
        ckpt_disk_mb = os.path.getsize(config.CHECKPOINT_GEN) / (1024 ** 2)

    # ── FLOPs / GMACs ────────────────────────────────────────────────
    flops_gmacs = "N/A"
    dummy = torch.zeros(1, config.CHANNELS_IMG,
                        config.IMAGE_HEIGHT, config.IMAGE_WIDTH).to(config.DEVICE)
    try:
        from torchinfo import summary as _ti_summary
        _info = _ti_summary(gen, input_data=dummy, verbose=0)
        flops_gmacs = f"{_info.total_mult_adds / 1e9:.2f}"
    except ImportError:
        try:
            from thop import profile as _thop_profile
            _macs, _ = _thop_profile(gen, inputs=(dummy,), verbose=False)
            flops_gmacs = f"{_macs / 1e9:.2f}"
        except ImportError:
            flops_gmacs = "N/A (install torchinfo or thop)"

    # ── Single-image latency on configured device (warmup + 1 run) ───
    gen.eval()
    with torch.no_grad():
        for _ in range(config.NUM_WARMUP_RUNS):
            _ = gen(dummy)
        if torch.cuda.is_available() and "cuda" in str(config.DEVICE):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = gen(dummy)
        if torch.cuda.is_available() and "cuda" in str(config.DEVICE):
            torch.cuda.synchronize()
        single_latency_ms = (time.perf_counter() - t0) * 1000.0
    gen.train()
    single_fps = 1000.0 / single_latency_ms if single_latency_ms > 0 else 0.0

    # ── GPU latency: 10 warmup + 50 averaged runs ─────────────────────
    # [2026-06-30] Added per reviewer recommendation: report GPU latency to
    # back the "GPU deployment needed" conclusion with an actual number.
    # Uses 50-run average to reduce variance; syncs eliminate async timing error.
    gpu_latency_ms = None
    gpu_fps        = None
    if torch.cuda.is_available():
        gpu_dummy = torch.zeros(1, config.CHANNELS_IMG,
                                config.IMAGE_HEIGHT, config.IMAGE_WIDTH).to("cuda")
        gen.to("cuda")
        gen.eval()
        with torch.no_grad():
            for _ in range(10):
                gen(gpu_dummy)
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
            for _ in range(50):
                gen(gpu_dummy)
            torch.cuda.synchronize()
            gpu_latency_ms = (time.perf_counter() - _t0) / 50 * 1000.0
        gen.train()
        gen.to(config.DEVICE)   # restore original device
        gpu_fps = 1000.0 / gpu_latency_ms if gpu_latency_ms > 0 else 0.0

    # ── Print ─────────────────────────────────────────────────────────
    print("\n====== Computational Model Statistics (2026-06-30) ======")
    print(f"  Total Parameters      : {total_params:,}")
    print(f"  Trainable Parameters  : {trainable_params:,}")
    print(f"  Model Memory Footprint: {model_mem_mb:.2f} MB")
    print(f"  Checkpoint File Size  : {ckpt_disk_mb:.2f} MB")
    print(f"  Computational Cost    : {flops_gmacs} GMACs")
    print(f"  Single-image Latency  : {single_latency_ms:.1f} ms  ({single_fps:.2f} FPS) on {config.DEVICE}")
    if gpu_latency_ms is not None:
        print(f"  GPU Latency (50-run)  : {gpu_latency_ms:.2f} ms  ({gpu_fps:.2f} FPS) on cuda")
    else:
        print(f"  GPU Latency           : N/A (no CUDA device found)")
    print("=========================================================\n")

    # ── Save CSV ──────────────────────────────────────────────────────
    os.makedirs(output_folder, exist_ok=True)
    stats = {
        "total_parameters":        total_params,
        "trainable_parameters":    trainable_params,
        "model_memory_mb":         round(model_mem_mb, 2),
        "checkpoint_disk_mb":      round(ckpt_disk_mb, 2),
        "flops_gmacs":             flops_gmacs,
        "single_image_latency_ms": round(single_latency_ms, 2),
        "single_image_fps":        round(single_fps, 2),
        "gpu_latency_ms":          round(gpu_latency_ms, 2) if gpu_latency_ms else "N/A",
        "gpu_fps":                 round(gpu_fps, 2) if gpu_fps else "N/A",
        "device":                  str(config.DEVICE),
    }
    stats_csv = os.path.join(output_folder, "computational_metrics.csv")
    pd.DataFrame([stats]).to_csv(stats_csv, index=False)
    print(f"  Computational metrics saved → {stats_csv}")
    return stats
# ==========================================


# ==========================================
# Helper functions for image/tensor handling
# ==========================================
def tensor_to_pil(tensor):
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ==========================================
# Save results and generate videos
# ==========================================
def save_results(gen, loader, folder, fps=25):
    gen.eval()
    os.makedirs(folder, exist_ok=True)

    gt_folder = os.path.join(folder, "ground_truth")
    gen_folder = os.path.join(folder, "generated")
    # Only create these folders if we plan to save images there
    if config.SAVE_GROUND_TRUTH_IMAGES:
        os.makedirs(gt_folder, exist_ok=True)
    if config.SAVE_GENERATED_IMAGES:
        os.makedirs(gen_folder, exist_ok=True)

    # [2026-06-30] Collect per-frame inference latencies to report inference
    # speed (ms/frame and FPS) as requested by IEEE Access reviewer.
    frame_latencies_ms = []

    with torch.no_grad():
        for idx, (x, y, filename) in enumerate(tqdm(loader, desc="Saving outputs")):
            x = x.to(config.DEVICE)
            y = y.to(config.DEVICE)
            # [2026-06-30] Time the generator forward pass only (excludes I/O).
            # Sync before/after on GPU so async CUDA ops don't skew the measurement.
            if torch.cuda.is_available() and "cuda" in str(config.DEVICE):
                torch.cuda.synchronize()
            _t0 = time.perf_counter()
            y_fake = gen(x)
            if torch.cuda.is_available() and "cuda" in str(config.DEVICE):
                torch.cuda.synchronize()
            frame_latencies_ms.append((time.perf_counter() - _t0) * 1000.0)

            # Unnormalize
            x = x * 0.5 + 0.5
            y = y * 0.5 + 0.5
            y_fake = y_fake * 0.5 + 0.5

            # Original filename
            img_name = filename[0] if isinstance(filename, (list, tuple)) else filename
            combined_name = f"combined_{img_name}"
            combined_path = os.path.join(folder, combined_name)


            # Save combined image
            combined = torch.cat([x.cpu(), y.cpu(), y_fake.cpu()], dim=3)
            torchvision.utils.save_image(combined, combined_path)

            # Add text labels on combined image
            pil_img = Image.open(combined_path).convert("RGB")
            draw = ImageDraw.Draw(pil_img)
            try:
                font = ImageFont.truetype("arial.ttf", 24)
            except:
                font = ImageFont.load_default()
            w, h = pil_img.size
            sec = w // 3
            draw.text((sec//2 - 20, 10), "Input", fill=(255,255,255), font=font)
            draw.text((sec + sec//2 - 30, 10), "Label", fill=(255,255,255), font=font)
            draw.text((2*sec + sec//2 - 50, 10), "Generated", fill=(255,255,255), font=font)
            pil_img.save(combined_path)
            
            # ───────────────────────────────────────────────
            # 2. Conditional saves of gen/label/input
            # ───────────────────────────────────────────────
            if config.SAVE_GROUND_TRUTH_IMAGES:
                gt_path = os.path.join(gt_folder, img_name)
                torchvision.utils.save_image(y.cpu(), gt_path)

            if config.SAVE_GENERATED_IMAGES:
                gen_path = os.path.join(gen_folder, img_name)
                torchvision.utils.save_image(y_fake.cpu(), gen_path)

            if config.SAVE_INPUT_IMAGES:
                input_path = os.path.join(folder, f"input_{idx}.png")
                torchvision.utils.save_image(x.cpu(), input_path)

            if config.SAVE_LABEL_IMAGES:
                label_path = os.path.join(folder, f"label_{idx}.png")
                torchvision.utils.save_image(y.cpu(), label_path)

            if config.SAVE_Y_GEN_IMAGES:
                y_gen_path = os.path.join(folder, f"y_gen_{idx}.png")
                torchvision.utils.save_image(y_fake.cpu(), y_gen_path)

    gen.train()
    print(f"Saved images in {folder}")
    # [2026-06-30] Return latency list so callers can aggregate inference-speed stats.
    return frame_latencies_ms

# ==========================================
# Create side-by-side and predicted videos
# ==========================================
def make_video_from_frames(folder, video_name, fps=25):
    label_frames = sorted(
        [f for f in os.listdir(folder) if f.startswith("label_") and f.endswith(".png")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )
    gen_frames = sorted(
        [f for f in os.listdir(folder) if f.startswith("y_gen_") and f.endswith(".png")],
        key=lambda x: int(x.split("_")[2].split(".")[0])
    )
    if not label_frames or not gen_frames or len(label_frames) != len(gen_frames):
        print(f" Missing or unequal label/gen frames in {folder}, skipping video.")
        return
    video_subfolder = os.path.join(folder, "video")
    os.makedirs(video_subfolder, exist_ok=True)
    video_path = os.path.join(video_subfolder, f"{video_name}_label_vs_gen.mp4")
    
    first_label = cv2.imread(os.path.join(folder, label_frames[0]))
    first_gen = cv2.imread(os.path.join(folder, gen_frames[0]))
    height, width, _ = first_label.shape
    combined_width = width * 2
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (combined_width, height))
    for lf, gf in zip(label_frames, gen_frames):
        label_img = cv2.imread(os.path.join(folder, lf))
        gen_img = cv2.imread(os.path.join(folder, gf))
        if label_img.shape != gen_img.shape:
            gen_img = cv2.resize(gen_img, (label_img.shape[1], label_img.shape[0]))
        combined = np.concatenate((label_img, gen_img), axis=1)
        out.write(combined)
    out.release()
    print(f" Side-by-side video saved at {video_path}")


def make_predicted_video(folder, video_name, fps=25):
    gen_frames = sorted(
        [f for f in os.listdir(folder) if f.startswith("y_gen_") and f.endswith(".png")],
        key=lambda x: int(x.split("_")[2].split(".")[0])
    )
    if not gen_frames:
        print(f"⚠️ No predicted frames found in {folder}, skipping predicted-only video.")
        return
    video_subfolder = os.path.join(folder, "video")
    os.makedirs(video_subfolder, exist_ok=True)
    video_path = os.path.join(video_subfolder, f"{video_name}_predicted.mp4")
    first_gen = cv2.imread(os.path.join(folder, gen_frames[0]))
    height, width, _ = first_gen.shape
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for gf in gen_frames:
        gen_img = cv2.imread(os.path.join(folder, gf))
        if gen_img is None:
            continue
        if gen_img.shape[:2] != (height, width):
            gen_img = cv2.resize(gen_img, (width, height))
        out.write(gen_img)
    out.release()
    print(f"✅ Predicted-only video saved: {video_path}")


# ==========================================
# Process video folder
# ==========================================
def process_video_folder(video_input_dir, video_output_dir, gen, test_transform):
    image_files = [os.path.join(video_input_dir, f) for f in sorted(os.listdir(video_input_dir))
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if len(image_files) == 0:
        print(f" Skipping {video_input_dir}, no images found.")
        # [2026-06-30] Return empty latency list alongside existing zeroed metrics.
        return 0.0, 0.0, 0, []
    dataset = MapDataset(image_files=image_files, transform=test_transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    os.makedirs(video_output_dir, exist_ok=True)
    print(f"=> Saving results for {video_input_dir} into {video_output_dir}")
    # [2026-06-30] Capture per-frame latencies returned by save_results.
    frame_latencies_ms = save_results(gen, loader, video_output_dir)
    if config.SAVE_VIDEO_FOLDERS:
        print(f"=> Generating videos for {video_input_dir}")
        make_video_from_frames(video_output_dir, os.path.basename(video_input_dir), fps=25)
        make_predicted_video(video_output_dir, os.path.basename(video_input_dir), fps=25)
    print(f"=> Calculating metrics for {video_input_dir}")
    # [2026-06-30] Pass latencies back to main() for global aggregation.
    return *calculate_metrics(gen, loader, video_output_dir), frame_latencies_ms

def organize_frames_into_subfolders(frame_root: str):
    """
    Moves loose frames like p001233_w074.egg_03_frame000118_m.png
    into subfolders like w074.egg_03/
    """
    moved_count = 0

    for file in sorted(os.listdir(frame_root)):
        file_path = os.path.join(frame_root, file)
        if not os.path.isfile(file_path):
            continue
        if "_frame" not in file:
            continue

        try:
            subfolder = extract_subfolder_name(file)
            subfolder_path = os.path.join(frame_root, subfolder)
            os.makedirs(subfolder_path, exist_ok=True)

            dest_path = os.path.join(subfolder_path, file)
            shutil.move(file_path, dest_path)
            moved_count += 1
            # print(f"Moved: {file} → {subfolder}/")
        except ValueError as e:
            print(f"Skipped: {file} → {e}")

    print(f"→ Frames organized. Total moved: {moved_count}")


def extract_subfolder_name(filename: str) -> str:
    name = os.path.splitext(filename)[0]
    match = re.search(r'_([wW]\d+\.[a-zA-Z0-9._-]+)_frame', name)
    if not match:
        raise ValueError(f"Cannot extract subfolder from: {filename}")
    subfolder = match.group(1)
    if not (subfolder.startswith(('w', 'W')) and '.' in subfolder):
        raise ValueError(f"Subfolder name looks invalid: {subfolder}")
    return subfolder


def copy_keypoints_json(frame_root: str, keypoints_root: str, output_json_root: str):
    """
    For each frame in frame_root/*/ , copy matching JSON from keypoints_root
    """
    os.makedirs(output_json_root, exist_ok=True)

    copied = 0
    missing = 0

    for subfolder in sorted(os.listdir(frame_root)):
        sub_path = os.path.join(frame_root, subfolder)
        if not os.path.isdir(sub_path):
            continue

        print(f"  Processing subfolder: {subfolder}")

        dest_sub = os.path.join(output_json_root, subfolder)
        os.makedirs(dest_sub, exist_ok=True)

        for frame_file in os.listdir(sub_path):
            if "_frame" not in frame_file:
                continue

            try:
                frame_num = extract_frame_number(frame_file)
                json_name = f"{frame_num:012d}_keypoints.json"

                src_json = os.path.join(keypoints_root, subfolder, json_name)
                dst_json = os.path.join(dest_sub, json_name)

                if os.path.exists(src_json):
                    shutil.copy2(src_json, dst_json)
                    copied += 1
                else:
                    missing += 1
                    print(f"    ✗ Missing: {json_name}")

            except ValueError as e:
                print(f"    Skipped {frame_file} → {e}")

    print(f"→ JSON files copied: {copied} | Missing: {missing}")


def extract_frame_number(filename: str) -> int:
    name = os.path.splitext(filename)[0]
    # trailing underscore is optional — handles both
    # w127.write_02_frame000338.png  (no suffix after digits)
    # p001233_w074.egg_03_frame000118_m.png  (suffix after digits)
    match = re.search(r'_frame(\d{6})', name)
    if not match:
        raise ValueError(f"Cannot extract frame number from: {filename}")
    return int(match.group(1))
# ==========================================
# Main function
# ==========================================
def main():
    start_time = datetime.now()
    start_ts = time.time()
    # ───────────────────────────────────────────────────────────────
    # 1. Optional: Organize loose frames into subfolders
    # ───────────────────────────────────────────────────────────────
    if config.RUN_PREPARE_SUBFOLDERS:
        print("→ Running frame subfolder organization...")
        organize_frames_into_subfolders(config.TEST_DIR)           # we'll define this function below
        print("→ Frame organization finished.\n")

    # ───────────────────────────────────────────────────────────────
    # 2. Optional: Copy corresponding JSON keypoints files
    # ───────────────────────────────────────────────────────────────
    if config.RUN_GENERATE_OUTPUT_JSON:
        print("→ Copying keypoints JSON files...")
        copy_keypoints_json(
            frame_root=config.TEST_DIR,
            keypoints_root=config.KEYPOINTS_SOURCE_ROOT,           # add this to config.py
            output_json_root=config.OUTPUT_JSON_DIR
        )
        print("→ JSON copying finished.\n")

    test_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_HEIGHT, config.IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
    ])

    gen = Generator(in_channels=3).to(config.DEVICE)
    load_checkpoint(config.CHECKPOINT_GEN, gen)

    parent_input = config.TEST_DIR
    parent_output = config.EVAL_FOLDER
    os.makedirs(parent_output, exist_ok=True)

    # [2026-06-30] Report model size, parameters, FLOPs, and single-image
    # latency immediately after loading, before the inference loop begins.
    # Addresses IEEE Access reviewer request for computational evaluation.
    if config.REPORT_COMPUTATIONAL_METRICS:
        comp_stats = report_model_stats(gen, parent_output)

    global_ssim, global_psnr, global_samples = 0.0, 0.0, 0
    # [2026-06-30] Accumulate per-frame latencies across all videos.
    all_latencies_ms = []
    video_metrics = []

    for video_name in sorted(os.listdir(parent_input)):
        video_input_dir = os.path.join(parent_input, video_name)
        if not os.path.isdir(video_input_dir):
            continue
        video_output_dir = os.path.join(parent_output, video_name)

        # [2026-06-30] Unpack latency list returned by process_video_folder.
        total_ssim, total_psnr, num_samples, frame_latencies_ms = process_video_folder(
            video_input_dir, video_output_dir, gen, test_transform
        )
        all_latencies_ms.extend(frame_latencies_ms)

        if num_samples > 0:
            avg_ssim = total_ssim / num_samples
            avg_psnr = total_psnr / num_samples
            if config.SAVE_VIDEO_FOLDERS:
                    video_path = os.path.join(
                        video_output_dir, "video", f"{video_name}_label_vs_gen.mp4"
                    )
            else:
                video_path = ""   # or None – classify_videos should handle empty string
            video_metrics.append({
                "name":        video_name,
                "avg_ssim":    avg_ssim,
                "avg_psnr":    avg_psnr,
                "video_path":  video_path,
                "num_samples": num_samples,   # [2026-06-30] frames per word for per-word latency calc
            })
            global_ssim += total_ssim
            global_psnr += total_psnr
            global_samples += num_samples

    # -------------------------
    # Overall metrics
    # -------------------------
    summary_rows = []

    if global_samples > 0:
        overall_ssim = global_ssim / global_samples
        overall_psnr = global_psnr / global_samples
        print(f"\n==============================")
        print(f" Overall Average SSIM: {overall_ssim:.4f}")
        print(f" Overall Average PSNR: {overall_psnr:.2f} dB")
        print(f"==============================")

        summary_rows.append({
            "video":        "OVERALL",
            "avg_ssim":     round(overall_ssim, 4),
            "avg_psnr":     round(overall_psnr, 2),
            "num_samples":  global_samples,
            "video_path":   ""
        })

    for m in video_metrics:
        summary_rows.append({
            "video":        m["name"],
            "avg_ssim":     round(m["avg_ssim"], 4),
            "avg_psnr":     round(m["avg_psnr"], 2),
            "num_samples":  None,   # you can compute if needed
            "video_path":   m["video_path"]
        })

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        summary_csv_path = os.path.join(parent_output, "metrics_summary_all_videos.csv")
        df_summary.to_csv(summary_csv_path, index=False, float_format="%.4f")
        print(f"Summary metrics (overall + per video) saved → {summary_csv_path}")

    if video_metrics:
        classify_videos(video_metrics, parent_output)

    # -------------------------
    # HAND METRICS USING hands_ssim.py
    # -------------------------
    if config.ENABLE_HAND_METRICS:
        json_root = config.TEST_JSON_DIR
        saved_results_root = parent_output
        output_root = os.path.join(parent_output, "hand_bbox_results")

        print("\nCalculating hand SSIM/PSNR metrics...")
        all_hand_metrics = calculate_hand_metrics(json_root, saved_results_root, output_root)
        print("✅ Hand SSIM/PSNR metrics saved and annotated frames generated.")
    else:
        print("\nSkipping hand SSIM/PSNR metrics (ENABLE_HAND_METRICS = False).")

    # -------------------------
    # [2026-06-30] Inference-speed summary across all videos
    # Computes mean / std / min / max latency and effective FPS so the paper
    # can report real-world throughput on the test hardware (CPU in this run).
    # Requested by IEEE Access reviewer for computational evaluation section.
    # -------------------------
    if config.REPORT_COMPUTATIONAL_METRICS and all_latencies_ms:
        lat_arr = np.array(all_latencies_ms)
        mean_lat  = float(np.mean(lat_arr))
        std_lat   = float(np.std(lat_arr))
        min_lat   = float(np.min(lat_arr))
        max_lat   = float(np.max(lat_arr))
        mean_fps  = 1000.0 / mean_lat if mean_lat > 0 else 0.0
        total_frames = len(lat_arr)

        # [2026-06-30] Per-word generation time — avg frames per sign × per-frame latency
        # Requested by reviewer: deployment-meaningful unit is one complete sign, not one frame.
        word_frame_counts  = [m["num_samples"] for m in video_metrics if m.get("num_samples")]
        avg_frames_per_word = float(np.mean(word_frame_counts)) if word_frame_counts else 0.0
        per_word_cpu_s      = mean_lat * avg_frames_per_word / 1000.0
        gpu_lat             = comp_stats.get("gpu_latency_ms") if config.REPORT_COMPUTATIONAL_METRICS else None
        per_word_gpu_s      = (float(gpu_lat) * avg_frames_per_word / 1000.0
                               if gpu_lat not in (None, "N/A") else None)

        print("\n====== Inference Speed Summary (2026-06-30) ======")
        print(f"  Total frames timed    : {total_frames}")
        print(f"  Mean latency          : {mean_lat:.1f} ms/frame")
        print(f"  Std  latency          : {std_lat:.1f} ms")
        print(f"  Min  latency          : {min_lat:.1f} ms")
        print(f"  Max  latency          : {max_lat:.1f} ms")
        print(f"  Effective FPS         : {mean_fps:.2f}  (device: {config.DEVICE})")
        print(f"  Avg frames per word   : {avg_frames_per_word:.1f}")
        print(f"  Per-word time (CPU)   : {per_word_cpu_s:.2f} s")
        if per_word_gpu_s is not None:
            print(f"  Per-word time (GPU)   : {per_word_gpu_s:.2f} s")
        print(f"  Real-time threshold   : 40 ms / 25 FPS  →  {'PASS' if mean_lat <= 40 else 'FAIL (needs GPU)'}")
        print("===================================================\n")

        # Update the computational_metrics.csv with the full-run latency stats
        comp_csv = os.path.join(parent_output, "computational_metrics.csv")
        if os.path.isfile(comp_csv):
            df_comp = pd.read_csv(comp_csv)
        else:
            df_comp = pd.DataFrame()
        df_comp["total_frames_timed"]         = total_frames
        df_comp["mean_latency_ms"]            = round(mean_lat, 2)
        df_comp["std_latency_ms"]             = round(std_lat, 2)
        df_comp["min_latency_ms"]             = round(min_lat, 2)
        df_comp["max_latency_ms"]             = round(max_lat, 2)
        df_comp["effective_fps"]              = round(mean_fps, 2)
        df_comp["avg_frames_per_word"]        = round(avg_frames_per_word, 1)
        df_comp["per_word_time_cpu_s"]        = round(per_word_cpu_s, 2)
        df_comp["per_word_time_gpu_s"]        = round(per_word_gpu_s, 2) if per_word_gpu_s is not None else "N/A"
        df_comp["realtime_threshold_ms"]      = 40
        df_comp["meets_realtime_25fps"]       = mean_lat <= 40
        df_comp.to_csv(comp_csv, index=False)
        print(f"  Inference speed stats appended → {comp_csv}")

    # -------------------------
    # Testing log
    # -------------------------
    end_time = datetime.now()
    end_ts = time.time()
    total_time = end_ts - start_ts
    total_time_str = str(datetime.utcfromtimestamp(total_time).strftime("%H:%M:%S"))

    log_file = os.path.join(parent_output, "testing_time_log.txt")
    with open(log_file, "w") as f:
        f.write(f"Testing Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Testing End Time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Testing Time: {total_time_str}\n")
        # [2026-06-30] Append computational metrics to the existing log so
        # all evaluation evidence is in one place for the paper appendix.
        if config.REPORT_COMPUTATIONAL_METRICS and all_latencies_ms:
            f.write(f"\n--- Computational Evaluation (added 2026-06-30 for IEEE Access) ---\n")
            f.write(f"Total Parameters      : {comp_stats['total_parameters']:,}\n")
            f.write(f"Trainable Parameters  : {comp_stats['trainable_parameters']:,}\n")
            f.write(f"Model Memory (MB)     : {comp_stats['model_memory_mb']}\n")
            f.write(f"Checkpoint Size (MB)  : {comp_stats['checkpoint_disk_mb']}\n")
            f.write(f"FLOPs (GMACs)         : {comp_stats['flops_gmacs']}\n")
            f.write(f"Single-image Latency  : {comp_stats['single_image_latency_ms']} ms\n")
            f.write(f"Single-image FPS      : {comp_stats['single_image_fps']}\n")
            f.write(f"Mean Latency (full run) : {round(mean_lat, 2)} ms\n")
            f.write(f"Effective FPS (full run): {round(mean_fps, 2)}\n")
            f.write(f"Avg Frames per Word     : {round(avg_frames_per_word, 1)}\n")
            f.write(f"Per-word Time (CPU)     : {round(per_word_cpu_s, 2)} s\n")
            f.write(f"Per-word Time (GPU)     : {round(per_word_gpu_s, 2) if per_word_gpu_s is not None else 'N/A'} s\n")
            f.write(f"Device                  : {config.DEVICE}\n")

    print(f"\n Testing log saved to {log_file}")


if __name__ == "__main__":
    main()

