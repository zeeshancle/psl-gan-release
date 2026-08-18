#!/usr/bin/env python3
"""
Aligned DTW frame saver
Outputs both average normalized and denormalized (raw) DTW results
in the 'aligned' folder (single summary text files).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from plot_videos import draw_frame_2D
from dtw import dtw
import cv2
import torch
from scipy.ndimage import uniform_filter1d

plt.ioff()

# ============================================================
# JOINT INDEX GROUPS
# ============================================================
BODY_IDX = list(range(0, 8))
HAND_IDX = list(range(8, 50))           # left + right
FACE_IDX = list(range(50, 178))
HAND_FACE_IDX = HAND_IDX + FACE_IDX


# ============================================================
# Utility Functions
# ============================================================
def safe_to_pose_2d(vec):
    """Ensure (N,3) reshape and return (N,2) for 2D plotting."""
    if vec.shape[0] % 3 != 0:
        vec = vec[:vec.shape[0] - (vec.shape[0] % 3)]
    return vec.reshape(-1, 3)[:, :2]


def compute_region_dtw(pred_frame, gt_frame, indices):
    """Compute mean Euclidean distance per joint (scale-invariant and region-normalized)."""
    pred = pred_frame[indices]
    gt = gt_frame[indices]

    pred_centered = pred - pred.mean(axis=0, keepdims=True)
    gt_centered = gt - gt.mean(axis=0, keepdims=True)

    pred_scaled = pred_centered / (np.linalg.norm(pred_centered) + 1e-6)
    gt_scaled = gt_centered / (np.linalg.norm(gt_centered) + 1e-6)

    diff = np.linalg.norm(pred_scaled - gt_scaled, axis=1)
    return np.mean(diff)


def plot_aligned_frame(pred_frame, gt_frame, out_path, frame_dtw_dict=None, global_center=None):
    """Draw predicted + ground truth skeletons side by side with DTW metrics."""
    frame_pred = np.ones((900, 900, 3), np.uint8) * 255
    frame_gt = np.ones((900, 900, 3), np.uint8) * 255

    draw_frame_2D(frame_pred, pred_frame, global_center=global_center)
    draw_frame_2D(frame_gt, gt_frame, global_center=global_center)

    cv2.putText(frame_pred, "Predicted", (180, 650),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(frame_gt, "Ground Truth", (180, 650),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    combined = np.concatenate([frame_pred, frame_gt], axis=1)

    if frame_dtw_dict:
        y = 50
        for label, value in frame_dtw_dict.items():
            txt = f"{label}: {value:.4f}"
            cv2.putText(combined, txt, (900, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y += 30

    cv2.imwrite(out_path, combined)


def safe_slice_by_frame_counter(seq):
    """Return sequence up to and including the frame with the largest frame counter."""
    if seq.shape[1] > 1:
        seq_t = torch.tensor(seq)
        _, max_idx = torch.max(seq_t[:, -1], 0)
        max_idx = int(max_idx.item())
        return seq[: max_idx + 1, :]
    return seq


# ============================================================
# Improved DTW Alignment
# ============================================================
def get_aligned_pairs(pred_seq, gt_seq, compress='pred'):
    """
    Run DTW alignment for full sequence and return aligned pairs with local DTW costs.
    """
    pred_seq = safe_slice_by_frame_counter(pred_seq)
    gt_seq = safe_slice_by_frame_counter(gt_seq)

    pred_flat = pred_seq[:, :-1].reshape(pred_seq.shape[0], -1)
    gt_flat = gt_seq[:, :-1].reshape(gt_seq.shape[0], -1)

    distance, cost_matrix, acc_cost_matrix, path = dtw(
        pred_flat, gt_flat, dist=lambda x, y: np.linalg.norm(x - y)
    )

    path_pred_idx = np.array(path[0], dtype=int)
    path_gt_idx = np.array(path[1], dtype=int)

    aligned_full = []
    for pi, gi in zip(path_pred_idx, path_gt_idx):
        frame_distance = cost_matrix[pi, gi]
        aligned_full.append((pred_seq[pi], gt_seq[gi], frame_distance, int(pi), int(gi)))

    aligned_one2one = []
    chosen = set()
    for (pred_frame, gt_frame, frame_dist, pi, gi) in aligned_full:
        key = pi if compress == 'pred' else gi
        if key not in chosen:
            chosen.add(key)
            aligned_one2one.append((pred_frame, gt_frame, frame_dist, pi, gi))

    return aligned_full, aligned_one2one, distance


# ============================================================
# Main Aligned Pose Saving Logic
# ============================================================
def save_aligned_poses_all(output_joints, references, file_paths, config,
                           output_dir='aligned'):
    """
    Save aligned DTW frames and compute global average DTW summaries.
    Outputs:
        aligned/avg_normalized_dtw.txt
        aligned/avg_denormalized_dtw.txt
    """
    os.makedirs(output_dir, exist_ok=True)

    dtw_config = config.get("dtw_ranges", {})
    best_min, best_max = dtw_config.get("best", [0, 0.02])
    avg_min, avg_max = dtw_config.get("average", [0.02, 0.4])
    worst_min, worst_max = dtw_config.get("worst", [0.4, 1.0])

    ### NEW: Buffers for summary
    normalized_summary = []
    denormalized_summary = []

    for pred_seq, gt_seq, video_path in zip(output_joints, references, file_paths):
        video_name = os.path.basename(video_path.rstrip("/"))
        print(f"\n🔹 Processing video: {video_name}")

        video_out_dir = os.path.join(output_dir, video_name)
        for case in ["best", "average", "worst"]:
            os.makedirs(os.path.join(video_out_dir, case), exist_ok=True)

        try:
            aligned_full, aligned_one2one, _ = get_aligned_pairs(
                pred_seq.cpu().numpy(), gt_seq.cpu().numpy(), compress='pred'
            )
            to_save = aligned_one2one if aligned_one2one else aligned_full
            if not to_save:
                print(f" ⚠️ No aligned frames for {video_name}")
                continue

            # Global center for consistent plotting
            all_joints = []
            for p, g, _, _, _ in to_save:
                all_joints.append(safe_to_pose_2d(p))
                all_joints.append(safe_to_pose_2d(g))
            all_joints = np.vstack(all_joints)
            global_center = (all_joints.min(axis=0) + all_joints.max(axis=0)) / 2

            # --- Compute DTWs (RAW) ---
            dtw_vals = np.array([entry[2] for entry in to_save])
            hand_vals, face_vals, handface_vals = [], [], []
            for pred_frame, gt_frame, _, _, _ in to_save:
                p, g = safe_to_pose_2d(pred_frame), safe_to_pose_2d(gt_frame)
                hand_vals.append(compute_region_dtw(p, g, HAND_IDX))
                face_vals.append(compute_region_dtw(p, g, FACE_IDX))
                handface_vals.append(compute_region_dtw(p, g, HAND_FACE_IDX))

            # --- Normalize ---
            def normalize_minmax(arr):
                arr = np.array(arr)
                min_v, max_v = np.min(arr), np.max(arr)
                norm = (arr - min_v) / (max_v - min_v + 1e-8)
                return uniform_filter1d(norm, size=5)

            norm_dtw_full = normalize_minmax(dtw_vals)
            norm_dtw_hand = normalize_minmax(hand_vals)
            norm_dtw_face = normalize_minmax(face_vals)
            norm_dtw_handface = normalize_minmax(handface_vals)

            # --- Save frames by normalized DTW ---
            for i, ((pred_frame, gt_frame, _, pi, gi),
                    fnorm, hnorm, facenorm, hf_norm) in enumerate(
                    zip(to_save, norm_dtw_full, norm_dtw_hand, norm_dtw_face, norm_dtw_handface)
            ):
                pred_pose = safe_to_pose_2d(pred_frame)
                gt_pose = safe_to_pose_2d(gt_frame)

                # Category based on normalized DTW
                if best_min <= fnorm <= best_max:
                    category = "best"
                elif avg_min <= fnorm <= avg_max:
                    category = "average"
                else:
                    category = "worst"

                frame_name = f"{video_name}_frame{i + 1:06d}.png"
                out_path = os.path.join(video_out_dir, category, frame_name)
                plot_aligned_frame(pred_pose, gt_pose, out_path,
                                   frame_dtw_dict={"dtw": fnorm},
                                   global_center=global_center)

            # --- NEW: Store average DTWs for summary files ---
            avg_raw = [np.mean(dtw_vals), np.mean(hand_vals), np.mean(face_vals), np.mean(handface_vals)]
            avg_norm = [np.mean(norm_dtw_full), np.mean(norm_dtw_hand), np.mean(norm_dtw_face), np.mean(norm_dtw_handface)]
            denormalized_summary.append((video_name, *avg_raw))
            normalized_summary.append((video_name, *avg_norm))

            print(f" ✅ {video_name} done | Avg raw DTWs: {avg_raw}")

        except Exception as e:
            print(f" ❌ Exception for {video_name}: {e}")

    ### NEW: Write both summary txt files
    norm_txt = os.path.join(output_dir, "avg_normalized_dtw.txt")
    raw_txt = os.path.join(output_dir, "avg_denormalized_dtw.txt")

    with open(norm_txt, "w") as nf:
        nf.write("video_name\tavg_full_dtw\tavg_hand_dtw\tavg_face_dtw\tavg_handface_dtw\n")
        for v, f, h, fa, hf in normalized_summary:
            nf.write(f"{v}\t{f:.4f}\t{h:.4f}\t{fa:.4f}\t{hf:.4f}\n")

    with open(raw_txt, "w") as rf:
        rf.write("video_name\tavg_full_dtw\tavg_hand_dtw\tavg_face_dtw\tavg_handface_dtw\n")
        for v, f, h, fa, hf in denormalized_summary:
            rf.write(f"{v}\t{f:.4f}\t{h:.4f}\t{fa:.4f}\t{hf:.4f}\n")

    print(f"\n📁 Saved summary files:\n  → {norm_txt}\n  → {raw_txt}")

