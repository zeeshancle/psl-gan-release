import os
import cv2
import math
import torch
import numpy as np
from dtw import dtw
from constants import PAD_TOKEN

TOTAL_JOINTS = 178  # 534D = 8 (body) + 42 (hands) + 128 (face)

# ============================================================
# Skeletal Model (body + hands)
# ============================================================
def getSkeletalModelStructure():
    skeleton = []

    # Body (0–7)
    skeleton += [
        (0, 1, 0), (1, 2, 1), (2, 3, 2), (3, 4, 3),
        (1, 5, 1), (5, 6, 2), (6, 7, 3)
    ]

    # Left hand (8–28)
    lh = 8
    skeleton += [
        (lh + 0, lh + 1, 4), (lh + 1, lh + 2, 4), (lh + 2, lh + 3, 4), (lh + 3, lh + 4, 4),
        (lh + 0, lh + 5, 4), (lh + 5, lh + 6, 4), (lh + 6, lh + 7, 4), (lh + 7, lh + 8, 4),
        (lh + 0, lh + 9, 4), (lh + 9, lh +10, 4), (lh +10, lh +11, 4), (lh +11, lh +12, 4),
        (lh + 0, lh +13, 4), (lh +13, lh +14, 4), (lh +14, lh +15, 4), (lh +15, lh +16, 4),
        (lh + 0, lh +17, 4), (lh +17, lh +18, 4), (lh +18, lh +19, 4), (lh +19, lh +20, 4),
    ]

    # Right hand (29–49)
    rh = 29
    skeleton += [
        (rh + 0, rh + 1, 5), (rh + 1, rh + 2, 5), (rh + 2, rh + 3, 5), (rh + 3, rh + 4, 5),
        (rh + 0, rh + 5, 5), (rh + 5, rh + 6, 5), (rh + 6, rh + 7, 5), (rh + 7, rh + 8, 5),
        (rh + 0, rh + 9, 5), (rh + 9, rh +10, 5), (rh +10, rh +11, 5), (rh +11, rh +12, 5),
        (rh + 0, rh +13, 5), (rh +13, rh +14, 5), (rh +14, rh +15, 5), (rh +15, rh +16, 5),
        (rh + 0, rh +17, 5), (rh +17, rh +18, 5), (rh +18, rh +19, 5), (rh +19, rh +20, 5),
    ]

    return skeleton


# ============================================================
# Face Landmark Subset (128 points in dataset: indices 50–177)
# ============================================================
FACE_IDX = sorted(set([
    10,338,297,332,284,251,389,356,454,323,361,288,
    397,365,379,378,400,377,152,148,176,149,150,136,
    172,58,132,93,234,127,162,21,54,103,67,109,
    61,146,91,181,84,17,314,405,321,375,291,308,
    324,318,402,317,14,87,178,88,95,185,40,39,37,
    0,267,269,270,409,415,310,311,312,13,82,81,
    42,183,78,
    362,382,381,380,374,373,390,249,
    263,466,388,387,386,385,384,398,
    33,7,163,144,145,153,154,155,
    133,173,157,158,159,160,161,246,
    336,296,334,293,300,276,283,282,295,285,
    70,63,105,66,107,55,65,52,53,46
]))
FACE_MAP = {mp_idx: 50 + i for i, mp_idx in enumerate(FACE_IDX)}

FACE_OVAL = [FACE_MAP[i] for i in [
    10,338,297,332,284,251,389,356,
    454,323,361,288,397,365,379,378,
    400,377,152,148,176,149,150,136,
    172,58,132,93,234,127,162,21,
    54,103,67,109
] if i in FACE_MAP]

OUTER_LIPS = [FACE_MAP[i] for i in [
    61,146,91,181,84,17,314,405,
    321,375,291,308,324,318,402,317,
    14,87,178,88,95,185,40,39,
    37,0,267,269,270,409,415,310,
    311,312,13,82,81,42,183,78
] if i in FACE_MAP]

INNER_LIPS = [FACE_MAP[i] for i in [
    78,95,88,178,87,14,317,402,
    318,324,308,291,375,321,405,314,
    17,84,181,91,146,61
] if i in FACE_MAP]

EYES = [FACE_MAP[i] for i in [
    362,382,381,380,374,373,390,249,
    263,466,388,387,386,385,384,398,
    33,7,163,144,145,153,154,155,
    133,173,157,158,159,160,161,246
] if i in FACE_MAP]

EYEBROWS = [FACE_MAP[i] for i in [
    336,296,334,293,300,276,283,282,295,285,
    70,63,105,66,107,55,65,52,53,46
] if i in FACE_MAP]


# ============================================================
# Drawing Utils
# ============================================================
def draw_line(im, joint1, joint2, c=(0, 0, 0), width=3):
    if joint1[0] < 0 or joint2[0] < 0:
        return
    center = (int((joint1[0] + joint2[0]) / 2), int((joint1[1] + joint2[1]) / 2))
    length = int(math.hypot(joint1[0] - joint2[0], joint1[1] - joint2[1]) / 2)
    angle = math.degrees(math.atan2(joint1[0] - joint2[0], joint1[1] - joint2[1]))
    cv2.ellipse(im, center, (width, length), -angle, 0, 360, c, -1)


def draw_face_connections(frame, joints):
    def to_points(index_list):
        return np.array([(int(joints[i][0]), int(joints[i][1]))
                         for i in index_list if joints[i][0] >= 0 and joints[i][1] >= 0],
                        np.int32)

    # Oval (thicker)
    oval_pts = to_points(FACE_OVAL)
    if len(oval_pts) > 1:
        cv2.polylines(frame, [oval_pts], isClosed=True, color=(128, 0, 255), thickness=2)

    # Outer lips (thicker)
    lips_pts = to_points(OUTER_LIPS)
    if len(lips_pts) > 1:
        cv2.polylines(frame, [lips_pts], isClosed=True, color=(128, 0, 255), thickness=2)

    # Inner lips (thicker)
    inner_pts = to_points(INNER_LIPS)
    if len(inner_pts) > 1:
        cv2.polylines(frame, [inner_pts], isClosed=True, color=(128, 0, 255), thickness=2)


# ============================================================
# Main 2D Drawing
# ============================================================
# ============================================================
# Draw 2D Skeleton Frame
# ============================================================
def draw_frame_2D(frame, joints, upward_shift=10, left_shift=0, global_center=None):
    """
    Draws a 2D skeleton on a given frame, centered consistently.
    - upward_shift: pixels to move skeleton slightly up
    - left_shift: pixels to move skeleton slightly left
    - global_center: optional (x,y) center to align all frames consistently
    """
    # ----- Scale skeleton -----
    scale = 250
    joints_scaled = joints * scale  # scale the skeleton

    # ----- Compute skeleton center -----
    if global_center is None:
        #  Use mean of all valid joints (ignores -1 or missing ones)
        valid_mask = (joints_scaled[:, 0] >= 0) & (joints_scaled[:, 1] >= 0)
        if valid_mask.any():
            skeleton_center = joints_scaled[valid_mask].mean(axis=0)
        else:
            skeleton_center = np.array([0, 0], dtype=np.float32)
    else:
        skeleton_center = global_center

    # ----- Compute frame center -----
    frame_center = np.array([frame.shape[1] // 2, frame.shape[0] // 2])

    # ----- Offset to center skeleton -----
    offset = frame_center - skeleton_center

    # ----- Apply optional shifts -----
    offset[1] -= upward_shift  # move up
    offset[0] -= left_shift    # move left

    # ----- Apply offset -----
    joints_centered = joints_scaled + offset

    # ----- Draw skeleton -----
    skeleton = getSkeletalModelStructure()  # Body + hands
    for (start, end, color_idx) in skeleton:
        if color_idx == 4:
            color = (0, 255, 0)  # left hand
        elif color_idx == 5:
            color = (255, 0, 0)  # right hand
        else:
            color = (0, 0, 0)    # body
        draw_line(frame, joints_centered[start], joints_centered[end], c=color, width=3)

    # Face dots (only eyes + eyebrows)
    for i in EYES + EYEBROWS:
        x, y = joints_centered[i]
        if x >= 0 and y >= 0:
            cv2.circle(frame, (int(x), int(y)), 2, (128, 0, 255), -1)

    # Head joint (big red dot)
    x, y = joints_centered[0]
    if x >= 0 and y >= 0:
        cv2.circle(frame, (int(x), int(y)), 5, (128, 0, 255), -1)

    # Face oval + lips
    draw_face_connections(frame, joints_centered)



# ============================================================
# Plot Video
# ============================================================
def plot_video(joints, file_path, video_name, config, references=None, skip_frames=1, sequence_ID=None):
    """
    Creates predicted or predicted_vs_groundtruth video depending on YAML config.
    Also saves skeleton-only frames under gans_train/<video_name>.
    """
    # ---- Canvas configuration ----
    CANVAS_W, CANVAS_H = 1920, 1080

    # ---- Compute global center for consistent skeleton alignment ----
    all_joints = np.array(joints)[:, :-1].reshape(-1, 3)[:, :2]  # all frames flattened
    global_min = all_joints.min(axis=0)
    global_max = all_joints.max(axis=0)
    global_center = (global_min + global_max) / 2

    FPS = 23.97 // skip_frames
    # Keep full video name (including dots)
    video_name = os.path.basename(sequence_ID)

  
    pred_frames_dir = os.path.join("pix2pix_GANs/data", video_name)
    os.makedirs(pred_frames_dir, exist_ok=True)

    gans_frames_dir = os.path.join("gans_train", video_name)
    os.makedirs(gans_frames_dir, exist_ok=True)

# ---- Save combined video ----
    video_file = os.path.join(file_path, f"{sequence_ID}.mp4")
    os.makedirs(os.path.dirname(video_file), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')


    # Decide mode from config
    only_predicted = config["plot"].get("predicted", False)
    predicted_vs_gt = config["plot"].get("predicted_vs_groundtruth", False)

    if only_predicted:
        frame_size = (CANVAS_W, CANVAS_H)
    elif predicted_vs_gt and references is not None:
        frame_size = (CANVAS_W * 2, CANVAS_H)
    else:
        print(f"No valid plotting mode set for {video_name}, skipping video.")
        return

    video = cv2.VideoWriter(video_file, fourcc, float(FPS), frame_size, True)

    total_frames = min(len(joints), len(references)) if references is not None else len(joints)

    frame_idx = 0
    for j in range(total_frames):
        frame_joints = joints[j]
        if PAD_TOKEN in frame_joints.astype(str).tolist():
            continue

        frame_idx += 1
        frame_joints = frame_joints[:-1]

        # ---- Predicted skeleton drawn on 1920x1080 ----
        pred_frame = np.ones((CANVAS_H, CANVAS_W, 3), np.uint8) * 255
        frame_joints_2d = np.reshape(frame_joints, (TOTAL_JOINTS, 3))[:, :2]
        draw_frame_2D(pred_frame, frame_joints_2d,
                      upward_shift=0, left_shift=0, global_center=global_center)
        pred_frame_cropped = pred_frame

        # ---- Save concatenated prediction frames (old behavior) ----
        blank_left = np.ones((CANVAS_H, CANVAS_W, 3), np.uint8) * 255
        pred_concat = np.concatenate((blank_left, pred_frame_cropped), axis=1)
        pred_frame_path = os.path.join(pred_frames_dir, f"frame{frame_idx:06d}.png")
        cv2.imwrite(pred_frame_path, pred_concat)

        # ---- NEW: Save skeleton-only frames for GAN training ----
        gans_frame_path = os.path.join(gans_frames_dir, f"frame{frame_idx:06d}.png")
        cv2.imwrite(gans_frame_path, pred_frame_cropped)

        # ---- Frame for video ----
        if only_predicted:
            frame = pred_frame_cropped.copy()

        elif predicted_vs_gt and references is not None:
            ref_joints = references[j][:-1]
            ref_frame = np.ones((CANVAS_H, CANVAS_W, 3), np.uint8) * 255
            ref_joints_2d = np.reshape(ref_joints, (TOTAL_JOINTS, 3))[:, :2]
            draw_frame_2D(ref_frame, ref_joints_2d,
                          upward_shift=0, left_shift=0, global_center=global_center)
            ref_frame_cropped = ref_frame

            frame = np.concatenate((pred_frame_cropped, ref_frame_cropped), axis=1)

            cv2.putText(frame, "Predicted", (40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
            cv2.putText(frame, "Ground Truth", (CANVAS_W + 40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 128, 0), 4)
            cv2.putText(frame, f"Sequence ID: {sequence_ID.split('/')[-1]}",
                        (200, CANVAS_H - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)

        video.write(frame)

    video.release()
    print(f" Video saved at {video_file}")
    print(f" Skeleton-only frames saved under {gans_frames_dir}")




import numpy as np
import torch

# convenience index sets
HAND_IDX = list(range(8, 29)) + list(range(29, 50))   # left + right
FACE_IDX = list(range(50, 178))                       # face subset

def expand_indices(joint_indices, dims=3):
    """Expand joint indices to cover x,y,z dimensions."""
    return [i * dims + d for i in joint_indices for d in range(dims)]


HAND_FEATS = expand_indices(HAND_IDX)
FACE_FEATS = expand_indices(FACE_IDX)


def alter_DTW_timing(pred_seq, ref_seq):
    # Define a cost function
    euclidean_norm = lambda x, y: np.sum(np.abs(x - y))

    # Cut the reference down to the max count value
    _, ref_max_idx = torch.max(ref_seq[:, -1], 0)
    if ref_max_idx == 0:
        ref_max_idx += 1
    ref_seq = ref_seq[:ref_max_idx,:].cpu().numpy()

    # Cut the hypothesis down to the max count value
    _, hyp_max_idx = torch.max(pred_seq[:, -1], 0)
    if hyp_max_idx == 0:
        hyp_max_idx += 1
    pred_seq = pred_seq[:hyp_max_idx,:].cpu().numpy()

    # separate feature subsets
    ref_full, pred_full = ref_seq[:, :-1], pred_seq[:, :-1]
    ref_hands, pred_hands = ref_full[:, HAND_FEATS], pred_full[:, HAND_FEATS]
    ref_face, pred_face   = ref_full[:, FACE_FEATS], pred_full[:, FACE_FEATS]

    # ---- Run DTW for each subset ----
    d_full, _, acc_full, path_full = dtw(ref_full, pred_full, dist=euclidean_norm)
    d_hands, _, acc_hands, _ = dtw(ref_hands, pred_hands, dist=euclidean_norm)
    d_face, _, acc_face, _   = dtw(ref_face, pred_face, dist=euclidean_norm)

    # Normalize costs
    d_full /= acc_full.shape[0]
    d_hands /= acc_hands.shape[0]
    d_face /= acc_face.shape[0]

    # ---- Align new sequence (using full skeleton path) ----
    new_pred_seq = np.zeros_like(ref_seq)
    j = 0
    skips = 0
    squeeze_frames = []
    for (i, pred_num) in enumerate(path_full[0]):
        if i == len(path_full[0]) - 1:
            break
        if path_full[1][i] == path_full[1][i + 1]:
            skips += 1
        if path_full[0][i] == path_full[0][i + 1]:
            squeeze_frames.append(pred_seq[i - skips])
            j += 1
        elif path_full[0][i] == path_full[0][i - 1]:
            new_pred_seq[pred_num] = avg_frames(squeeze_frames)
            squeeze_frames = []
        else:
            new_pred_seq[pred_num] = pred_seq[i - skips]

    # Return aligned prediction, reference, and all three DTW scores
    return new_pred_seq, ref_seq, {
        "full": d_full,
        "hands": d_hands,
        "face": d_face
    }


def avg_frames(frames):
    frames_sum = np.zeros_like(frames[0])
    for frame in frames:
        frames_sum += frame
    return frames_sum / len(frames)
