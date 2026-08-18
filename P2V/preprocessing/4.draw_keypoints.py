import json
import numpy as np
from tqdm import tqdm

import os
import math
import cv2
import numpy as np
from tqdm import tqdm

# ---------------- CONFIG ----------------
TOTAL_JOINTS = 178
POSE_VECTOR_LENGTH = TOTAL_JOINTS * 3
FRAME_WITH_COUNTER = POSE_VECTOR_LENGTH + 1
CANVAS_W, CANVAS_H = 1920, 1080   
SCALE_DRAW = 250  
FPS = 119.8       
# ----------------------------------------

# ============================================================
# Skeletal structure (body + hands)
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

    oval_pts = to_points(FACE_OVAL)
    if len(oval_pts) > 1:
        cv2.polylines(frame, [oval_pts], True, (128, 0, 255), 2)

    lips_pts = to_points(OUTER_LIPS)
    if len(lips_pts) > 1:
        cv2.polylines(frame, [lips_pts], True, (128, 0, 255), 2)

    inner_pts = to_points(INNER_LIPS)
    if len(inner_pts) > 1:
        cv2.polylines(frame, [inner_pts], True, (128, 0, 255), 2)


# ============================================================
# Draw 2D Skeleton Frame
# ============================================================
def draw_frame_2D(frame, joints, global_center=None):
    joints_scaled = joints * SCALE_DRAW

    valid_mask = (joints_scaled[:, 0] >= 0) & (joints_scaled[:, 1] >= 0)
    if global_center is None:
        skeleton_center = joints_scaled[valid_mask].mean(axis=0) if valid_mask.any() else np.array([0, 0])
    else:
        skeleton_center = global_center

    frame_center = np.array([frame.shape[1] // 2, frame.shape[0] // 2])
    offset = frame_center - skeleton_center
    joints_centered = joints_scaled + offset

    for (s, e, cidx) in getSkeletalModelStructure():
        if s >= len(joints_centered) or e >= len(joints_centered): continue
        color = (0, 255, 0) if cidx == 4 else (255, 0, 0) if cidx == 5 else (0, 0, 0)
        draw_line(frame, joints_centered[s], joints_centered[e], c=color, width=3)

    for i in EYES + EYEBROWS:
        if i < len(joints_centered):
            x, y = joints_centered[i]
            if x >= 0 and y >= 0:
                cv2.circle(frame, (int(x), int(y)), 2, (128, 0, 255), -1)

    x, y = joints_centered[0]
    if x >= 0 and y >= 0:
        cv2.circle(frame, (int(x), int(y)), 5, (128, 0, 255), -1)

    draw_face_connections(frame, joints_centered)


# ============================================================
# IO utils
# ============================================================
def read_files_list(files_path):
    with open(files_path, 'r', encoding='utf-8') as f:
        return [l.strip() for l in f if l.strip()]

def read_skels_file(skels_path):
    sequences = []
    with open(skels_path, 'r', encoding='utf-8') as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if not parts: continue
            vals = np.array([float(x) for x in parts], dtype=np.float32)
            if vals.size % FRAME_WITH_COUNTER != 0:
                print(f"[WARN] line {line_idx} malformed")
                sequences.append(None); continue
            T = vals.size // FRAME_WITH_COUNTER
            sequences.append(vals.reshape((T, FRAME_WITH_COUNTER)))
    return sequences


def plot_sequence_to_video(seq_frames, sequence_name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    video_file = os.path.join(out_dir, f"{sequence_name}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_file, fourcc, float(FPS), (CANVAS_W, CANVAS_H), True)

    all_pose_vals = seq_frames[:, :-1]
    all_joints_xy = all_pose_vals.reshape(-1, 3)[:, :2]
    global_center = (all_joints_xy.min(axis=0) + all_joints_xy.max(axis=0)) / 2.0

    for t in range(seq_frames.shape[0]):
        vec = seq_frames[t, :-1]
        joints_2d = vec.reshape((TOTAL_JOINTS, 3))[:, :2]
        frame = np.ones((CANVAS_H, CANVAS_W, 3), np.uint8) * 255
        draw_frame_2D(frame, joints_2d, global_center=global_center)
        writer.write(frame)

    writer.release()
    print(f"[INFO] Video saved: {video_file}")


# ============================================================
# MAIN
# ============================================================
def main():
    skels_path = "data/normalized/test.skels"
    files_path = "data/normalized/test.files"
    output_dir = "data/pose_videos"

    os.makedirs(output_dir, exist_ok=True)

    files_list = read_files_list(files_path)
    sequences = read_skels_file(skels_path)

    for seq_name, seq in tqdm(list(zip(files_list, sequences))):
        if seq is None:
            continue
        safe_name = seq_name.replace("/", "_")
        plot_sequence_to_video(seq, safe_name, output_dir)


if __name__ == "__main__":
    main()

