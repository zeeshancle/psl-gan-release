import os
import json
import numpy as np
import pandas as pd
import re
from tqdm import tqdm
import re
import spacy
# === CONFIG ===
DUMMY_Z = 0.0
SCALE = 240
BODY_JOINTS = 8
HAND_JOINTS = 21
FACE_JOINTS = 128
TOTAL_JOINTS = BODY_JOINTS + 2 * HAND_JOINTS + FACE_JOINTS  # 178
POSE_VECTOR_LENGTH = TOTAL_JOINTS * 3  # 534

# Selected MediaPipe face indices matching OpenPose-like layout
FACE_IDX = sorted(set([
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37,
    0, 267, 269, 270, 409, 415, 310, 311, 312, 13, 82, 81,
    42, 183, 78,
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
    336, 296, 334, 293, 300, 276, 283, 282, 295, 285,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46
]))



nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

stopwords = {
    "is", "am", "are", "the", "a", "an", "by", "of", "and", "in", "to", "that",
    "on", "you", "with", "it", "i", "this", "me", "my", "your", "for", "be", "was", "were"
}

def preprocess_to_gloss(sentence):
    sentence = sentence.lower()
    sentence = re.sub(r"[^\w\s]", "", sentence)
    doc = nlp(sentence)
    gloss_tokens = [
        token.lemma_.upper()
        for token in doc
        if token.text not in stopwords
    ]
    return " ".join(gloss_tokens)


def extract_534d_from_mediapipe(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    people = data.get("people", [])
    if not people:
        return None

    person = people[0]
    body = person.get("pose_keypoints_2d", [])
    lh = person.get("hand_left_keypoints_2d", [])
    rh = person.get("hand_right_keypoints_2d", [])
    face = person.get("face_keypoints_2d", [])

    def get_xy(arr, i):
        if i * 3 + 1 < len(arr):
            return arr[i * 3], arr[i * 3 + 1]
        else:
            return (0.0, 0.0)

    try:
        nose = get_xy(body, 0)
        l_shoulder = get_xy(body, 11)
        r_shoulder = get_xy(body, 12)
        l_elbow = get_xy(body, 13)
        r_elbow = get_xy(body, 14)
        l_wrist = get_xy(body, 15)
        r_wrist = get_xy(body, 16)
        neck = ((l_shoulder[0] + r_shoulder[0]) / 2, (l_shoulder[1] + r_shoulder[1]) / 2)

        joints_2d = [
            nose, neck,
            r_shoulder, r_elbow, r_wrist,
            l_shoulder, l_elbow, l_wrist
        ]

        for i in range(HAND_JOINTS):
            joints_2d.append(get_xy(lh, i))
        for i in range(HAND_JOINTS):
            joints_2d.append(get_xy(rh, i))
        for i in FACE_IDX:
            joints_2d.append(get_xy(face, i))

        assert len(joints_2d) == TOTAL_JOINTS

    except Exception as e:
        print(f" Error parsing {json_path}: {e}")
        return None

    # Normalize
    cx, cy = neck
    vec = []
    for x, y in joints_2d:
        norm_x = (x - cx) / SCALE
        norm_y = (y - cy) / SCALE
        vec.extend([norm_x, norm_y, DUMMY_Z])

    if len(vec) != POSE_VECTOR_LENGTH:
        print(f"Unexpected vector size: {len(vec)}")
        return None

    return vec

def process_video(video_folder):
    json_files = sorted([f for f in os.listdir(video_folder) if f.endswith(".json")])
    frames = []
    for idx, jf in enumerate(json_files):
        jp = os.path.join(video_folder, jf)
        vec = extract_534d_from_mediapipe(jp)
        if vec is None:
            continue
        frame = vec + [float(idx)]  # ✅ Append frame index as 535th value
        frames.append(frame)
    return frames if frames else None

def generate_pose_files(json_root, csv_path, set_name, output_dir="Data/tmp"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path, sep=",", usecols=["SENTENCE_NAME", "SENTENCE"])

    skel_lines, gloss_lines, file_lines = [], [], []

    print(f" Generating .skels/.gloss/.text for {set_name} using 535D vectors...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        folder_name = row["SENTENCE_NAME"]
        sentence = row["SENTENCE"]
        gloss = preprocess_to_gloss(sentence)

        video_path = os.path.join(json_root, folder_name)
        if not os.path.isdir(video_path):
            continue

        pose_frames = process_video(video_path)
        if not pose_frames:
            continue

        flat_sequence = np.array(pose_frames).flatten()
        if len(flat_sequence) % (POSE_VECTOR_LENGTH + 1) != 0:  # ✅ Adjusted for 535D
            print(f" Skipping {folder_name}: misaligned vector length {len(flat_sequence)}")
            continue

        skel_lines.append(" ".join(f"{v:.5f}" for v in flat_sequence))
        gloss_lines.append(gloss)
        file_lines.append(folder_name)

    with open(os.path.join(output_dir, f"{set_name}.skels"), "w") as f:
        f.write("\n".join(skel_lines) + "\n")
    with open(os.path.join(output_dir, f"{set_name}.gloss"), "w") as f:
        f.write("\n".join(gloss_lines) + "\n")
    with open(os.path.join(output_dir, f"{set_name}.files"), "w") as f:
        f.write("\n".join(file_lines) + "\n")

    print(f"✅ {set_name} files created: {len(skel_lines)} samples.")
