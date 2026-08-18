import time
import os
import cv2
import json
import mediapipe as mp
from tqdm import tqdm

# === MediaPipe setup ===
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(static_image_mode=False)

# === Keypoint extraction functions ===
def extract_pose_kps(pose_landmarks, width, height):
    if not pose_landmarks:
        return []
    return [coord for lm in pose_landmarks.landmark for coord in (lm.x * width, lm.y * height, 0.0)]

def extract_hand_kps(hand_landmarks, width, height):
    if not hand_landmarks:
        return []
    return [coord for lm in hand_landmarks.landmark for coord in (lm.x * width, lm.y * height, 0.0)]

def extract_face_kps(face_landmarks, width, height):
    if not face_landmarks:
        return []
    return [coord for lm in face_landmarks.landmark for coord in (lm.x * width, lm.y * height, 0.0)]

def run_mediapipe_extraction(video_folder, output_root, set_name="train", log_time_flag=False):
    """
    Extracts MediaPipe keypoints from videos.
    Skips videos that already have complete JSON frame sets.
    """
    # Note start time only for now - the log directory is created lazily below,
    # inside output_root, only once we know there's actually something to process.
    start_time_struct = time.localtime()
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S", start_time_struct)
    start_timestamp = time.time()

    video_paths = [f for f in os.listdir(video_folder) if f.lower().endswith((".mp4", ".avi", ".mov"))]

    if not video_paths:
        # Do NOT create output_root (or anything under it) here: __main__.py's
        # postprocessing step treats os.path.exists(output_root) as "this split has
        # JSONs ready", and would run generate_pose_files()/create_phoenix_csv()
        # against an empty folder, silently overwriting any existing
        # Data/tmp/*.skels with empty output. So an empty raw split is a true no-op.
        print(f" No videos found in: {video_folder}, skipping (not creating {output_root})")
        return

    os.makedirs(output_root, exist_ok=True)
    time_log_path = None
    if log_time_flag:
        log_dir = os.path.join(output_root, "keypoint_extraction_logs")
        os.makedirs(log_dir, exist_ok=True)
        time_log_path = os.path.join(log_dir, f"{set_name}_keypoint_extraction_time.txt")

    for video_file in tqdm(video_paths, desc=f"[{set_name.upper()}] MediaPipe Processing"):
        video_path = os.path.join(video_folder, video_file)
        video_name = os.path.splitext(video_file)[0]
        output_dir = os.path.join(output_root, video_name)

        # Get total number of frames in the video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # ✅ Skip video if JSONs are already complete
        if os.path.exists(output_dir):
            json_files = [f for f in os.listdir(output_dir) if f.endswith(".json")]
            if len(json_files) >= total_frames:
                print(f"Skipping {video_name} (already processed with {len(json_files)} frames)")
                continue
            else:
                print(f" Incomplete JSONs for {video_name} — reprocessing...")

        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_idx = 0
        saved_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image_rgb)

            pose_kps = extract_pose_kps(results.pose_landmarks, frame_width, frame_height)
            hand_l_kps = extract_hand_kps(results.left_hand_landmarks, frame_width, frame_height)
            hand_r_kps = extract_hand_kps(results.right_hand_landmarks, frame_width, frame_height)
            face_kps = extract_face_kps(results.face_landmarks, frame_width, frame_height)

            if not (pose_kps or hand_l_kps or hand_r_kps or face_kps):
                frame_idx += 1
                continue

            out_dict = {
                "version": 1.3,
                "people": [{
                    "person_id": [-1],
                    "pose_keypoints_2d": pose_kps,
                    "hand_left_keypoints_2d": hand_l_kps,
                    "hand_right_keypoints_2d": hand_r_kps,
                    "face_keypoints_2d": face_kps,
                    "pose_keypoints_3d": [],
                    "face_keypoints_3d": [],
                    "hand_left_keypoints_3d": [],
                    "hand_right_keypoints_3d": []
                }]
            }

            json_filename = f"{frame_idx:012d}_keypoints.json"
            json_path = os.path.join(output_dir, json_filename)
            with open(json_path, "w") as f:
                json.dump(out_dict, f)

            frame_idx += 1
            saved_frames += 1

        cap.release()
        print(f" {video_name}: {saved_frames} JSONs saved to {output_dir}")

    print(f" All [{set_name}] videos processed and saved in: {output_root}")

    # Write timing log
    if log_time_flag:
        end_time_struct = time.localtime()
        end_time_str = time.strftime("%Y-%m-%d %H:%M:%S", end_time_struct)
        end_timestamp = time.time()
        total_seconds = end_timestamp - start_timestamp
        total_h = int(total_seconds // 3600)
        total_m = int((total_seconds % 3600) // 60)
        total_s = int(total_seconds % 60)
        total_time_str = f"{total_h:02d}:{total_m:02d}:{total_s:02d}"

        with open(time_log_path, "w") as f:
            f.write(f"Keypoint Extraction Start Time: {start_time_str}\n")
            f.write(f"Keypoint Extraction End Time:   {end_time_str}\n")
            f.write(f"Total Extraction Time: {total_time_str}\n")

        print(f"Extraction time log saved to {time_log_path}")
