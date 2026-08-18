
import cv2
import os
import json
import mediapipe as mp
from datetime import datetime

# Folders
video_folder = "data/videos"
output_root = "data/keypoints"
log_file = "data/keypoints/mediapipe_extraction_log.txt"

# Mediapipe initialization
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(static_image_mode=False)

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

# Start timing
start_time = datetime.now()
print(f"MediaPipe Extraction Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

video_paths = [f for f in os.listdir(video_folder) if f.endswith((".mp4", ".avi", ".mov"))]
if not video_paths:
    print(f"No videos found in {video_folder}")
else:
    for video_file in video_paths:
        video_path = os.path.join(video_folder, video_file)
        video_name = os.path.splitext(video_file)[0]
        output_dir = os.path.join(output_root, video_name)

        # Get total number of frames
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Skip if already processed
        if os.path.exists(output_dir):
            json_files = [f for f in os.listdir(output_dir) if f.endswith(".json")]
            if len(json_files) >= total_frames:
                print(f" Skipping {video_name} (already processed with {len(json_files)} frames)")
                continue
            else:
                print(f"Incomplete JSONs for {video_name} — reprocessing...")

        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f" Processing {video_name} ({total_frames} frames, {frame_width}x{frame_height})")

        frame_idx = 0
        written_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"✅ Done reading {video_name} at frame {frame_idx}")
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image_rgb)

            pose_kps = extract_pose_kps(results.pose_landmarks, frame_width, frame_height)
            hand_l_kps = extract_hand_kps(results.left_hand_landmarks, frame_width, frame_height)
            hand_r_kps = extract_hand_kps(results.right_hand_landmarks, frame_width, frame_height)
            face_kps = extract_face_kps(results.face_landmarks, frame_width, frame_height)

            if not pose_kps and not hand_l_kps and not hand_r_kps and not face_kps:
                print(f"⚠ No keypoints in frame {frame_idx} of {video_name}")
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

            json_name = f"{frame_idx:012d}_keypoints.json"
            json_path = os.path.join(output_dir, json_name)
            with open(json_path, "w") as f:
                json.dump(out_dict, f)

            frame_idx += 1
            written_frames += 1

        cap.release()
        print(f" {video_name} → {written_frames} keypoint JSON files saved.")

# End timing
end_time = datetime.now()
total_time = end_time - start_time

# Format times
start_str = start_time.strftime('%Y-%m-%d %H:%M:%S')
end_str = end_time.strftime('%Y-%m-%d %H:%M:%S')
total_str = str(total_time).split('.')[0]

# Print results
print(f"\nExtraction Start Time: {start_str}")
print(f"Extraction End Time:   {end_str}")
print(f"Total Extraction Time: {total_str}")

# Save to log file
with open(log_file, "w") as log:
    log.write(f"Extraction Start Time: {start_str}\n")
    log.write(f"Extraction End Time:   {end_str}\n")
    log.write(f"Total Extraction Time: {total_str}\n")

print(f" Log saved to {log_file}")
