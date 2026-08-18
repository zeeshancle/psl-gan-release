# classify_results.py
import os
import shutil
import pandas as pd

def classify_videos(config, txt_file=None):
    model_dir = config.get("training", {}).get("model_dir", "Models/Base")
    if txt_file is None:
        txt_file = os.path.join(model_dir, "test_videos", "test_dtw.txt")

    # Load bins from config
    best_range = config.get("classification", {}).get("best_range", [0, 5])
    avg_range = config.get("classification", {}).get("average_range", [5, 15])
    worst_range = config.get("classification", {}).get("worst_range", [15, 100])

    # Output folders
    base_dir = os.path.join(model_dir, "classified_results")
    out_dirs = {
        "best": os.path.join(base_dir, "best"),
        "average": os.path.join(base_dir, "average"),
        "worst": os.path.join(base_dir, "worst"),
    }
    for folder in out_dirs.values():
        os.makedirs(folder, exist_ok=True)

    # Read txt file, skip first line
    with open(txt_file, "r") as f:
        lines = [l for l in f.readlines()[1:] if l.strip()]

    data = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 4:
            print(f"[SKIPPED] Unexpected format in line: {line.strip()}")
            continue

        video, dtw_full, dtw_hands, face_dtw = parts
        data.append([video, float(dtw_full), float(dtw_hands), float(face_dtw)])

    df = pd.DataFrame(data, columns=["video", "dtw_full", "dtw_hands", "face_dtw"])

    # Classify each video
    for _, row in df.iterrows():
        score = row["dtw_full"]

        video_name = row["video"] + ".mp4"  # Assuming videos are mp4
        src_path = os.path.join(model_dir, "test_videos", video_name)

        if best_range[0] <= score < best_range[1]:
            dst_folder = out_dirs["best"]
        elif avg_range[0] <= score < avg_range[1]:
            dst_folder = out_dirs["average"]
        elif worst_range[0] <= score <= worst_range[1]:
            dst_folder = out_dirs["worst"]

        else:
            continue  # Outside defined ranges

        if os.path.exists(src_path):
            shutil.copy(src_path, os.path.join(dst_folder, video_name))
            print(f"Copied {video_name} → {dst_folder}")
        else:
            print(f"[WARNING] Video not found: {src_path}")

    print(f"\nClassification complete. Results in {base_dir}")
