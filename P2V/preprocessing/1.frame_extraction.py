import cv2
import os

def extract_frames_from_skeleton_videos(video_folder, output_root):
    os.makedirs(output_root, exist_ok=True)

    video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".flv")

    video_files = [
        f for f in os.listdir(video_folder)
        if f.lower().endswith(video_extensions)
    ]

    total_videos = len(video_files)

    for count, video_file in enumerate(video_files, start=1):
        print(f"{count}/{total_videos} Working on {video_file} ...")

        video_path = os.path.join(video_folder, video_file)
        video_name = os.path.splitext(video_file)[0]

        # Output folder per video
        output_dir = os.path.join(output_root, video_name)
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"❌ Failed to open {video_file}")
            continue

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_name = f"{video_name}_frame{frame_idx:06d}.png"
            frame_path = os.path.join(output_dir, frame_name)

            cv2.imwrite(frame_path, frame)
            frame_idx += 1

        cap.release()
        print(f"✅ {video_file}: {frame_idx} frames extracted")

    print("🎉 Frame extraction completed.")


if __name__ == "__main__":
    # This script is reused for two different steps of the pipeline (see README):
    #   Step 1: extract raw human frames from the source videos
    #   Step 5: extract pose/skeleton frames from the rendered skeleton videos (step 4 output)
    # Uncomment the pair you need for the step you're running.

    # --- Step 5: skeleton videos -> individual pose frames ---
    video_folder = "data/pose_videos"
    output_root = "data/poses"

    # --- Step 1: source videos -> individual raw frames ---
    # video_folder = "data/videos"
    # output_root = "data/frames"

    extract_frames_from_skeleton_videos(video_folder, output_root)

