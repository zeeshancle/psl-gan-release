import os
import cv2

raw_dir = "data/frames/"
skeleton_dir = "data/poses/"
output_dir = "data/merged"

for root, dirs, files in os.walk(raw_dir):
    
    # Get relative path (to mirror structure)
    rel_path = os.path.relpath(root, raw_dir)
    
    # Corresponding skeleton and output subdirectories
    skeleton_subdir = os.path.join(skeleton_dir, rel_path)
    output_subdir = os.path.join(output_dir, rel_path)

    # Create output subdirectory
    os.makedirs(output_subdir, exist_ok=True)

    for file_name in files:
        raw_path = os.path.join(root, file_name)
        skeleton_path = os.path.join(skeleton_subdir, file_name)
        output_path = os.path.join(output_subdir, file_name)

        # Skip if skeleton image doesn't exist
        if not os.path.exists(skeleton_path):
            continue

        raw_img = cv2.imread(raw_path)
        skeleton_img = cv2.imread(skeleton_path)

        if raw_img is None or skeleton_img is None:
            continue

        # Resize if needed
        if raw_img.shape != skeleton_img.shape:
            skeleton_img = cv2.resize(
                skeleton_img,
                (raw_img.shape[1], raw_img.shape[0])
            )

        # Merge side-by-side
        merged_img = cv2.hconcat([raw_img, skeleton_img])

        cv2.imwrite(output_path, merged_img)
