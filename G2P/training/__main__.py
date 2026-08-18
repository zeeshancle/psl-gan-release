# coding: utf-8
import argparse
import os
import sys

# preprocess_rawdata.py / generate_pose_files.py / build_text_src_vocab.py live in
# ../preprocessing/, classify_results.py / create_phoenix_csv.py in ../inference/ -
# they're CLE's own glue code around the upstream Sign-IDD model files that live
# here in training/, split out for organization but still imported directly (no
# packaging) so `python __main__.py train|test ...` keeps working unchanged.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "preprocessing"))
sys.path.insert(0, os.path.join(_here, "..", "inference"))

from classify_results import classify_videos

ap = argparse.ArgumentParser("Sign-IDD: Iconicity Disentangled Diffusion for Sign Language Production")

ap.add_argument("mode", choices=["train", "test"], help="train a model or test")
ap.add_argument("config_path", default="./Configs/Sign-IDD.yaml", type=str, help="path to YAML config file")
ap.add_argument("--ckpt", type=str, help="path to model checkpoint")
ap.add_argument("--gpu_id", type=str, default="01", help="gpu to run your job on")

args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
import yaml

import time
from datetime import datetime
from training import train, test
from preprocess_rawdata import run_mediapipe_extraction
from generate_pose_files import generate_pose_files
from create_phoenix_csv import create_phoenix_csv
from build_text_src_vocab import build_text_vocab

#from pix2pix_GANs.test import main_1 as run_gan


def run_preprocessing(config):
    """Run preprocessing only when training and rawdata/json flags are set."""
    write_keypoint_time_log = config.get("preprocessing", {}).get("write_keypoint_time_log", False)
    rawdata_flag = config["data"].get("rawdata", False)
    jsons_flag = config["data"].get("jsons", False)

    if rawdata_flag:
        print("  rawdata=true → Starting from raw videos using MediaPipe...")

        raw_json_pairs = {
            "raw_train": ("json/training_json", "train"),
            "raw_test": ("json/testing_json", "test"),
            "raw_dev":  ("json/dev_json", "dev"),
        }

        for raw_folder, (output_json_folder, set_name) in raw_json_pairs.items():
            if os.path.exists(raw_folder):
                print(f" [INFO] Processing {raw_folder} → {output_json_folder}")
                run_mediapipe_extraction(
                    video_folder=raw_folder,
                    output_root=output_json_folder,
                    set_name=set_name,
                    log_time_flag=write_keypoint_time_log
                )
                print(f" Done: {raw_folder} → {output_json_folder}")
            else:
                print(f" Skipped: {raw_folder} not found")

    elif jsons_flag:
        print("  jsons=true → Skipping MediaPipe, starting from JSONs...")

    if rawdata_flag or jsons_flag:
        print("  Starting postprocessing from JSONs...")

        postprocess_map = {
            "train": ("json/training_json", "how2sign_realigned_train.csv"),
            "test":  ("json/testing_json", "how2sign_realigned_test.csv"),
            "dev":   ("json/dev_json",     "how2sign_realigned_val.csv")
        }

        model_dir = config.get("training", {}).get("model_dir", "Models/Base")
        for set_name, (json_root, csv_file) in postprocess_map.items():
            if os.path.exists(json_root) and os.path.exists(csv_file):
                generate_pose_files(json_root, csv_file, set_name)
                create_phoenix_csv(csv_file, set_name, output_dir=os.path.join(model_dir, "csv"))

                # === Build vocab only from training set
                if set_name == "train":
                    print("  Building text source vocabulary...")
                    build_text_vocab(csv_path=csv_file, output_path="Configs/src_vocab.txt")
            else:
                print(f" Skipping {set_name} → Missing {json_root} or {csv_file}")

def ensure_phoenix_csvs(config):
    """Make sure Models/<run>/csv/{split}_phoenix2014t.csv exist for dev/test.

    training.py's save_skels() (called from test mode) reads these unconditionally,
    but they were previously only ever written as a side effect of TRAIN mode's
    rawdata/jsons preprocessing step. If training was run against an already-
    preprocessed Data/tmp (rawdata=false, jsons=false - the normal case once you're
    not re-running MediaPipe every time), those CSVs never got created and test mode
    would crash on the very first split. create_phoenix_csv() only needs the source
    sentence CSV (not JSON keypoints), so it's safe and cheap to backfill here.
    """
    model_dir = config.get("training", {}).get("model_dir")
    csv_map = {
        "dev":  "how2sign_realigned_val.csv",
        "test": "how2sign_realigned_test.csv",
    }
    for set_name, csv_file in csv_map.items():
        out_path = os.path.join(model_dir, "csv", f"{set_name}_phoenix2014t.csv")
        if os.path.exists(out_path):
            continue
        if os.path.exists(csv_file):
            print(f" [INFO] {out_path} missing, generating it from {csv_file}...")
            create_phoenix_csv(csv_file, set_name, output_dir=os.path.join(model_dir, "csv"))
        else:
            print(f" [WARNING] Can't generate {out_path}: {csv_file} not found. "
                  f"test mode's save_skels() will fail for the '{set_name}' split.")


def main():




    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    # === Only run preprocessing in TRAIN mode ===
    if args.mode == "train":
        run_preprocessing(config)
        train(cfg_file=args.config_path, ckpt=args.ckpt)

    elif args.mode == "test":
        model_dir = config.get("training", {}).get("model_dir")
        os.makedirs(model_dir, exist_ok=True)
        ensure_phoenix_csvs(config)

        log_file = os.path.join(model_dir, "test_time_log.txt")
        start_time = datetime.now()
        with open(log_file, "w") as f:
            f.write(f"Testing Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

        test(cfg_file=args.config_path, ckpt=args.ckpt)
        classify_videos(config)
        
        end_time = datetime.now()
        total_time = end_time - start_time
        with open(log_file, "a") as f:
            f.write(f"Testing End Time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Testing Time: {str(total_time)}\n")

        print(f" Testing time log saved at: {log_file}")


if __name__ == "__main__":
    main()

