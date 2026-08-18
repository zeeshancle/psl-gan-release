# # create_phoenix_csv.py
#
import os
import pandas as pd

def create_phoenix_csv(csv_path, set_name, output_dir="Models/Base/csv"):
    df = pd.read_csv(csv_path, sep=",", usecols=["SENTENCE_NAME", "SENTENCE"])

    phoenix_rows = []
    for _, row in df.iterrows():
        folder_name = row["SENTENCE_NAME"]
        sentence = row["SENTENCE"]
        annotation = sentence.lower()
        phoenix_rows.append({
            "id": folder_name,
            "annotation": annotation,
            "translation": sentence
        })

    phoenix_df = pd.DataFrame(phoenix_rows)
    if phoenix_df.empty:
        raise ValueError(" No valid data to write in CSV.")

    phoenix_df["prefix"] = phoenix_df["id"].apply(lambda x: x.split("_")[0])
    unique_prefixes = phoenix_df["prefix"].unique()
    prefix_to_signer = {prefix: f"Signer{str(i + 1).zfill(2)}" for i, prefix in enumerate(unique_prefixes)}
    phoenix_df["signer"] = phoenix_df["prefix"].map(prefix_to_signer)
    phoenix_df.drop(columns=["prefix"], inplace=True)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{set_name}_phoenix2014t.csv")
    phoenix_df.to_csv(output_path, sep="|", index=False)

    print(f"✅ Phoenix-style CSV created at {output_path} with {len(phoenix_df)} entries.")


# create_phoenix_csv.py
#
# import os
# import pandas as pd
#
# def create_phoenix_csv(csv_path, set_name, output_dir="Models/Base/csv"):
#     # df = pd.read_csv(csv_path, sep="\t", usecols=["SENTENCE_NAME", "SENTENCE"])
#     df = pd.read_csv(csv_path)  # no sep, no usecols
#     print("------------------------------------" , df.columns.tolist())
#
#     df = pd.read_csv(csv_path, sep=",", usecols=["SENTENCE_NAME", "SENTENCE"])
#
#     phoenix_rows = []
#     for _, row in df.iterrows():
#         folder_name = row["SENTENCE_NAME"]
#         sentence = row["SENTENCE"]
#         annotation = sentence.lower()
#         phoenix_rows.append({
#             "id": folder_name,
#             "annotation": annotation,
#             "translation": sentence
#         })
#
#     phoenix_df = pd.DataFrame(phoenix_rows)
#     if phoenix_df.empty:
#         raise ValueError("No valid data to write in CSV.")
#
#     # 🔹 Force all signer values to "Signer01"
#     phoenix_df["signer"] = "Signer01"
#
#     os.makedirs(output_dir, exist_ok=True)
#     output_path = os.path.join(output_dir, f"{set_name}_phoenix2014t.csv")
#     phoenix_df.to_csv(output_path, sep="|", index=False)
#
#     print(f"Phoenix-style CSV created at {output_path} with {len(phoenix_df)} entries (all Signer01).")
