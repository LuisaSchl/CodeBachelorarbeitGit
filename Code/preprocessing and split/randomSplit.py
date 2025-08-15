import os
import random
import shutil
import re
from sklearn.model_selection import train_test_split

# Base directory containing the preprocessed data
source_dir = "../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/WM"

# Target directories for the split
output_dir = "../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/randomSplit"
train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "validation")
test_dir = os.path.join(output_dir, "test")

# Ensure target folders exist
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Regular expression to detect file pairs (extract patient ID and run number)
pair_pattern = re.compile(r"(?P<patient>\d+)_run(?P<num>\d+)\.nii")

# List collecting all runs as separate items (with paired .nii and matching .csv if present)
run_files = []

# Iterate over all participant folders
for participant in os.listdir(source_dir):
    participant_path = os.path.join(source_dir, participant)

    if os.path.isdir(participant_path):  # Ensure it is a directory
        for file in os.listdir(participant_path):
            match = pair_pattern.match(file)
            if match:
                patient_id = match.group("patient")
                run_num = match.group("num")

                pair = []

                nii_file = os.path.join(participant_path, file)
                pair.append(nii_file)

                csv_file = f"{patient_id}_events{run_num}.csv"
                csv_path = os.path.join(participant_path, csv_file)
                if os.path.exists(csv_path):
                    pair.append(csv_path)

                run_files.append(pair)

# Shuffle runs randomly
random.shuffle(run_files)

# Split the data
train_runs, temp_runs = train_test_split(run_files, test_size=0.3, random_state=42)  # temp contains 30% of data
val_runs, test_runs = train_test_split(temp_runs, test_size=0.5, random_state=42)    # 50:50 to get equal sizes

# Helper to copy files into a destination folder
def copy_files(pairs_list, dest_dir):
    for pair in pairs_list:
        for file_path in pair:
            filename = os.path.basename(file_path)
            dest_path = os.path.join(dest_dir, filename)
            shutil.copy2(file_path, dest_path)

# Copy files into the respective folders
copy_files(train_runs, train_dir)
copy_files(val_runs, val_dir)
copy_files(test_runs, test_dir)

print(
    f" Fertig! {len(train_runs)} Paare im Train-Ordner, {len(val_runs)} im Validation-Ordner, {len(test_runs)} im Test-Ordner.")
