import os
import random
import shutil
from sklearn.model_selection import train_test_split

# Base directory containing the preprocessed data
source_dir = "../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/WM"

# Target directories for the split
output_dir = "../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/participantSplit"
train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "validation")
test_dir = os.path.join(output_dir, "test")

# Ensure the target folders exist
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Collect all participant folders
participants = [participant for participant in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, participant))]

# Randomly shuffle participants
random.shuffle(participants)

# Split participants
train_participants, temp_participants = train_test_split(participants, test_size=0.3, random_state=42)  # temp contains 30% of data
val_participants, test_participants = train_test_split(temp_participants, test_size=0.5, random_state=42)  # 50:50 to get equal sizes

# Helper to copy entire participant folders into the destination directory
def copy_participant_folders(participant_list, dest_dir):
    for participant in participant_list:
        src_path = os.path.join(source_dir, participant)
        dest_path = os.path.join(dest_dir, participant)
        shutil.copytree(src_path, dest_path)  # Copy entire folder

# Copy participant folders into the respective split folders
copy_participant_folders(train_participants, train_dir)
copy_participant_folders(val_participants, val_dir)
copy_participant_folders(test_participants, test_dir)

print(
    f" Fertig! {len(train_participants)} Paare im Train-Ordner, {len(val_participants)} im Validation-Ordner, {len(test_participants)} im Test-Ordner.")
