import os
import torch
import nibabel as nib
import pandas as pd
from torch.utils.data import Dataset, random_split
import numpy as np

"""
    run1 and run2 list the task order for the two phase-encoding directions (LR and RL) in the HCP study.
    Within each list, all 2-back blocks appear first, followed by all 0-back blocks,
    because they are arranged in this order in the events file.
    task contains all task names.
"""

run1 = ['Body', 'Tools', 'Face', 'Place', 'Face', 'Body', 'Place', 'Tools']
run2 = ['Tools', 'Face', 'Body', 'Place', 'Body', 'Tools', 'Face', 'Place']
task = ['Face', 'Body', 'Tools', 'Place']

def split_train_val(dataset, val_size=0.1, random_state=42):
    """
    Split a dataset into training and validation subsets.

    Parameters:
        - dataset: Dataset to be split
        - val_size: Fraction of validation data (between 0 and 1)
        - random_state: Seed for reproducible splits

    Returns:
        - train_dataset: Training subset
        - val_dataset: Validation subset
    """

    # Set seed for reproducibility
    torch.manual_seed(random_state)

    # Total size of the dataset
    dataset_size = len(dataset)

    # Compute validation size
    val_len = int(val_size * dataset_size)
    train_len = dataset_size - val_len

    print("Split function")

    # Perform the split
    train_dataset, val_dataset = random_split(dataset, [train_len, val_len])

    return train_dataset, val_dataset


def load_events_for_3d(participants, path, tasks):
    """
        Load event data for all available runs and create labels for trials
        whose corresponding task is included in the provided `tasks` list.

        Args:
            participants (list): List of participant IDs.
            path (str): Path to the event files.
            tasks (list): List of tasks for which to create labels.

        Returns:
            labels (list): List of labels (0 for 2-Back, 1 for 0-Back).
                           In 'train' or 'val' mode, 6 labels per task are generated,
                           in 'test' mode only 2.
    """
    labels = []
    participants.sort()

    for idx, participant in enumerate(participants):
        for num in range(1, 3):
            file_path = f"{path}/{participant}/{participant}_events{num}.csv"

            if os.path.exists(file_path):
                pass
            else:
                continue

            events_file = pd.read_csv(file_path)
            for row in range(events_file.shape[0]):
                trial_type = events_file["trial_type"][row]
                task_type = events_file["task_type"][row].rstrip("12")

                if task_type in tasks:   # Only consider rows whose task_type is in `tasks`
                    if "2Back" in trial_type:
                        labels.append(0)
                    elif "0Back" in trial_type:
                        labels.append(1)
                    else:
                        raise ValueError("Trial type must be either '2Back' or '0Back'")
    return labels

def load_nii_for_3d(participants, path, tasks):
    """
        Load NIfTI files (.nii) for all available runs and append the corresponding 3D beta maps to `data`.
        Optionally, a normalization to [0, 1] or [-1, 1] can be performed.
        Only beta maps whose associated task is contained in the `tasks` list are loaded.
        Selection is based on the task order in `run1` or `run2`.

        Args:
            participants (list): List of participant IDs.
            path (str): Path to the NIfTI files.
            tasks (list): List of desired tasks.

        Returns:
            data (list): List of 3D beta maps. Each file contributes 8 beta maps.
                         In 'train' or 'val' mode, 6 beta maps per task are produced,
                         in 'test' mode only 2.
    """

    data = []
    participants.sort()

    for idx, participant in enumerate(participants):
        for num in range(1,3):
            file_path = f"{path}/{participant}/{participant}_run{num}.nii"

            if os.path.exists(file_path):
                pass
            else:
                continue

            nii_file = nib.load(file_path)
            data_nii = nii_file.get_fdata()

            # Choose the correct run list based on run number
            run_tasks = run1 if num == 1 else run2

            # Keep only blocks whose task is in `tasks`
            for block, task_name in enumerate(run_tasks):
                if task_name in tasks:
                    if block >= data_nii.shape[3]:
                        raise IndexError(
                            f"Block {block} ist außerhalb der Grenzen für {file_path} mit {data_nii.shape[3]} Blöcken.")
                    data_block = data_nii[:, :, :, block]
                    data_min = np.min(data_block)
                    data_max = np.max(data_block)
                    # nromalisierung fuer Wertebereich [0,1]
                    # data_normalized = (data_block - data_min) / (data_max - data_min)
                    # Normalisierung fuer den Wertbereich [-1,1]
                    data_normalized = 2 * (data_block - data_min) / (data_max - data_min) - 1
                    data.append(data_normalized)
    return data

class WorkingMemoryDataset(Dataset):
    """
        Dataset class for 3/1 task-based datasets.
        Inherits from torch.utils.data.Dataset.

        Attributes:
            mode (str): 'train', 'validation', or 'test'
            path (str): Base path to the data
            mean (float): Mean for standardization
            std (float): Standard deviation for standardization
            testtask (str): Task used for testing
    """

    def __init__(self, mode='train', path='../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing', mean=0, std=1, testtask='Face'):
        """
            Initialize the dataset with the given parameters.
            In 'train' or 'val' mode, all tasks except the test task are added to `tasks`.
            In 'test' mode, `tasks` contains only the test task.

            Then load the corresponding beta maps according to `tasks` and standardize them,
            and create the corresponding labels.
        """

        self.mode = mode
        self.data = []
        self.labels = []
        self.mean = mean
        self.std = std
        self.testtask = testtask
        self.tasks = []

        participants = [participant for participant in os.listdir(path)]

        if mode in ['train', 'validation']:
            print('train')
            self.tasks = [t for t in task if t != testtask]
        else:
            self.tasks = [testtask]

        data = load_nii_for_3d(participants, path, tasks=self.tasks)
        self.data = (np.array(data) - self.mean) / self.std
        self.labels = load_events_for_3d(participants, path, tasks=self.tasks)


    def __len__(self):
        """
            Return the length of the dataset based on the number of beta maps.
            Also verify that data and labels have the same length.
        """
        if len(self.data) == len(self.labels):
            return len(self.data)
        else:
            raise ValueError("Lengths of beta_maps and labels do not match.")

    def __getitem__(self, idx):
        """
            Return a data pair (beta map, label) at position idx.

            Args:
                idx: Index of the desired data pair

            Returns:
                tuple: (beta map data, label)
        """
        return self.data[idx], self.labels[idx]
