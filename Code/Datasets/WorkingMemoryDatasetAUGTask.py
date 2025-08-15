import os
import torch
import copy
import nibabel as nib
import pandas as pd
from torch.utils.data import Dataset, random_split
import numpy as np
from monai.transforms import Compose, RandAffine, RandGaussianNoise

"""
    run1 and run2 specify the task order in the HCP study for the two phase-encoding
    directions (LR and RL). Within each list, all 2-back blocks appear first, followed by
    all 0-back blocks, because this is the order found in the events file.
    task is a list of all task names.
"""

run1 = ['Body', 'Tools', 'Face', 'Place', 'Face', 'Body', 'Place', 'Tools']
run2 = ['Tools', 'Face', 'Body', 'Place', 'Body', 'Tools', 'Face', 'Place']
task = ['Face', 'Body', 'Tools', 'Place']

def split_train_val(dataset, val_size=0.1, random_state=42):
    """
    Split a dataset into training and validation sets.

    Parameters:
        - dataset: Dataset to be split
        - val_size: Fraction of validation data (between 0 and 1)
        - random_state: RNG seed for reproducible splits

    Returns:
        - train_dataset: Training subset
        - val_dataset: Validation subset
    """

    # Set seed for reproducibility
    torch.manual_seed(random_state)

    # Create two full copies of the dataset.
    # random_split only creates subsets pointing to the same dataset object.
    # Without deepcopy, changing the mode (e.g., set_mode("train"))
    # would affect the other subset as well.
    # With separate copies, the training set can be loaded in 'train' mode
    # with data augmentation, while the validation set stays in 'val' mode
    # without augmentation.
    dataset_train = copy.deepcopy(dataset)  # separate clone for training
    dataset_val   = copy.deepcopy(dataset)  # separate clone for validation

    # Total dataset size
    dataset_size = len(dataset)

    # Compute number of validation samples
    val_len = int(val_size * dataset_size)
    train_len = dataset_size - val_len

    print("Split function")

    # Create split (same seed ensures consistent indices)
    train_subset, _ = random_split(dataset_train, [train_len, val_len])
    _, val_subset = random_split(dataset_val, [train_len, val_len])

    # Set mode independently for both
    train_subset.dataset.set_mode("train")
    val_subset.dataset.set_mode("val")

    return train_subset, val_subset

def load_events_for_3d(participants, path, tasks):
    """
        Load event data for all available runs and create labels for trials
        whose associated task is included in the provided `tasks` list.

        Args:
            participants (list): List of participant IDs.
            path (str): Path to the event files.
            tasks (list): List of tasks for which labels should be created.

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
                print(participant, num, 'csv')
                pass
            else:
                continue

            events_file = pd.read_csv(file_path)
            for row in range(events_file.shape[0]):
                trial_type = events_file["trial_type"][row]
                task_type = events_file["task_type"][row].rstrip("12")

                if task_type in tasks:  # Only consider rows whose task_type is in `tasks`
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
                print(participant, num, 'nii')
                pass
            else:
                continue

            nii_file = nib.load(file_path)
            data_nii = nii_file.get_fdata()

            # Choose the correct run list based on run number
            run_tasks = run1 if num == 1 else run2

            # Keep the blocks whose task is in `tasks`
            for block, task_name in enumerate(run_tasks):
                if task_name in tasks:  # Only consider relevant tasks
                    if block >= data_nii.shape[3]:
                        raise IndexError(
                            f"Block {block} ist außerhalb der Grenzen für {file_path} mit {data_nii.shape[3]} Blöcken.")
                    data.append(data_nii[:, :, :, block])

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

    def __init__(self, mode = "train", path='../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing', mean=0, std=1, testtask='Face'):
        """
            Initialize the dataset with the given parameters.
            In 'train' or 'val' mode, all tasks except the test task are added to `tasks`.
            In 'test' mode, `tasks` contains only the test task.
            In 'train' mode, augmentation transforms are also loaded.

            Then load the corresponding beta maps according to `tasks`
            and standardize them, and create the corresponding labels.
        """

        self.mode = mode
        self.data = []
        self.labels = []
        self.mean = mean
        self.std = std
        self.testtask = testtask
        self.tasks = []

        participants = [participant for participant in os.listdir(path)]

        if self.mode in ['train', 'validation']:
            self.tasks = [t for t in task if t != testtask]
        else:
            self.tasks = [testtask]

        #Augemntation
        if self.mode == 'train':
            self.geo_transforms = Compose([
                RandAffine(prob=0.5, rotate_range=(0.1, 0.1, 0.1))
            ])
            self.noise_transforms = Compose([
                RandGaussianNoise(prob=1, mean=0.0, std=0.02)
            ])
        else:
            self.geo_transforms = Compose([])
            self.noise_transforms = Compose([])

        data = load_nii_for_3d(participants, path, tasks=self.tasks)
        # for augmentation: keep raw data (not standardized yet)
        self.data = np.array(data)
        self.labels = load_events_for_3d(participants, path, tasks=self.tasks)

    def set_mode(self, mode):
        """
        Set the mode for the dataset: 'train' or 'val'.
        """
        self.mode = mode


    def __len__(self):
        """
            Return the dataset length based on the number of beta maps.
            Also verify that data and labels have the same length.
        """
        if len(self.data) == len(self.labels):
            return len(self.data)
        else:
            raise ValueError("Lengths of beta_maps and labels do not match.")

    def __getitem__(self, idx):
        """
            Load the data pair (beta map, label) at index `idx`.

            In 'train' mode, the defined augmentations are applied to the beta map:
            - Geometric transforms (`geo_transforms`)
            - Standardization using mean and standard deviation
            - Adding noise (`noise_transforms`)

            In all other modes ('val' or 'test'), only standardization is performed,
            ensuring that no data augmentation is applied to validation or test data.

            Args:
                idx (int): Index of the desired data pair.

            Returns:
                tuple: (beta map [possibly transformed], label)
        """
        data = self.data[idx]
        label = self.labels[idx]

        if self.mode == 'train':
            print("transform applied")
            data = self.geo_transforms(data)   # Augmentation only during training
            data = (data - self.mean) / self.std
            data = self.noise_transforms(data)
        else:
            data = (data - self.mean) / self.std  # No augmentation in validation mode (standardization only)

        return data, label

