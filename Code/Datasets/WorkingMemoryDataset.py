import os
import nibabel as nib
import pandas as pd
from torch.utils.data import Dataset
import numpy as np

def load_events_for_3d(participants, path):
    """
        Loads event data for each existing run and converts trial types into labels.

        Args:
            participants: List of participant IDs
            path: Path to the event files

        Returns:
            labels: List of labels (0 for 2-Back, 1 for 0-Back); each event file appends 8 labels to the list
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
                if "2Back" in trial_type:
                    labels.append(0)
                elif "0Back" in trial_type:
                    labels.append(1)
                else:
                    raise ValueError("Trial type must be either '2Back' or '0Back'")
    return labels

def load_nii_for_3d(participants, path):
    """
        Loads NIfTI files (.nii) for each existing run to construct the 3D beta maps.

        Args:
            participants: List of participant IDs
            path: Path to the NIfTI files

        Returns:
            data: List of 3D beta maps; each file contributes 8 beta maps to the list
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
            for block in range(data_nii.shape[3]):
                data.append(data_nii[:, :, :, block])
    return data

class WorkingMemoryDataset(Dataset):
    """
        Dataset class for participant-based or random-based datasets.
        Inherits from torch.utils.data.Dataset.

        Attributes:
            mode (str): 'train', 'validation', or 'test'
            path (str): Base path to the data
            split (str): Split type ('randomSplit' or 'participantSplit')
            mean (float): Mean for standardization
            std (float): Standard deviation for standardization
    """

    def __init__(self, mode='train', path='../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing', split='randomSplit', mean=0, std=1):
        """
            Initializes the dataset with the given parameters, selects the appropriate path
            for the folder corresponding to the chosen split, loads and standardizes the beta maps,
            and loads the labels.
        """

        split_path = os.path.join(path, split)
        self.mode = mode
        self.data = []
        self.labels = []
        self.mean = mean
        self.std = std

        mode_path = os.path.join(split_path, mode)

        participants = [participant for participant in os.listdir(mode_path)]

        data = load_nii_for_3d(participants, mode_path)
        self.data = (np.array(data) - self.mean) / self.std
        self.labels = load_events_for_3d(participants, mode_path)


    def __len__(self):
        """
            Returns the length of the dataset based on the number of beta maps.
            Also checks that data and labels have the same length.
        """

        if len(self.data) == len(self.labels):
            return len(self.data)
        else:
            raise ValueError("Lengths of beta_maps and labels do not match.")

    def __getitem__(self, idx):
        """
            Returns a data pair (beta map, label) at position idx.

            Args:
                idx: Index of the desired data pair

            Returns:
                tuple: (beta map data, label)
        """

        return self.data[idx], self.labels[idx]
