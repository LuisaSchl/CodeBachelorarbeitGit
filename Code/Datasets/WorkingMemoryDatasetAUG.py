import os
import nibabel as nib
import pandas as pd
from torch.utils.data import Dataset
import numpy as np
from monai.transforms import Compose, RandAffine, RandGaussianNoise
import torch

def load_events_for_3d(participants, path):
    """
        Loads event data for each existing run and converts trial types into labels.

        Args:
            participants: List of participant IDs
            path: Path to the event files

        Returns:
            labels: List of labels (0 for 2-Back, 1 for 0-Back); each event file appends 8 labels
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
        Loads NIfTI files (.nii) for each existing run to build 3D beta maps.

        Args:
            participants: List of participant IDs
            path: Path to the NIfTI files

        Returns:
            data: List of 3D beta maps; each file contributes 8 beta maps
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
        Dataset class for participant-based or random-based datasets with data augmentation.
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
            Initializes the dataset with the given parameters, picks the correct directory
            for the chosen split, configures augmentation for training mode,
            loads and standardizes beta maps, and loads labels.
        """

        split_path = os.path.join(path, split)
        self.mode = mode
        self.data = []
        self.labels = []
        self.mean = mean
        self.std = std

        if mode == 'train':
            self.transforms = Compose([
                RandAffine(prob=0.5, rotate_range=(0.1, 0.1, 0.1)), # Rotation um circe 0,1 rad -> 5,7° in alle Richtungen, Wahrschienlichtkeit 50%
                RandGaussianNoise(prob=1, mean=0.0, std=0.02)  # Zufälliges Gauss-Rauschen wird immer angewendet
            ])
        else:
            self.transforms = Compose([])

        mode_path = os.path.join(split_path, mode)

        participants = [participant for participant in os.listdir(mode_path)]

        data = load_nii_for_3d(participants, mode_path)
        self.data = (np.array(data) - self.mean) / self.std
        self.labels = load_events_for_3d(participants, mode_path)


    def __len__(self):
        """
            Returns the dataset length based on the number of beta maps.
            Also checks whether data and labels have equal length.
        """

        if len(self.data) == len(self.labels):
            return len(self.data)
        else:
            raise ValueError("Lengths of beta_maps and labels do not match.")

    def __getitem__(self, idx):
        """
            Retrieves the data pair (beta map, label) at index idx.
            If mode='train', applies the defined augmentations to the beta map;
            otherwise the transform list is empty and no augmentation is applied.
            Returns the (optionally transformed) beta map together with its label.

            Args:
                idx: Index of the desired data pair

            Returns:
                tuple: (transformed beta map, label)
        """
        sample = self.data[idx]
        label = self.labels[idx]

        transformed_sample = self.transforms(sample)

        return transformed_sample, label
