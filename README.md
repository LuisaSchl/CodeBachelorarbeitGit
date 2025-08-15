# Classifying Task-Evoked Working Memory Responses from 3D fMRI Scans with Deep Learning


## Description
This repository contains the code and resources used for the associated bachelor thesis. 
It includes preprocessing and helper functions for data preparation, 
example data obtained from the Human Connectome Project (HCP) (not in the Git version), 
and a sample of the preprocessed data. 
The repository also contains the code for generating all datasets, including augmented versions, 
as well as the training and testing scripts. 
Additionally, it provides the job scripts used for running experiments on the MARVIN high-performance computing cluster.

## Installation
You need to import the following packages:
- `numpy`
- `pandas`
- `torch`
- `nilearn`
- `nibabel`

## Usage
For training and testing on different datasets, 
you can easily switch the dataset by changing the import statement in the respective file.

## Project Structure
We have structured the project as follows:

- **Datasets/**
  - Participant-based and random-based datasets  
    - With and without augmentation (`WorkingMemoryDataset.py`, `WorkingMemoryDatasetAUG.py`)
  - 3/1 task-based dataset  
    - With and without augmentation (`WorkingMemoryDatasetTask.py`, `WorkingMemoryDatasetAUGTask.py`)
  - Single-task based dataset (`WorkingMemoryDatasetSingle.py`)

- **preprocessing/**
  - Preprocessing code (`preprocessing.py`)
  - Participant-based and random-based datasets  
    - Code for the split directories

- **training/**
  - Training code for smaller and larger batch sizes
  - Participant-based and random-based datasets  
    - `trainResnet.py`, `trainBig.py`
  - 3/1 task-based dataset  
    - `trainTask.py`, `trainBigTask.py`
  - Single-task based dataset  
    - `trainSingleTask.py`

- **testing/**
  - Testing code
  - Participant-based and random-based datasets  
    - `testing.py`
  - 3/1 task-based dataset  
    - `testingTask.py`

- **jobscripts/**
  - SLURM scripts for the MARVIN cluster  
    - For training and testing the models

- **sample_data/**
  - `100307_WM_preproc`: Data preprocessed by the HCP  
  - `100307_preprocessed`: Data further preprocessed by us


## Acknowledgments
The preprocessing code is based on work by Dr. Rekha Varrier, 
a Research Associate at the Center for Economics and Neuroscience (CENs) at the University of Bonn, 
and was adapted by us for the working memory task.