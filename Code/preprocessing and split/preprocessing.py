import pandas as pd
import numpy as np
import os
import nibabel as nib
from nilearn.glm.first_level import FirstLevelModel,make_first_level_design_matrix

"""
    This code is based on work developed by Dr. Rekha Varrier,
    a Research Associate at the Center for Economics and Neuroscience (CENs) at the University of Bonn.
    The original code was designed for preprocessing data from the HCP emotion task;
    however, we adapted it to accommodate the working memory (WM) task.

    Purpose:
    - Iterate over subjects and runs of the HCP Working Memory (WM) task.
    - Parse E-Prime behavioral logs to build an events file (onset, duration, trial_type).
    - Build a first-level GLM design matrix (including motion regressors).
    - Fit a first-level GLM with Nilearn and compute beta maps (one per block).
    - Save beta maps and per-run events CSVs for downstream ML/analysis.
"""

# Root folders: source data and output preprocessing base directory
root_folder = '/lustre/mlnvme/data/etrunz_hpc-braindata/NEW2'
root_folder_preproc = '/lustre/mlnvme/data/etrunz_hpc-braindata'

# Run directions and indices (HCP uses LR and RL phase-encoding)
run_suffix = ['RL','LR']
run_number = [1, 2]

# Task identifier and repetition time (TR, in seconds)
task = 'WM'
TR = 0.72  # seconds between two consecutive scans

# Iterate over all subject folders in the root folder
for folder_name in os.listdir(root_folder):
    # Only process folders for the selected task (e.g., "123456_WM_preproc")
    if folder_name.endswith(f"_{task}_preproc"):
        # Extract subject ID preceding "_WM"
        subID = folder_name.split('_')[0]
        print(subID)

        # Skip subject if already preprocessed output exists
        if os.path.exists(f'{root_folder_preproc}/preprocessing/WM/{subID}'):
            continue

        # Iterate over both runs (1 and 2)
        for run_num in run_number:
            # Construct path to run-specific folder (MNINonLinear/Results/...)
            sub_folder = f'{root_folder}/{subID}_3T_tfMRI_{task}_preproc/{subID}/MNINonLinear/Results/tfMRI_{task}_{run_suffix[run_num - 1]}/'

            # Check that the behavior (TAB) file exists; otherwise skip run
            if os.path.exists(f'{sub_folder}{task}_run{run_num}_TAB.txt'):
                print(subID, run_num)
                pass
            else:
                print("Run nicht gefunden")
                continue

            # 1) Read behavior data and extract timing references
            beh_data_file = f'{sub_folder}{task}_run{run_num}_TAB.txt'
            df = pd.read_csv(beh_data_file, sep='\t')

            # The first SyncSlide.OnsetTime marks the first TR in E-Prime time
            start_time = df['SyncSlide.OnsetTime'].values[0]  # milliseconds

            # End marker (not used for modeling, but useful for time comparison)
            end_time = df['FeelFreeToRest.OnsetTime'].values[0]
            end_time -= start_time       # normalize relative to scan start
            end_time /= 1000             # convert to seconds

            # Keep only required columns, filter out TRSync rows, align onsets to start_time
            req_cols = ['Procedure[Block]',
                        'Stim.OnsetTime', 'StimType', 'Block']
            df = df[req_cols]
            df = df.loc[df['Procedure[Block]'] != 'TRSyncPROC', :]
            df['Stim.OnsetTime'] -= start_time   # align to scan start
            df['Stim.OnsetTime'] /= 1000         # convert to seconds

            # 2) Extract block onsets for 2-back and 0-back
            # We use the first trial row after the cue as the block onset
            cuelabel1 = 'Cue2BackPROC'
            rows = np.where(df['Procedure[Block]'] == cuelabel1)[0]
            label1_onset = df.iloc[rows + 1, :]['Stim.OnsetTime'].values  # first trial after 2-back start

            cuelabel2 = 'Cue0BackPROC'
            rows = np.where(df['Procedure[Block]'] == cuelabel2)[0]
            label2_onset = df.iloc[rows + 1, :]['Stim.OnsetTime'].values  # first trial after 0-back cue

            # Per-block duration: number of trials times per-trial duration
            per_trial_dur = 2.5          # seconds per trial (per HCP WM task)
            ntrials_per_block = 10
            duration = per_trial_dur * ntrials_per_block

            # 3) Build events file (one entry per block)
            # trial_type names encode condition and block index, e.g., "2Back1", "0Back4"
            events = pd.DataFrame(columns=['onset', 'duration', 'trial_type'])
            events['onset'] = list(label1_onset) + list(label2_onset)
            events['duration'] = duration
            events['trial_type'] = ([f'2Back{i + 1}' for i in range(label1_onset.shape[0])] +
                                    [f'0Back{i + 1}' for i in range(label2_onset.shape[0])])

            # 4) Load the fMRI time series (4D NIfTI)
            fMRI_file = f'{sub_folder}tfMRI_WM_{run_suffix[run_num - 1]}.nii.gz'
            data = nib.load(fMRI_file)

            # 5) First-level GLM: build frame times and motion regressors, then design matrix
            n_scans = data.shape[3]  # number of time points
            frametimes = np.linspace(0, (n_scans - 1) * TR, n_scans)

            # Motion regressors (HCP provides 12 columns: 6 params + 6 derivatives)
            motion_regs_file = f'{sub_folder}Movement_Regressors.txt'
            # Note: separator is two spaces; python engine used for flexible parsing
            motion_regs = pd.read_csv(motion_regs_file, sep='  ', header=None, engine='python')

            motion_reg_labels = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z',
                                 'trans_dx', 'trans_dy', 'trans_dz', 'rot_dx', 'rot_dy', 'rot_dz']
            motion_regs.columns = motion_reg_labels

            try:
                # Ensure motion regressors are numeric and a valid structure
                if not isinstance(motion_regs, (pd.DataFrame, np.ndarray)):
                    raise ValueError("motion_regs muss ein pandas.DataFrame oder numpy.ndarray sein!")

                if isinstance(motion_regs, pd.DataFrame):
                    # Force any non-numeric columns to numeric (NaN if coercion fails)
                    non_numeric_cols = motion_regs.select_dtypes(exclude=[np.number]).columns.tolist()
                    if non_numeric_cols:
                        print(f"Warnung: Nicht-numerische Spalten gefunden: {non_numeric_cols}")
                        motion_regs[non_numeric_cols] = motion_regs[non_numeric_cols].apply(
                            pd.to_numeric, errors="coerce"
                        )

                    # After coercion, remaining object dtypes indicate invalid content
                    if motion_regs.dtypes.eq(object).any():
                        raise ValueError("motion_regs enthält immer noch nicht-numerische Werte!")

                # Build design matrix with SPM HRF and add motion regressors
                design_matrix = make_first_level_design_matrix(
                    frametimes,
                    hrf_model="spm",
                    events=events,
                    add_regs=motion_regs
                )

            except ValueError as e:
                # Skip this run if the design matrix cannot be constructed
                print(f"Fehler in der Design-Matrix: {e}")
                continue
            except Exception as e:
                # Any other unexpected error; skip this run
                print(f"Ein unerwarteter Fehler ist aufgetreten: {e}")
                continue

            # 6) Load and apply brain mask to restrict analysis to in-brain voxels
            mask_file = f'{sub_folder}brainmask_fs.2.nii.gz'
            mask = nib.load(mask_file)

            # 7) Fit first-level GLM
            fmri_glm = FirstLevelModel(
                t_r=0.72,
                noise_model="ar1",
                standardize=True,     # voxel-wise standardization
                hrf_model="spm",
                drift_model="cosine", # high-pass filtering via cosine basis
                high_pass=0.01,
                mask_img=mask
            )
            fmri_glm = fmri_glm.fit(data, design_matrices=design_matrix)

            # 8) Compute beta maps (one contrast per event/block; identity contrasts)
            # Here we create an identity-like contrast to extract each regressor's effect size
            contrasts = np.zeros((events.shape[0], design_matrix.shape[1]))  # 8 blocks -> 8 contrasts
            for i in range(events.shape[0]):
                contrasts[i, i] = 1

            beta_map = fmri_glm.compute_contrast(contrasts, output_type="effect_size")

            # 9) Save beta maps (as 4D NIfTI with 8 volumes, one per block)
            path = f'{root_folder_preproc}/preprocessing/{task}/{subID}'
            os.makedirs(path, exist_ok=True)
            output_file = f'{root_folder_preproc}/preprocessing/{task}/{subID}/{subID}_run{run_num}.nii'
            nib.save(beta_map, output_file)

            # 10) Derive "task_type" label per event by matching onset to its StimType
            # Prepare per-task filters (Body, Face, Tools, Place)
            tasklabel1 = 'Body'
            rows = np.where((df['Procedure[Block]'] == cuelabel1) | (df['Procedure[Block]'] == cuelabel2))[0]
            filtered_rows1 = df.iloc[rows + 1, :].loc[df.iloc[rows + 1, :]['StimType'] == tasklabel1]

            tasklabel2 = 'Face'
            rows = np.where((df['Procedure[Block]'] == cuelabel1) | (df['Procedure[Block]'] == cuelabel2))[0]
            filtered_rows2 = df.iloc[rows + 1, :].loc[df.iloc[rows + 1, :]['StimType'] == tasklabel2]

            tasklabel3 = 'Tools'
            rows = np.where((df['Procedure[Block]'] == cuelabel1) | (df['Procedure[Block]'] == cuelabel2))[0]
            filtered_rows3 = df.iloc[rows + 1, :].loc[df.iloc[rows + 1, :]['StimType'] == tasklabel3]

            tasklabel4 = 'Place'
            rows = np.where((df['Procedure[Block]'] == cuelabel1) | (df['Procedure[Block]'] == cuelabel2))[0]
            filtered_rows4 = df.iloc[rows + 1, :].loc[df.iloc[rows + 1, :]['StimType'] == tasklabel4]

            # Counters to enumerate occurrences per category (Body1, Body2 ... etc.)
            body_counter = 0
            face_counter = 0
            tools_counter = 0
            place_counter = 0

            task_types = []
            # Match each event onset to its task category and increment counters
            for onset in events['onset']:
                if onset in filtered_rows1['Stim.OnsetTime'].values:
                    body_counter += 1
                    task_types.append(f'Body{body_counter}')
                elif onset in filtered_rows2['Stim.OnsetTime'].values:
                    face_counter += 1
                    task_types.append(f'Face{face_counter}')
                elif onset in filtered_rows3['Stim.OnsetTime'].values:
                    tools_counter += 1
                    task_types.append(f'Tools{tools_counter}')
                elif onset in filtered_rows4['Stim.OnsetTime'].values:
                    place_counter += 1
                    task_types.append(f'Place{place_counter}')
                else:
                    # If no match, keep an explicit placeholder
                    task_types.append('Unknown')

            # Append task_type column to events table and write per-run CSV
            events['task_type'] = task_types

            folder_path = f'{root_folder_preproc}/preprocessing/{task}/{subID}'
            os.makedirs(folder_path, exist_ok=True)
            events.to_csv(f'{root_folder_preproc}/preprocessing/{task}/{subID}/events{run_num}.csv')
