#!/bin/bash
#SBATCH --partition=mlgpu_devel
#SBATCH --time=1:00:00
#SBATCH --gpus=1
#SBATCH --output=./out/test_Random_Participant-%j.out
#SBATCH --error=./err/test_Random_Participant-%j.err
#SBATCH --account=ag_ifi_klein


echo "This is job number $SLURM_JOB_ID"
echo "Job started on $(date)"

python --version
python ./testing.py

echo "Job ended on $(date)"