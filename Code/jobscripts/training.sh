#!/bin/bash
#SBATCH --partition=sgpu_short
#SBATCH --time=4:30:00
#SBATCH --gpus=2
#SBATCH --output=./out/train_Resnet50-%j.out
#SBATCH --error=./err/train_Resnet50-%j.err
#SBATCH --account=ag_ifi_klein


echo "This is job number $SLURM_JOB_ID"
echo "Job started on $(date)"

python --version
python -u ./trainingBigTask.py

echo "Job ended on $(date)"