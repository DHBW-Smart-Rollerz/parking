#!/bin/bash
#SBATCH --job-name=USERNAME_parkingyolo         # Name des Jobs (#USERNAME_#JOBNAME)
#SBATCH --partition=debug                       # Partition für GPU-Aufgaben
#SBATCH --gres=gpu:user:1                       # Anzahl der GPUs
#SBATCH --cpus-per-task=8                       # Anzahl der CPU-Kerne
#SBATCH --mem=16G                               # Arbeitsspeicher
#SBATCH --time=01:00:00                         # Maximale Laufzeit
#SBATCH --output=slurm-%j.out                   # Ausgabeprotokoll (%j = Job-ID)

# SLURM job (Pyxis container, example 3 of the DGX H100 How To): YOLO pose training of
# the parking spot detector with the smallest resources that are needed:
#   1 GPU, 4 CPU cores (4 data loader processes), 16 GB RAM (images read from disk),
#   1 hour (the training stops itself after 50 minutes, before the SLURM limit).
# Expected in ~/parking_training on the DGX:
#   train_yolo_pose.slurm, run_training.sh, train_yolo_pose.py (tools/dgx/)
#   dataset/  (export of notebooks/train_yolo_pose.ipynb, data/yolo/<dataset>/)
# Start:        cd ~/parking_training && sbatch train_yolo_pose.slurm
# Other model:  MODEL=yolo11n-pose.pt sbatch train_yolo_pose.slurm

# Umgebungsvariablen für Container-GPU-Support
export NVIDIA_VISIBLE_DEVICES=all
export NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Eigentlicher Programmaufruf ($HOME is mounted as /workspace). One srun only: every
# srun imports the container image again, the GPU check runs in run_training.sh.
srun --container-image=pytorch/pytorch:latest \
    --container-mounts="$HOME:/workspace" \
    bash /workspace/parking_training/run_training.sh
