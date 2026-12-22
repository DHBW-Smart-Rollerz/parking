#!/bin/bash
#SBATCH --job-name=USERNAME_parkingsweep        # Name des Jobs (#USERNAME_#JOBNAME)
#SBATCH --partition=debug                       # Partition für GPU-Aufgaben
#SBATCH --gres=gpu:user:1                       # Anzahl der GPUs je Lauf
#SBATCH --cpus-per-task=8                       # Anzahl der CPU-Kerne je Lauf
#SBATCH --mem=16G                               # Arbeitsspeicher je Lauf
#SBATCH --time=01:00:00                         # Maximale Laufzeit je Lauf
#SBATCH --array=0-3%2                           # Zeilen 1-4 von sweep.txt, max. 2 gleichzeitig
#SBATCH --output=slurm-%A_%a.out                # Ausgabeprotokoll (Job-ID_Lauf)

# Several trainings with different settings (one line of sweep.txt per run, array
# index 0 = line 1). Adapt --array to the number of lines of sweep.txt. Same container
# and installation as train_yolo_pose.slurm.
# Start: cd ~/parking_training && sbatch train_yolo_pose_sweep.slurm

export NVIDIA_VISIBLE_DEVICES=all
export NVIDIA_DRIVER_CAPABILITIES=compute,utility

srun --container-image=pytorch/pytorch:latest \
    --container-mounts="$HOME:/workspace" \
    bash /workspace/parking_training/run_training.sh
