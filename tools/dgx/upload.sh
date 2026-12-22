#!/bin/bash
# Uploads the training scripts and an exported dataset to the DGX (~/parking_training).
# Run on the laptop/NUC, not on the DGX.
#
# Usage: tools/dgx/upload.sh <exported dataset folder> [ssh host, default deep-thought]
#   e.g. tools/dgx/upload.sh src/parking/data/yolo/parking_bev_calib_2026-10-28
#
# The dataset is copied to ~/parking_training/dataset (replaces the previous one), the
# placeholder USERNAME in the job names is replaced by the user of the ssh host.
set -euo pipefail

DATASET=${1:?"Exported dataset folder (tools/export_dataset.py) missing"}
HOST=${2:-${DGX_HOST:-deep-thought}}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REMOTE_DIR=parking_training

if [ ! -f "${DATASET}/data.yaml" ]; then
    echo "No data.yaml in ${DATASET}, export it with tools/export_dataset.py" >&2
    exit 1
fi

REMOTE_USER=$(ssh -G "${HOST}" | awk '/^user /{print $2}')
echo "Upload to ${REMOTE_USER}@${HOST}:~/${REMOTE_DIR}"
ssh "${HOST}" "mkdir -p ~/${REMOTE_DIR}"

# Scripts (job name with the user name, as required by the DGX rules)
TMP=$(mktemp -d)
trap 'rm -rf "${TMP}"' EXIT
cp "${SCRIPT_DIR}"/{train_yolo_pose.py,run_training.sh,sweep.txt} "${TMP}/"
for job in train_yolo_pose.slurm train_yolo_pose_sweep.slurm; do
    sed "s/USERNAME_/${REMOTE_USER}_/" "${SCRIPT_DIR}/${job}" > "${TMP}/${job}"
done
rsync -av "${TMP}/" "${HOST}:${REMOTE_DIR}/"

# Dataset (images, labels, data.yaml, train.txt), --delete: no files of an old export
rsync -av --delete "${DATASET%/}/" "${HOST}:${REMOTE_DIR}/dataset/"

echo
echo "Done. On the DGX:  ssh ${HOST}  ->  cd ~/${REMOTE_DIR} && sbatch train_yolo_pose.slurm"
