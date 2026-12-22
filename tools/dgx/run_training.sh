#!/bin/bash
# Runs INSIDE the container of train_yolo_pose.slurm, never start it directly on the DGX.
# Ultralytics (the same version as on the laptop) is installed into the mounted project
# folder; pip skips it in later jobs. The container has no graphics libraries, so OpenCV
# is replaced by the headless build.
set -e

# In the container only the mount /workspace is writable, the home directory under its
# real path (/raid/homes/<user>) is read-only. pip --user, its cache and the settings of
# Ultralytics therefore go to a home directory in the mounted project folder. The
# installation stays there, so later jobs start faster.
export HOME=/workspace/parking_training/.container_home
export PYTHONUSERBASE="${HOME}/.local"
export YOLO_CONFIG_DIR="${HOME}/.config/Ultralytics"
export MPLCONFIGDIR="${HOME}/.config/matplotlib"
mkdir -p "${PYTHONUSERBASE}" "${YOLO_CONFIG_DIR}" "${MPLCONFIGDIR}"

MODEL=${MODEL:-yolo26n-pose.pt}
IMGSZ=${IMGSZ:-800}
EPOCHS=${EPOCHS:-300}
# Time budget of the training in hours, below the SLURM limit (--time=01:00:00), so it
# ends cleanly with the best model saved
HOURS=${HOURS:-0.83}
# One data loader process per CPU core of the job
WORKERS=${SLURM_CPUS_PER_TASK:-2}

echo "Überprüfe GPU-Sichtbarkeit im Container..."
nvidia-smi -L

# Checks the installed packages. The PyTorch of the container (2.2) is built against
# NumPy 1.x, NumPy 2 breaks it ("Numpy is not available"). A missing package (e.g.
# Albumentations, added later) installs again.
check() {
    python3 -c "import numpy, ultralytics, cv2, torch, albumentations; print('numpy', numpy.__version__, '| ultralytics', ultralytics.__version__, '| albumentations', albumentations.__version__, '| opencv', cv2.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available()); assert numpy.__version__.startswith('1.') and ultralytics.__version__ == '8.4.193' and albumentations.__version__ == '2.0.8'"
}

# Install only once, later jobs use the installation in the project folder. The lock
# lets parallel jobs of a sweep wait for the first one instead of installing into the
# same folder at the same time. The connection of the DGX to PyPI is slow at times:
# long timeout and several retries per download.
PIP_OPTS=(--user --quiet --no-warn-script-location --timeout 120 --retries 10)
(
    flock -w 3000 9
    if ! check 2>/dev/null; then
        echo "Installiere Ultralytics..."
        # OpenCV < 4.11 still supports NumPy 1.x
        pip install "${PIP_OPTS[@]}" ultralytics==8.4.193 "numpy<2" "opencv-python<4.11"
        # Both OpenCV builds share the folder cv2/: uninstalling opencv-python deletes
        # it, so the headless build is always reinstalled (pip would otherwise consider
        # it installed because of its remaining metadata)
        pip uninstall --quiet -y opencv-python || true
        pip install "${PIP_OPTS[@]}" --force-reinstall --no-deps \
            "opencv-python-headless<4.11"
        # Albumentations: noise, blur and contrast of train_yolo_pose.py (Ultralytics
        # skips them silently without it). Pinned with NumPy 1.x and the headless OpenCV
        # above, so pip does not upgrade them.
        pip install "${PIP_OPTS[@]}" albumentations==2.0.8 "numpy<2" \
            "opencv-python-headless<4.11"
    fi
) 9>"${HOME}/.install.lock"
check

# Sweep (train_yolo_pose_sweep.slurm): line SLURM_ARRAY_TASK_ID of sweep.txt holds the
# additional arguments of this run, e.g. "--mosaic 0.5 --seed 1"
if [ -n "${SLURM_ARRAY_TASK_ID}" ] && [ -f /workspace/parking_training/sweep.txt ]; then
    EXTRA_ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" /workspace/parking_training/sweep.txt)
fi

echo "Starte Training: ${MODEL}, ${IMGSZ} px, bis ${EPOCHS} Epochen bzw. ${HOURS} h, ${EXTRA_ARGS}"
cd /workspace/parking_training
# shellcheck disable=SC2086 # EXTRA_ARGS are several arguments
python3 train_yolo_pose.py dataset --model "${MODEL}" --imgsz "${IMGSZ}" \
    --epochs "${EPOCHS}" --hours "${HOURS}" --device 0 --workers "${WORKERS}" \
    --batch "${BATCH:-32}" ${EXTRA_ARGS}
