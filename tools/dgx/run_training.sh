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
EPOCHS=${EPOCHS:-150}
# Time budget of the training in hours, below the SLURM limit (--time=01:00:00), so it
# ends cleanly with the best model saved
HOURS=${HOURS:-0.83}
# One data loader process per CPU core of the job
WORKERS=${SLURM_CPUS_PER_TASK:-2}

echo "Überprüfe GPU-Sichtbarkeit im Container..."
nvidia-smi -L

# Checks the installed packages. The PyTorch of the container (2.2) is built against
# NumPy 1.x, NumPy 2 breaks it ("Numpy is not available").
check() {
    python3 -c "import numpy, ultralytics, cv2, torch; print('numpy', numpy.__version__, '| ultralytics', ultralytics.__version__, '| opencv', cv2.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available()); assert numpy.__version__.startswith('1.') and ultralytics.__version__ == '8.4.193'"
}

# Install only once, later jobs use the installation in the project folder
if ! check 2>/dev/null; then
    echo "Installiere Ultralytics..."
    # OpenCV < 4.11 still supports NumPy 1.x
    pip install --user --quiet --no-warn-script-location \
        ultralytics==8.4.193 "numpy<2" "opencv-python<4.11"
    pip uninstall --quiet -y opencv-python || true
    pip install --user --quiet --no-warn-script-location \
        "opencv-python-headless<4.11" "numpy<2"
    check
fi

echo "Starte Training: ${MODEL}, ${IMGSZ} px, bis ${EPOCHS} Epochen bzw. ${HOURS} h"
cd /workspace/parking_training
python3 train_yolo_pose.py dataset --model "${MODEL}" --imgsz "${IMGSZ}" \
    --epochs "${EPOCHS}" --hours "${HOURS}" --device 0 --workers "${WORKERS}"
