#!/usr/bin/env bash
# Prepares a fresh cloud GPU machine (Azure VM, AWS EC2, RunPod; Ubuntu 22.04, NVIDIA driver already installed) for the CVIU
# round-3 grid: data disk, Python environment, repository, pretrained weights and the paths
# cviu_config.yaml expects (/workspace/ENDOVIS, /workspace/HAMLYN, /workspace/C3VD).
#
#   bash azure_setup.sh            # everything
#   bash azure_setup.sh check      # only the final checks
#   NO_DISK=1 bash azure_setup.sh         # AWS EC2 with one large root volume: /data is a folder
#   DISK=nvme1n1 bash azure_setup.sh      # name the data disk instead of detecting it
#   DATA=/workspace bash azure_setup.sh   # RunPod and other containers: /workspace is already the
#                                         # persistent volume, so no disk is formatted or mounted
#
# Safe to run again: every step is skipped when its result is already there.
set -euo pipefail

DATA=${DATA:-/data}                           # mount point of the managed data disk
CONDA_DIR=$HOME/miniconda3; [ "$DATA" = /workspace ] && CONDA_DIR=/workspace/miniconda3
SUDO=sudo; [ "$(id -u)" = 0 ] && SUDO=          # containers run as root and have no sudo
REPO_URL=https://github.com/RicardoEspinosaLoera/EndoDAC.git
REPO=/workspace/EndoDAC/EndoDAC              # same path as on the DGX
ENV=endodac
DA_GDRIVE_ID=163ILZcnz_-IUoIgy1UF_r7PAQBqgDbll   # depth_anything_vitb14.pth (README)
MPVIT_URL=https://github.com/qiqi304/MSLAN/releases/download/weight/mpvit_small.pth
MPVIT_SHA=4aa80598badcc5cc18c9d5897765566d20fb05dbf506836507def37d73412ead

say() { printf '\n== %s\n' "$*"; }

checks() {
    say "checks"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    df -h "$DATA" | tail -1
    # shellcheck disable=SC1091
    source "$CONDA_DIR/etc/profile.d/conda.sh"; conda activate "$ENV"
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPU(s)')"
    for d in ENDOVIS HAMLYN C3VD; do
        if [ -n "$(ls -A /workspace/$d 2>/dev/null)" ]; then echo "data  /workspace/$d: ok"
        else echo "data  /workspace/$d: EMPTY -> copy the dataset into $DATA/$d"; fi
    done
    ls -la "$REPO/pretrained_model"
    [ -f "$REPO/splits/endovis/gt_depths.npz" ] || echo "missing splits/endovis/gt_depths.npz:" \
        "python export_gt_depth.py --data_path /workspace/ENDOVIS --split endovis --useage eval"
}

if [ "${1:-}" = check ]; then checks; exit 0; fi

say "GPU driver"
nvidia-smi >/dev/null || { echo "nvidia-smi fails: install the NVIDIA driver first (see the VM extension)"; exit 1; }

say "data disk on $DATA"
if [ -n "${NO_DISK:-}" ]; then
    $SUDO mkdir -p "$DATA"                   # $DATA is a plain folder of the (large) root volume
elif [ "$DATA" != /workspace ] && ! mountpoint -q "$DATA"; then
    # the new data disk is the one without partitions and without a mount point; the local
    # instance-store NVMe of an EC2 instance also looks like that, and is wiped on every stop
    DISK=${DISK:-$(lsblk -dn -o NAME,TYPE | awk '$2=="disk"{print $1}' | while read -r d; do
        if [ -z "$(lsblk -n -o MOUNTPOINT "/dev/$d" | tr -d '[:space:]')" ] && \
           [ "$(lsblk -n "/dev/$d" | wc -l)" = 1 ] && \
           ! lsblk -dn -o MODEL "/dev/$d" | grep -qi "instance storage"; then echo "$d"; fi
        done | head -1)}
    DISK=${DISK#/dev/}
    [ -n "$DISK" ] || { echo "no empty disk found (lsblk): attach a data disk to the VM"; exit 1; }
    if [ -z "$($SUDO blkid -o value -s TYPE "/dev/$DISK")" ]; then
        echo "formatting /dev/$DISK"; $SUDO mkfs.ext4 -q -F "/dev/$DISK"
    fi
    UUID=$($SUDO blkid -o value -s UUID "/dev/$DISK")
    $SUDO mkdir -p "$DATA"
    # by UUID: device names change between boots
    grep -q "$UUID" /etc/fstab || echo "UUID=$UUID $DATA ext4 defaults,nofail 0 2" | $SUDO tee -a /etc/fstab
    $SUDO mount "$DATA"
fi
if [ "$DATA" = /workspace ]; then
    mkdir -p /workspace/{ENDOVIS,HAMLYN,C3VD,EndoDAC}
else
    $SUDO chown "$(id -un)" "$DATA"
    mkdir -p "$DATA"/{ENDOVIS,HAMLYN,C3VD,workspace}
    $SUDO mkdir -p /workspace && $SUDO chown "$(id -un)" /workspace
    for d in ENDOVIS HAMLYN C3VD; do [ -e /workspace/$d ] || ln -s "$DATA/$d" /workspace/$d; done
    [ -e /workspace/EndoDAC ] || { mkdir -p "$DATA/workspace/EndoDAC"; ln -s "$DATA/workspace/EndoDAC" /workspace/EndoDAC; }
fi

say "system packages"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq git tmux wget unzip pigz libgl1 libglib2.0-0 >/dev/null

say "conda environment $ENV"
if [ ! -d "$CONDA_DIR" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -q -n "$ENV" --override-channels -c conda-forge python=3.9   # not the Anaconda channels: they ask for a ToS acceptance
conda activate "$ENV"
pip install -q torch==2.0.0 torchvision==0.15.0 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -q xformers==0.0.18 "numpy<2" omegaconf torchmetrics==0.10.3 fvcore iopath tensorboardX tqdm \
    opencv-python-headless scikit-image kornia wandb matplotlib pyyaml tifffile scipy pillow gdown

say "repository"
[ -d "$REPO/.git" ] || git clone "$REPO_URL" "$REPO"
git -C "$REPO" pull --ff-only origin main
mkdir -p "$REPO/pretrained_model" "$REPO/logs" "$REPO/results/cviu" "$REPO/results/cviu_last"

say "pretrained weights"
cd "$REPO/pretrained_model"
[ -s depth_anything_vitb14.pth ] || gdown "$DA_GDRIVE_ID" -O depth_anything_vitb14.pth
[ -s mpvit_small.pth ] || wget -q "$MPVIT_URL" -O mpvit_small.pth
echo "$MPVIT_SHA  mpvit_small.pth" | sha256sum -c -

grep -q "conda activate $ENV" "$HOME/.bashrc" || \
    printf 'source %s/etc/profile.d/conda.sh\nconda activate %s\ncd %s\n' "$CONDA_DIR" "$ENV" "$REPO" >> "$HOME/.bashrc"

checks
say "done. Next: copy the datasets into $DATA/{ENDOVIS,HAMLYN,C3VD}, then run 'bash tools/azure_setup.sh check'"
