#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  build-essential curl git libgl1-mesa-dev libglew-dev libglfw3 libosmesa6-dev patchelf \
  python3.10-dev python3.10-venv

if [[ ! -d "$HOME/HWM_PLDM/.git" ]]; then
  git clone --depth 1 https://github.com/kevinghst/HWM_PLDM.git "$HOME/HWM_PLDM"
fi

mkdir -p "$HOME/.mujoco" "$HOME/hwm-artifacts/probe" "$HOME/hwm-artifacts/train"
if [[ ! -d "$HOME/.mujoco/mujoco210" ]]; then
  curl -fL https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz \
    | tar -xz -C "$HOME/.mujoco"
fi

if [[ ! -d "$HOME/refenv" ]]; then
  python3.10 -m venv "$HOME/refenv"
fi
source "$HOME/refenv/bin/activate"
python -m pip install -q --upgrade pip
python -m pip install -q -r "$HOME/HWM_PLDM/requirements.txt"
python -m pip install -q -e "$HOME/HWM_PLDM"

base=https://huggingface.co/datasets/kevinghst/maze2d-large-diverse-25maps/resolve/main/maze2d_large_diverse_probe
for file in data.p metadata.pt train_maps.pt starts_targets_5_8.pt \
  starts_targets_9_12.pt starts_targets_13_16.pt; do
  [[ -f "$HOME/hwm-artifacts/probe/$file" ]] || \
    curl -fL "$base/$file" -o "$HOME/hwm-artifacts/probe/$file"
done

[[ -f "$HOME/hwm-artifacts/train/data.p" ]] || curl -fL \
  'https://huggingface.co/datasets/kevinghst/maze2d-large-diverse-25maps/resolve/main/maze2d_large_diverse_25maps/data.p' \
  -o "$HOME/hwm-artifacts/train/data.p"

[[ -f "$HOME/hwm-artifacts/hwm.ckpt" ]] || curl -fL \
  'https://huggingface.co/kevinghst/pldm-maze2d-large-diverse/resolve/main/load_from_l1248-seed248_epoch%3D5_sample_step%3D10789632.ckpt' \
  -o "$HOME/hwm-artifacts/hwm.ckpt"
[[ -f "$HOME/hwm-artifacts/flat.ckpt" ]] || curl -fL \
  'https://huggingface.co/kevinghst/pldm-maze2d-large-diverse/resolve/main/3-9-1-seed248_epoch%3D3_sample_step%3D15465472.ckpt' \
  -o "$HOME/hwm-artifacts/flat.ckpt"

python - <<'PY'
import torch

print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())
PY
