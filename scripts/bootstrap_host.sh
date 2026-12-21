#!/usr/bin/env bash
# Operator-run host bootstrap. Does not change NVIDIA drivers or reboot.
set -euo pipefail
source /etc/os-release
[[ "$ID" == ubuntu ]] || { echo 'このスクリプトはUbuntu専用です'; exit 1; }
command -v nvidia-smi >/dev/null || { echo '先に管理者がNVIDIAドライバを導入してください（README参照）'; exit 1; }
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg python3 util-linux docker.io
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /etc/apt/keyrings/nvidia-container-toolkit.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/etc/apt/keyrings/nvidia-container-toolkit.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable --now docker
sudo systemctl restart docker
sudo usermod -aG docker "$(id -un)"
echo '導入完了。Dockerを再起動しました。再ログイン後にcheck_env.shを実行してください。'
