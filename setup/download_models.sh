#!/bin/bash
# Fetch model weights (run on a machine with internet; compute nodes are offline).
cd "$(dirname "$0")/../models"
export OPENSSL_CONF=$(cd ..; pwd)/setup/openssl-classic.cnf YOLO_CONFIG_DIR=$(cd ..; pwd)/.cache/ultralytics
../env/bin/python -c "from ultralytics import YOLO; YOLO('yolo11x-seg.pt')"
# LPIPS (splat evaluation) needs torchvision's AlexNet weights; cached where the jobs look (TORCH_HOME)
TORCH_HOME=$(cd ..; pwd)/.cache/torch ../env/bin/python -c "import lpips; lpips.LPIPS(net='alex', verbose=False)"
ls -la
