#!/bin/bash
# Fetch model weights (run on a machine with internet; compute nodes are offline).
cd "$(dirname "$0")/../models"
export OPENSSL_CONF=$(cd ..; pwd)/setup/openssl-classic.cnf YOLO_CONFIG_DIR=$(cd ..; pwd)/.cache/ultralytics
../env/bin/python -c "from ultralytics import YOLO; YOLO('yolo11x-seg.pt')"
ls -la
