#!/usr/bin/env bash
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
source sam3d_env_gb10.sh
~/.claude/tools/memguard.sh -m 20 -- python cubeinhand/A6_sam3d_pose_probe.py --image data_cubeinhand/outputs_set1/objhole1/objhole1_cam4_rgb.png --mask data_cubeinhand/outputs_set1/objhole1/objhole1_cam4_mask.png --obj objhole1 --out_dir data_cubeinhand/pose_probe
echo "[probe done] rc=$?"
