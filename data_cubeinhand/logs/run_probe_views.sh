#!/usr/bin/env bash
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
source sam3d_env_gb10.sh
for C in cam2 cam1 cam3; do
  OUT=data_cubeinhand/pose_probe/hole1_$C
  if [ -f $OUT/objhole1_sam3d_pose.json ]; then echo "[skip] $C"; continue; fi
  echo "[probe] $C $(date +%T)"
  ~/.claude/tools/memguard.sh -m 20 -- python cubeinhand/A6_sam3d_pose_probe.py \
    --image data_cubeinhand/capture_obj_set1/${C}_rgb.png --mask data_cubeinhand/masks_set1/hole1/${C}_mask.png \
    --obj objhole1 --out_dir $OUT
done
echo "[views done] $(date +%T)"
