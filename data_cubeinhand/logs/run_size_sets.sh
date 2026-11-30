#!/usr/bin/env bash
# set1 → set2 순차 크기 추정 (SAM3D + 실루엣 맞추기). 끝난 세트는 건너뜀.
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
source sam3d_env_gb10.sh
for S in set1 set2; do
  n_obj=$(ls -d data_cubeinhand/masks_$S/*/ | wc -l)
  n_done=$(ls data_cubeinhand/outputs_$S/*/*_size.json 2>/dev/null | wc -l)
  if [ "$n_done" -ge "$n_obj" ]; then echo "[skip] $S done ($n_done/$n_obj)"; continue; fi
  echo "[start] $S $(date +%T)"
  ~/.claude/tools/memguard.sh -m 20 -- python Obj_Step3_sam3d_scale.py \
    --data_dir data_cubeinhand/capture_obj_$S --mask_dir data_cubeinhand/masks_$S \
    --out_dir data_cubeinhand/outputs_$S \
    --depth_scale 0.001 --mask_erode_px 3 --keep_largest_cc \
    --run_sam3d --sam3d_root /home/jysim/third_party/sam-3d-objects --sam3d_config checkpoints/hf-download/checkpoints/pipeline.yaml --sam3d_cam cam4 --spconv_algo native \
    --estimate_size --size_save_overlay
  echo "[end] $S rc=$? $(date +%T)"
done
echo "[all done] $(date +%T)"
