#!/usr/bin/env bash
# set3 머그: 시점별 SAM3D (cam1~4) → 합의 + 메쉬별 다시점 정합 (결과는 mv_sam3d/set3/mug 에만). 끝난 단계는 건너뜀.
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
source sam3d_env_gb10.sh
S=set3; O=mug
for C in cam1 cam2 cam3 cam4; do
  OUT=data_cubeinhand/mv_sam3d/$S/$O/$C
  if [ -f $OUT/obj${O}_sam3d_pose.json ]; then echo "[skip] $C"; continue; fi
  echo "[sam3d] $S $O $C $(date +%T)"
  ~/.claude/tools/memguard.sh -m 20 -- python cubeinhand/A6_sam3d_pose_probe.py \
    --image data_cubeinhand/capture_obj_$S/${C}_rgb.png --mask data_cubeinhand/masks_$S/$O/${C}_mask.png \
    --obj obj$O --out_dir $OUT
done
if [ ! -f data_cubeinhand/mv_sam3d/$S/$O/consensus.json ]; then
  echo "[fit] $(date +%T)"
  ~/.claude/tools/memguard.sh -m 20 -- python cubeinhand/A6_multiview_sam3d.py --set $S --obj $O
fi
echo "[done] $(date +%T)"
