#!/usr/bin/env bash
# FoundationPose: 물체 4개 × cam1~4, 컨테이너 1개 안에서 순차. 끝난 조합은 건너뜀.
R="/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
cat > "$R/data_cubeinhand/logs/fp_inner.sh" <<'IN'
R="/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
for P in "set1 objhole1 hole1" "set1 objpeg1 peg1" "set2 objhole2 hole2" "set2 objpeg2 peg2"; do
  set -- $P
  for CAM in cam1 cam2 cam3 cam4; do
    OUT="$R/data_cubeinhand/outputs_$1/$2/fp_pose_$CAM"
    if [ -f "$OUT/T_R_obj.json" ]; then echo "[skip] $2 $CAM"; continue; fi
    echo "[fp] $2 $CAM $(date +%T)"
    python3 "$R/Obj_Step5_foundationpose_register.py" --fp_root /workspace/FoundationPose \
      --scene_dir "$R/data_cubeinhand/capture_obj_$1" --cam $CAM \
      --mesh "$R/data_cubeinhand/outputs_$1/$2/$2_sam3d_scaled.glb" \
      --mask "$R/data_cubeinhand/masks_$1/$3/${CAM}_mask.png" \
      --t_r_c0 "$R/data_cubeinhand/capture_obj_$1/${CAM}_T_R_cam.json" \
      --out_dir "$OUT" --iter 5 || echo "[fail] $2 $CAM"
  done
done
echo "[fp all done] $(date +%T)"
IN
~/.claude/tools/memguard.sh -m 20 -- docker run --rm --gpus all --env NVIDIA_DISABLE_REQUIRE=1 --ipc=host \
  -v /home:/home -v /home/jysim/Desktop/FoundationPose:/workspace/FoundationPose \
  foundationpose-arm64-ready:latest bash "$R/data_cubeinhand/logs/fp_inner.sh"
