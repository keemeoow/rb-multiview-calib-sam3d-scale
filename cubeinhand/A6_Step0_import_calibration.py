#!/usr/bin/env python3
"""
A6_Step0_import_calibration.py — Cube_in_hand A6KSFFP calibration.json → cubeinhand 형식 (①)

입력
  --calibration  Cube_in_hand 결과 calibration.json (method_row = A6KSFFP)
  (자동) calibration.json 의 "dataset" → dataset.json → intrinsics/device_map.json, cam*.npz, 바닥 보드 정의

출력 (--out_dir, 기본 data_cubeinhand/calib/<dataset 이름>)
  a6_cameras.json   고정캠별 serial, label, K, D(왜곡), T_base_cam, 해상도 + T_base_board, 보드 정의, 출처 해시
  T_R_Ci_all.json   {"T_R_Ci": {"1": 4x4, ...}}  기존 Obj_Step1 형식 (단, K 는 왜곡 보정 후 핀홀 K 로만 유효)
  device_map.json   고정캠 serial → idx (Cube_in_hand 번호 그대로: fixed1=cam1, fixed2=cam2, fixed3=cam3)

그리퍼캠: K, D, T_flange_cam 만 저장. base 자세는 촬영 순간 관절값으로 A6_Step1 이 계산 (_gripper_pose.py).

예)
python cubeinhand/A6_Step0_import_calibration.py \
  --calibration "/home/jysim/*jiwoo/Cube_In_Hand_Calibration/results/zeus_i611/1123_16:11_cube_1920x1080/with_s3_cube/calibration.json"
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from _a6_common import A6_CAMERAS_JSON, save_json, sha256_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--dataset_json", type=Path, default=None,
                    help="기본: calibration.json 의 'dataset' 경로")
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--allow_method", default="A6KSFFP",
                    help="method_row 가 다르면 중단 (빈 문자열 = 검사 안 함)")
    args = ap.parse_args()

    cal_path = args.calibration.resolve()
    cal = json.load(open(cal_path, "r", encoding="utf-8"))
    row = cal.get("method_row")
    if args.allow_method and row != args.allow_method:
        sys.exit(f"[ERR] method_row={row!r} != {args.allow_method!r}")
    units = str(cal.get("units", ""))
    if not units.startswith("metres"):
        sys.exit(f"[ERR] units={units!r} (metres 기대)")

    ds_path = args.dataset_json or (Path(cal["dataset"]) if isinstance(cal.get("dataset"), str) else None)
    if ds_path is None or not Path(ds_path).is_file():
        sys.exit(f"[ERR] dataset.json 없음: {ds_path}  → --dataset_json 지정")
    ds_path = Path(ds_path).resolve()
    ds = json.load(open(ds_path, "r", encoding="utf-8"))
    ds_dir = ds_path.parent
    intr_dir = ds_dir / ds.get("intrinsics_dir", "intrinsics")

    dm = json.load(open(intr_dir / "device_map.json", "r", encoding="utf-8"))
    serial_to_idx = {str(k): int(v) for k, v in dm["serial_to_idx"].items()}

    board_cfg = None
    board_path = ds.get("board")
    if board_path and Path(board_path).is_file():
        board_cfg = json.load(open(board_path, "r", encoding="utf-8"))
    else:
        print(f"[WARN] 바닥 보드 정의 없음 ({board_path}) → 보드 재투영 검사 불가")

    cams = {}
    for label, tb in cal["T_base_camera"].items():
        serial = str(tb["serial"])
        if serial not in serial_to_idx:
            sys.exit(f"[ERR] {label} serial {serial} 이 device_map 에 없음")
        idx = serial_to_idx[serial]
        intr = cal["camera_intrinsics"][label]
        if str(intr["serial"]) != serial:
            sys.exit(f"[ERR] {label}: camera_intrinsics serial {intr['serial']} != {serial}")
        npz = np.load(intr_dir / f"cam{idx}.npz", allow_pickle=True)
        if str(npz["serial"]) != serial:
            sys.exit(f"[ERR] {intr_dir}/cam{idx}.npz serial {npz['serial']} != {serial}")
        T = np.asarray(tb["T"], dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        if not (np.allclose(R.T @ R, np.eye(3), atol=1e-6) and np.allclose(T[3], [0, 0, 0, 1])):
            sys.exit(f"[ERR] {label}: T_base_cam 이 강체변환이 아님")
        cams[str(idx)] = {
            "label": label,
            "serial": serial,
            "width": int(npz["color_w"]),
            "height": int(npz["color_h"]),
            "K": np.asarray(intr["K"], dtype=np.float64),
            "D": np.asarray(intr["D"], dtype=np.float64).reshape(-1),
            "T_base_cam": T,
            "factory_color_K_npz": np.asarray(npz["factory_color_K"], dtype=np.float64)
            if "factory_color_K" in npz.files else None,
        }

    gr = cal.get("T_gripper_camera", {})
    gripper = None
    gs = str(gr.get("serial", ""))
    if gs in serial_to_idx and gr.get("label") in cal.get("camera_intrinsics", {}):
        gnpz = np.load(intr_dir / f"cam{serial_to_idx[gs]}.npz", allow_pickle=True)
        gi = cal["camera_intrinsics"][gr["label"]]
        gripper = {
            "idx": serial_to_idx[gs], "label": gr["label"], "serial": gs,
            "width": int(gnpz["color_w"]), "height": int(gnpz["color_h"]),
            "K": np.asarray(gi["K"], dtype=np.float64), "D": np.asarray(gi["D"], dtype=np.float64).reshape(-1),
            "T_flange_cam": np.asarray(gr["T_flange_cam"], dtype=np.float64),
            "pose_rule": "T_base_cam = FK_err(q) FK(q)^-1 F_recorded · T_flange_cam (robot_dh_errors, 촬영 순간 q 필요)",
        }
    out = {
        "schema": "cubeinhand_cameras_v1",
        "world_frame": "robot_base",
        "units": "m",
        "convention": "T_A_B maps points of frame B into frame A; T_base_cam = camera -> base",
        "source_calibration": str(cal_path),
        "source_calibration_sha256": sha256_file(cal_path),
        "source_dataset": str(ds_path),
        "method_row": row,
        "robot": cal.get("robot"),
        "cameras": cams,
        "gripper": gripper,
        "T_base_board": cal.get("T_base_board"),
        "board": board_cfg,
        "summary": {k: cal.get("summary", {}).get(k) for k in
                    ("all_cube_rmse_px", "joint_heldout_rms_mm", "joint_heldout_rms_deg", "camera_consistency_px")},
    }

    out_dir = args.out_dir or (REPO_ROOT / "data_cubeinhand" / "calib" / ds.get("name", ds_dir.name))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / A6_CAMERAS_JSON, out)
    save_json(out_dir / "T_R_Ci_all.json", {
        "world_frame": "robot_base",
        "note": "K 는 a6_cameras.json 의 K, 영상은 D 로 왜곡 보정 후에만 유효",
        "source_calibration": str(cal_path),
        "T_R_Ci": {k: v["T_base_cam"] for k, v in cams.items()},
    })
    save_json(out_dir / "device_map.json", {
        "serial_to_idx": {v["serial"]: int(k) for k, v in cams.items()},
        "_note": "cubeinhand 고정캠만. 번호는 Cube_in_hand device_map 그대로",
    })

    print(f"[OK] {out_dir}")
    print(f"     method={row}  source sha256={out['source_calibration_sha256'][:12]}")
    for k in sorted(cams, key=int):
        c = cams[k]
        print(f"  cam{k} {c['label']:7s} {c['serial']}  {c['width']}x{c['height']}  "
              f"fx={c['K'][0, 0]:.1f}  k1={c['D'][0]:+.3f}  pos_base_m={np.round(c['T_base_cam'][:3, 3], 3).tolist()}")
    for a, b in itertools.combinations(sorted(cams, key=int), 2):
        d = np.linalg.norm(cams[a]["T_base_cam"][:3, 3] - cams[b]["T_base_cam"][:3, 3])
        print(f"  baseline cam{a}-cam{b}: {1000 * d:.1f} mm")
    if gripper:
        print(f"  cam{gripper['idx']} {gripper['label']:7s} {gripper['serial']}  {gripper['width']}x{gripper['height']}  "
              f"fx={gripper['K'][0, 0]:.1f}  (그리퍼: 촬영 때 관절값으로 위치 계산)")
    print(f"  summary: {out['summary']}")


if __name__ == "__main__":
    main()
