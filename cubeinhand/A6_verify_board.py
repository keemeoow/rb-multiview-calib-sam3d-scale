#!/usr/bin/env python3
"""
A6_verify_board.py — 바닥 ChArUco 보드 재투영으로 ①(변환)·③(왜곡 보정)과 카메라 이동 여부 확인

보드 코너 예측 = K · [inv(T_base_cam) · T_base_board] · 보드점   (A6 결과만 사용, 영상에서 다시 풀지 않음)
검출 코너와의 거리(px)를 카메라별로 출력.

모드
  --cih_images DIR [DIR ...]   Cube_in_hand 촬영 폴더 (cam_fixed1.png ...) — 캘리브 당시 영상
  --capture_dir DIR            A6_Step1 촬영 폴더 (cam{i}_rgb.png = 보정 후, raw/cam{i}_rgb_raw.png = 원본)
  --selftest_depth             depth 재격자화 합성 데이터 검사

열 설명
  raw+KD      원본 영상 + K, D            (A6 계산과 같은 모델; 기준값)
  raw+K       원본 영상 + K, 왜곡 무시     (기존 파이프라인처럼 D 를 버렸을 때의 오차)
  undist+K    왜곡 보정 영상 + 핀홀 K      (cubeinhand 가 Obj_Step2/3/5 에 넘기는 영상)
  → undist+K ≈ raw+KD 이면 ③ 정상, 둘 다 작으면 ① 방향·번호 정상, 큰 값이면 카메라 이동 의심

예)
python cubeinhand/A6_verify_board.py --calib_dir data_cubeinhand/calib/1123_16:11_cube_1920x1080 \
  --cih_images "/home/jysim/*jiwoo/Cube_In_Hand_Calibration/data/zeus_i611/1123_16:11_cube_1920x1080/session2/000"
python cubeinhand/A6_verify_board.py --calib_dir data_cubeinhand/calib/1123_16:11_cube_1920x1080 --capture_dir data_cubeinhand/capture_obj_set1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _a6_common import (BoardDetector, board_reprojection, depth_regrid_maps,  # noqa: E402
                        load_a6_calib, regrid_depth, save_json, undistort_maps, undistort_rgb)


def _fmt(r):
    return "      -      " if r is None else f"{r['median_px']:6.2f}/{r['rms_px']:6.2f}"


def check_images(a6: dict, items, warn_px: float):
    """items: [(tag, cam_idx, raw_bgr or None, undist_bgr or None)]"""
    det = BoardDetector(a6["board"])
    T_bb = a6["T_base_board"]
    rows = []
    print(f"{'image':28s} {'cam':5s} {'n':>4s}  {'raw+KD':>13s}  {'raw+K':>13s}  {'undist+K':>13s}   (median/rms px)")
    for tag, ci, raw, und in items:
        c = a6["cameras"][ci]
        r_kd = r_k = r_u = None
        if raw is not None:
            r_kd = board_reprojection(raw, det, T_bb, c["T_base_cam"], c["K"], c["D"])
            r_k = board_reprojection(raw, det, T_bb, c["T_base_cam"], c["K"], None)
            if und is None:
                und = undistort_rgb(raw, undistort_maps(c["K"], c["D"], (raw.shape[1], raw.shape[0])))
        if und is not None:
            r_u = board_reprojection(und, det, T_bb, c["T_base_cam"], c["K"], None)
        n = max([r["n_corners"] for r in (r_kd, r_u) if r] or [0])
        flag = ""
        ref = r_u or r_kd
        if ref is not None and ref["median_px"] > warn_px:
            flag = f"  >>> median > {warn_px} px: 카메라 이동/보드 이동 의심"
        print(f"{tag:28s} cam{ci:<2d} {n:4d}  {_fmt(r_kd)}  {_fmt(r_k)}  {_fmt(r_u)}{flag}")
        rows.append({"image": tag, "cam": ci, "raw_KD": r_kd, "raw_K_no_dist": r_k, "undist_K": r_u})
    return rows


def selftest_depth() -> None:
    """평면 장면: 공장 K 로 만든 aligned depth → 새 K 격자로 옮긴 뒤 역투영 점이 같은 평면에 있는지."""
    w, h = 1920, 1080
    K_fac = np.array([[1373.4, 0, 976.3], [0, 1369.8, 549.3], [0, 0, 1]])
    K_new = np.array([[1368.5, 0, 977.9], [0, 1368.7, 552.3], [0, 0, 1]])
    n = np.array([0.1, -0.2, 1.0]); n /= np.linalg.norm(n); d0 = 0.9   # 평면 n·X = d0
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))

    def plane_depth(K):
        x = (u - K[0, 2]) / K[0, 0]; y = (v - K[1, 2]) / K[1, 1]
        return d0 / (n[0] * x + n[1] * y + n[2])        # Z (m)

    depth_fac_mm = np.round(plane_depth(K_fac) * 1000).astype(np.uint16)
    out = regrid_depth(depth_fac_mm, depth_regrid_maps(K_new, (w, h), K_fac, None)).astype(np.float64) / 1000
    valid = out > 0
    x = (u - K_new[0, 2]) / K_new[0, 0]; y = (v - K_new[1, 2]) / K_new[1, 1]
    P = np.stack([x * out, y * out, out], axis=-1)[valid]
    resid_mm = np.abs(P @ n - d0) * 1000
    naive = depth_fac_mm.astype(np.float64) / 1000          # 재격자화 없이 새 K 로 역투영했을 때
    Pn = np.stack([x * naive, y * naive, naive], axis=-1).reshape(-1, 3)
    resid_naive_mm = np.abs(Pn @ n - d0) * 1000
    print(f"[selftest_depth] valid {valid.mean() * 100:.1f}%  plane residual  "
          f"regrid: median {np.median(resid_mm):.3f} / max {resid_mm.max():.3f} mm   "
          f"no-regrid: median {np.median(resid_naive_mm):.3f} / max {resid_naive_mm.max():.3f} mm")
    if np.median(resid_mm) > 0.6 or resid_mm.max() > 3.0:
        sys.exit("[selftest_depth] FAIL")
    print("[selftest_depth] OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib_dir", type=Path)
    ap.add_argument("--cih_images", type=Path, nargs="*", default=[])
    ap.add_argument("--capture_dir", type=Path, default=None)
    ap.add_argument("--warn_px", type=float, default=3.0)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--selftest_depth", action="store_true")
    args = ap.parse_args()

    if args.selftest_depth:
        selftest_depth()
    if not args.cih_images and args.capture_dir is None:
        return
    if args.calib_dir is None:
        sys.exit("[ERR] --calib_dir 필요")
    a6 = load_a6_calib(args.calib_dir)
    if a6.get("board") is None or a6.get("T_base_board") is None:
        sys.exit("[ERR] a6_cameras.json 에 board / T_base_board 없음")

    items = []
    for d in args.cih_images:
        for ci, c in sorted(a6["cameras"].items()):
            p = d / f"cam_{c['label']}.png"
            if p.is_file():
                items.append((f"{d.parent.name}/{d.name}", ci, cv2.imread(str(p)), None))
    if args.capture_dir is not None:
        for ci in sorted(a6["cameras"]):
            pu = args.capture_dir / f"cam{ci}_rgb.png"
            pr = args.capture_dir / "raw" / f"cam{ci}_rgb_raw.png"
            raw = cv2.imread(str(pr)) if pr.is_file() else None
            und = cv2.imread(str(pu)) if pu.is_file() else None
            if raw is not None or und is not None:
                items.append((args.capture_dir.name, ci, raw, und))
    if not items:
        sys.exit("[ERR] 검사할 영상 없음")
    rows = check_images(a6, items, args.warn_px)
    out_json = args.out_json or (args.capture_dir / "board_check.json" if args.capture_dir else None)
    if out_json:
        save_json(out_json, {"calib_dir": str(args.calib_dir), "rows": rows})
        print(f"[SAVE] {out_json}")


if __name__ == "__main__":
    main()
