#!/usr/bin/env python3
"""
A6_board_place_check.py — 바닥 보드를 기준 회차(예: 1127_16:59)와 같은 자리에 다시 놓기 (그리퍼캠 실시간, 로봇 이동 없음)

로봇은 S2 파킹 자세 [36.48, 14.59, -95.20, 3.08, -80.23, -113.78] 에 그대로 둔다.
기준 회차의 파킹 그리퍼 사진으로 '파킹 그리퍼캠의 base 자세' = T_base_board(기준) · inv(T_cam_board(기준 사진)) 를 얻고,
실시간 영상의 보드 자세를 base 로 옮겨 기준 T_base_board 와의 차이를 표시 (FK·장착값 불필요, 같은 관절값 전제).

방향 (base, z 위):  +x = fixed1 에서 멀어지는 쪽(로봇 쪽),  +y = fixed2 쪽,  yaw + = 위에서 볼 때 반시계
표시 = 보드를 '움직여야 할' 양 (현재 → 기준).

예)
PY=~/miniconda3/bin/python
$PY cubeinhand/A6_board_place_check.py --show                        # 실시간 (q 종료)
$PY cubeinhand/A6_board_place_check.py --image <cam_gripper.png>      # 저장 사진 1장
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CIH = Path("/home/jysim/*jiwoo/Cube_in_hand Calibration")
GRIPPER_SERIAL = "752112070297"


def make_detector(cfg):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary_name"]))
    n = (cfg["squares_x"] * cfg["squares_y"]) // 2
    board = cv2.aruco.CharucoBoard((cfg["squares_x"], cfg["squares_y"]), cfg["square_length_m"], cfg["marker_length_m"],
                                   d, np.arange(cfg["marker_id_start"], cfg["marker_id_start"] + n))
    board.setLegacyPattern(bool(cfg.get("legacy_pattern", False)))
    return board, cv2.aruco.CharucoDetector(board)


def board_pose(bgr, board, det, K, D, min_corners=6):
    cc, ci, _, _ = det.detectBoard(bgr)
    if ci is None or len(ci) < min_corners:
        return None, 0 if ci is None else len(ci)
    obj = board.getChessboardCorners()[ci.ravel()]
    ok, r, t = cv2.solvePnP(obj, cc, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, len(ci)
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r)[0]; T[:3, 3] = t.ravel()
    return T, len(ci)


def delta(T_now, T_ref):
    """보드를 움직여야 할 양 (현재 → 기준): dx, dy (mm), dyaw (deg)."""
    d = (T_ref[:3, 3] - T_now[:3, 3]) * 1000
    R = T_ref[:3, :3] @ T_now[:3, :3].T          # base 좌표계에서 현재 → 기준 회전 (보드 z 는 아래 방향이라 보드 좌표계 yaw 와 부호 반대)
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return d, yaw


def describe(d, yaw):
    sx = "로봇 쪽(fixed1 에서 멀리)" if d[0] > 0 else "fixed1 쪽"
    sy = "fixed2 쪽" if d[1] > 0 else "fixed3 쪽"
    sr = "반시계" if yaw > 0 else "시계"
    return (f"x {abs(d[0]):5.1f} mm {sx} | y {abs(d[1]):5.1f} mm {sy} | 회전 {abs(yaw):4.1f}° {sr} (위에서)"
            f" | 거리 {np.hypot(d[0], d[1]):5.1f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref_round", default="1127_16:59_cube_1920x1080")
    ap.add_argument("--ref_views", default="000,005,010", help="기준 회차 session2 파킹 사진 번호")
    ap.add_argument("--image", type=Path, default=None, help="실시간 대신 저장 사진")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--ok_mm", type=float, default=3.0)
    ap.add_argument("--ok_deg", type=float, default=1.0)
    args = ap.parse_args()

    cal = json.load(open(CIH / "results" / "zeus_i611" / args.ref_round / "calibration.json"))
    cfg = json.load(open(CIH / "configs" / "targets" / "charuco_boards" / "table_board_1104_id0.json"))
    board, det = make_detector(cfg)
    K = np.asarray(cal["camera_intrinsics"]["gripper"]["K"], float)
    D = np.asarray(cal["camera_intrinsics"]["gripper"]["D"], float)
    T_bb = np.asarray(cal["T_base_board"], float)

    # 파킹 그리퍼캠 base 자세 (기준 사진 여러 장 평균 위치, 첫 장 회전)
    Tbcs = []
    for v in args.ref_views.split(","):
        img = cv2.imread(str(CIH / "data" / "zeus_i611" / args.ref_round / "session2" / v / "cam_gripper.png"))
        T, n = board_pose(img, board, det, K, D)
        if T is not None:
            Tbcs.append(T_bb @ np.linalg.inv(T))
    if not Tbcs:
        raise SystemExit("[ERR] 기준 파킹 사진에서 보드 검출 실패")
    T_bc = Tbcs[0].copy(); T_bc[:3, 3] = np.mean([t[:3, 3] for t in Tbcs], 0)
    spread = max(np.linalg.norm(t[:3, 3] - T_bc[:3, 3]) for t in Tbcs) * 1000
    print(f"[기준] {args.ref_round} 파킹 사진 {len(Tbcs)}장, 그리퍼캠 위치 흩어짐 {spread:.2f} mm")

    def evaluate(bgr):
        T, n = board_pose(bgr, board, det, K, D)
        if T is None:
            return None, n, "보드 미검출"
        d, yaw = delta(T_bc @ T, T_bb)
        ok = np.hypot(d[0], d[1]) <= args.ok_mm and abs(yaw) <= args.ok_deg
        return ok, n, describe(d, yaw)

    if args.image is not None:
        ok, n, msg = evaluate(cv2.imread(str(args.image)))
        print(f"[{args.image}] 코너 {n}: 움직일 양 → {msg}  {'OK' if ok else ''}")
        return

    import pyrealsense2 as rs
    pipe, conf = rs.pipeline(), rs.config()
    conf.enable_device(GRIPPER_SERIAL)
    conf.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 15)
    pipe.start(conf)
    print("로봇은 S2 파킹 자세에 그대로. 보드를 옮기며 확인, q 종료")
    try:
        k = 0
        while True:
            bgr = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data())
            ok, n, msg = evaluate(bgr)
            k += 1
            if k % 5 == 0:
                print(f"코너 {n:2d}: {msg}  {'<<< OK' if ok else ''}", flush=True)
            if args.show:
                vis = cv2.resize(bgr, (960, 540))
                col = (0, 200, 0) if ok else (0, 0, 255)
                cv2.putText(vis, "OK" if ok else "MOVE", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
                cv2.imshow("board place (gripper, parking)", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
