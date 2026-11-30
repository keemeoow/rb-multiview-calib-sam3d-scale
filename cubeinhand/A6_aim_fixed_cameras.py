#!/usr/bin/env python3
"""
A6_aim_fixed_cameras.py — cih.py 촬영 전에 고정캠 3대 방향 맞추기 (로봇 이동 없음)

원리
  1) fit   : 큐브를 든 S1 시험 촬영본(fixed1·fixed2 가 큐브를 본 사진)에서
             T_base_board(바닥 보드 ↔ 로봇 base)와 T_flange_cube(파지)를 추정
             (base 쪽 = robot.json 의 pose, 보드 쪽 = 같은 사진의 보드·큐브 PnP)
  2) live  : 각 고정캠 실시간 영상에서 바닥 보드 PnP → 카메라 자세(base 기준)
             → capture_plan 의 S1 16자세(큐브 든 위치)·S2 15배치(테이블 위 큐브)를 영상에 투영
             초록 = 화면 안 + 큰 태그면이 카메라를 향함(검출 가능 예상), 노랑 = 화면 안이지만 면이 비스듬함,
             빨강 = 화면 밖 (가장자리에 화살표)
  3) check : 저장된 사진으로 2)의 예측 vs 실제 큐브 검출 비교 (도구 자체 검증)

한계: 로봇 팔·그리퍼에 의한 가림은 계산하지 않음. 보드가 움직이면 1)을 다시.

예)
PY=~/miniconda3/bin/python
$PY cubeinhand/A6_aim_fixed_cameras.py fit \
  --capture "/home/jysim/*jiwoo/Cube_in_hand Calibration/data/zeus_i611/1127_16:24_cube_1920x1080"
$PY cubeinhand/A6_aim_fixed_cameras.py live --ref data_cubeinhand/aim/1127_16:24_cube_1920x1080/aim_reference.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
from _a6_common import BoardDetector, PreviewWindow, inv_T, preview_scale_for, save_json  # noqa: E402

CIH_ROOT_DEFAULT = Path("/home/jysim/*jiwoo/Cube_in_hand Calibration")
CIH_REF_CAL_DEFAULT = Path("/home/jysim/*jiwoo/Cube_In_Hand_Calibration/results/zeus_i611/"
                           "1123_16:11_cube_1920x1080/with_s3_cube/calibration.json")
FIXED = ("fixed1", "fixed2", "fixed3")


def _cih_imports(cih_root: Path):
    sys.path.insert(0, str(cih_root))
    from cube_in_hand.core.apriltag_cube import AprilTagCubeTarget  # noqa
    from cube_in_hand.core.cube_config import load_cube_config_from_json_file  # noqa
    from cube_in_hand.robots.zeus import pose6_to_T  # noqa
    return AprilTagCubeTarget, load_cube_config_from_json_file, pose6_to_T


# ------------------------------------------------------------------ #
# SE(3) 평균
# ------------------------------------------------------------------ #

def mean_T(Ts: List[np.ndarray]) -> np.ndarray:
    Ts = np.asarray(Ts)
    t = np.median(Ts[:, :3, 3], axis=0)
    M = Ts[:, :3, :3].sum(axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return out


def rot_deg(A: np.ndarray, B: np.ndarray) -> float:
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def load_intrinsics(intr_dir: Path) -> Dict[str, dict]:
    dm = json.load(open(intr_dir / "device_map.json"))
    s2i = {str(k): int(v) for k, v in dm["serial_to_idx"].items()}
    out = {}
    for s, i in s2i.items():
        p = intr_dir / f"cam{i}.npz"
        if not p.is_file():
            continue
        d = np.load(p, allow_pickle=True)
        out[s] = {"idx": i, "K": np.asarray(d["color_K"], float), "D": np.asarray(d["color_D"], float).reshape(-1),
                  "is_gripper": bool(d["is_gripper"]) if "is_gripper" in d.files else False}
    return out


def board_pose(det: BoardDetector, bgr, K, D) -> Optional[np.ndarray]:
    img, obj = det.detect(bgr)
    if img is None or len(img) < 6:
        return None
    ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rv)[0]
    T[:3, 3] = tv.ravel()
    return T


# ------------------------------------------------------------------ #
# 1) fit
# ------------------------------------------------------------------ #

def cmd_fit(args) -> None:
    AprilTagCubeTarget, load_cube_cfg, pose6_to_T = _cih_imports(args.cih_root)
    cap = args.capture
    ds = json.load(open(cap / "dataset.json"))
    serials = ds["cameras"]["serials"]
    intr = load_intrinsics(cap / ds.get("intrinsics_dir", "intrinsics"))
    board_cfg = json.load(open(ds["board"]))
    det = BoardDetector(board_cfg)
    cube_cfg, _ = load_cube_cfg(ds["cube_config"])
    cube = AprilTagCubeTarget(cube_cfg)
    ref_cal = json.load(open(args.ref_calibration))
    X = np.asarray(ref_cal["T_flange_cube"], float).reshape(4, 4)     # 초기값 (파지는 기구적으로 거의 같음)

    pairs = []   # (T_base_flange, T_board_cube, view, cam)
    for vd in sorted((cap / "session1").glob("[0-9][0-9][0-9]")):
        rj = json.load(open(vd / "robot.json"))
        T_bf = pose6_to_T(rj["pose"])
        for lab in FIXED:
            p = vd / f"cam_{lab}.png"
            if not p.is_file():
                continue
            c = intr[serials[lab]]
            bgr = cv2.imread(str(p))
            T_cb = board_pose(det, bgr, c["K"], c["D"])
            ok, rv, tv, used = cube.solve_pnp_cube(bgr, c["K"], c["D"], min_markers=1)
            if T_cb is None or not ok or len(used) < 2:      # 태그 1장 PnP 는 뒤집힘 모호 → 제외
                continue
            T_cc = np.eye(4)
            T_cc[:3, :3] = cv2.Rodrigues(rv)[0]
            T_cc[:3, 3] = np.asarray(tv).ravel()
            pairs.append((T_bf, inv_T(T_cb) @ T_cc, vd.name, lab))
    if len(pairs) < 5:
        sys.exit(f"[ERR] 큐브·보드 동시 관측 {len(pairs)}개 (5개 이상 필요)")

    # T_base_flange · X = Y · T_board_cube  (X = T_flange_cube, Y = T_base_board) 번갈아 평균
    for _ in range(20):
        Y = mean_T([Tbf @ X @ inv_T(Tbc) for Tbf, Tbc, _, _ in pairs])
        X = mean_T([inv_T(Tbf) @ Y @ Tbc for Tbf, Tbc, _, _ in pairs])
    res = []
    for Tbf, Tbc, v, lab in pairs:
        A, B = Tbf @ X, Y @ Tbc
        res.append({"view": v, "cam": lab, "pos_mm": float(1000 * np.linalg.norm(A[:3, 3] - B[:3, 3])),
                    "rot_deg": rot_deg(A, B)})
    pos = np.array([r["pos_mm"] for r in res])
    print(f"[fit] 관측 {len(pairs)}개  큐브 위치 잔차 median {np.median(pos):.1f} mm / max {pos.max():.1f} mm")
    X0 = np.asarray(ref_cal["T_flange_cube"], float).reshape(4, 4)
    print(f"[fit] T_flange_cube vs 1123: {1000 * np.linalg.norm(X[:3, 3] - X0[:3, 3]):.1f} mm, {rot_deg(X, X0):.1f}°")
    if ref_cal.get("T_base_board") is not None:
        Y0 = np.asarray(ref_cal["T_base_board"], float).reshape(4, 4)
        print(f"[fit] T_base_board vs 1123: {1000 * np.linalg.norm(Y[:3, 3] - Y0[:3, 3]):.1f} mm, "
              f"{rot_deg(Y, Y0):.1f}°  (크면 보드가 옮겨진 것)")
    for lab in FIXED:
        n = sum(1 for r in res if r["cam"] == lab)
        print(f"[fit] {lab}: 큐브+보드 사용 시점 {n}")

    out_dir = args.out_dir or (REPO_ROOT / "data_cubeinhand" / "aim" / cap.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "aim_reference.json", {
        "schema": "cubeinhand_aim_reference_v1",
        "source_capture": str(cap),
        "T_base_board": Y, "T_flange_cube": X,
        "T_flange_cam": ref_cal.get("T_gripper_camera", {}).get("T_flange_cam"),
        "T_flange_cam_source": str(args.ref_calibration),
        "board": board_cfg, "cube_config": ds["cube_config"],
        "serials": serials, "intrinsics_dir": str(cap / ds.get("intrinsics_dir", "intrinsics")),
        "capture_plan": str(args.cih_root / "configs" / "capture_plan.json"),
        "fit_residuals": res,
    })
    print(f"[SAVE] {out_dir / 'aim_reference.json'}")


# ------------------------------------------------------------------ #
# 목표(계획된 큐브 위치) 투영
# ------------------------------------------------------------------ #

class Targets:
    def __init__(self, ref: dict, cih_root: Path):
        AprilTagCubeTarget, load_cube_cfg, pose6_to_T = _cih_imports(cih_root)
        cfg, _ = load_cube_cfg(ref["cube_config"])
        self.model = AprilTagCubeTarget(cfg).model
        # 모든 태그 (윗면 25 mm 태그 포함: 위에서 내려다보는 그리퍼캠은 주로 윗면 태그로 검출)
        self.big_ids = [int(m) for m in cfg.marker_ids]
        self.T_base_board = np.asarray(ref["T_base_board"], float)
        X = np.asarray(ref["T_flange_cube"], float)
        plan = json.load(open(ref["capture_plan"]))
        self.plan, self.pose6_to_T = plan, pose6_to_T
        self.items = []   # (tag, T_base_cube)
        for e in plan["session1"]:
            self.items.append((f"S1-{e['id']}", pose6_to_T(e["pose"]) @ X))
        for e in plan["session2"]:
            self.items.append((f"S2-{e['id']}", pose6_to_T(e["place_pose"]) @ X))
        self.T_flange_cam = None if ref.get("T_flange_cam") is None else np.asarray(ref["T_flange_cam"], float)
        det = BoardDetector(ref["board"])
        bo = det.all_obj.copy()
        bo[:, 1] *= det.y_scale
        self.board_obj = bo

    def board_visible(self, T_cam_base, K, D, wh, margin_px=20, max_angle_deg=75.0) -> int:
        """바닥 보드 내부 코너 중 화면 안 + 보드면이 카메라를 향하는 코너 수 (예측)."""
        w, h = wh
        T_cb = T_cam_base @ self.T_base_board
        n = T_cb[:3, 2]
        P = (T_cb[:3, :3] @ self.board_obj.T).T + T_cb[:3, 3]
        if P[:, 2].min() <= 0.05:
            P = P[P[:, 2] > 0.05]
        if len(P) == 0:
            return 0
        ctr = P.mean(axis=0)
        if abs(np.degrees(np.arccos(np.clip(abs(n @ (-ctr / np.linalg.norm(ctr))), -1, 1)))) > max_angle_deg:
            return 0
        uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, D)
        uv = uv.reshape(-1, 2)
        return int(((uv[:, 0] >= margin_px) & (uv[:, 0] <= w - margin_px) &
                    (uv[:, 1] >= margin_px) & (uv[:, 1] <= h - margin_px)).sum())

    def gripper_eval(self, K, D, wh) -> List[dict]:
        """그리퍼캠: S2 파킹(배치된 큐브 15 + 보드), S3 15자세(S2 첫 배치 큐브 + 보드). 고정캠과 무관."""
        if self.T_flange_cam is None:
            return []
        P = self.plan
        out = []
        T_park = self.pose6_to_T(P["session2_parameters"]["cam_pose_pose"]) @ self.T_flange_cam
        T_cam_base = inv_T(T_park)
        s2 = {t: T for t, T in self.items if t.startswith("S2")}
        for t, T in s2.items():
            e = self.evaluate(T_cam_base, K, D, wh, items=[(f"G-{t}", T)])[0]
            out.append(e)
        out.append({"tag": "G-S2-park-board", "board": self.board_visible(T_cam_base, K, D, wh)})
        k = int(P.get("session3_cube_placement_index", 0))
        T_cube3 = s2[f"S2-{P['session2'][k]['id']}"]
        for e3 in P["session3"]:
            T_cb = inv_T(self.pose6_to_T(e3["pose"]) @ self.T_flange_cam)
            out.append(self.evaluate(T_cb, K, D, wh, items=[(f"G-S3-{e3['id']}", T_cube3)])[0])
            out.append({"tag": f"G-S3-{e3['id']}-board", "board": self.board_visible(T_cb, K, D, wh)})
        return out

    def evaluate(self, T_cam_base: np.ndarray, K, D, wh, margin_px=40, max_angle_deg=65.0, items=None):
        w, h = wh
        out = []
        for tag, T_bc in (self.items if items is None else items):
            T_cc = T_cam_base @ T_bc
            ctr = T_cc[:3, 3]
            uv, _ = cv2.projectPoints(ctr.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)
            u, v = uv.ravel()
            infront = ctr[2] > 0.05
            inside = infront and margin_px <= u <= w - margin_px and margin_px <= v <= h - margin_px
            n_faces = 0
            for m in self.big_ids:
                T_cm = T_cc @ self.model.marker_pose_in_rig(m)
                n = T_cm[:3, 2]
                to_cam = -T_cm[:3, 3] / np.linalg.norm(T_cm[:3, 3])
                if np.degrees(np.arccos(np.clip(n @ to_cam, -1, 1))) < max_angle_deg:
                    n_faces += 1
            state = "ok" if (inside and n_faces >= 1) else ("oblique" if inside else "out")
            out.append({"tag": tag, "uv": (float(u), float(v)), "infront": bool(infront),
                        "state": state, "faces": n_faces, "depth_m": float(ctr[2])})
        return out


def summarize(ev, ascii_only: bool = False) -> str:
    s1 = [e for e in ev if e["tag"].startswith("S1")]
    s2 = [e for e in ev if e["tag"].startswith("S2")]
    f = lambda L: f"{sum(e['state'] == 'ok' for e in L)}/{len(L)}"  # noqa: E731
    if ascii_only:
        return f"S1 {f(s1)}  S2 {f(s2)}  (need ALL)"
    return f"S1 {f(s1)}  S2 {f(s2)}  (기준: 전부)"


def aim_hint(ev, wh, ascii_only: bool = False) -> str:
    """전체 목표(S1+S2) 범위의 중심이 화면 중심에서 벗어난 방향 → 카메라를 돌릴 방향.
    카메라를 위로 기울이면 영상 속 물체는 아래로 내려감."""
    pts = np.array([e["uv"] for e in ev if e["infront"]])
    if len(pts) == 0:
        return "no targets in front" if ascii_only else "목표가 카메라 뒤쪽"
    w, h = wh
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    cu, cv_ = (lo + hi) / 2
    du, dv = (cu - w / 2) / w, (cv_ - h / 2) / h
    parts = []
    if dv < -0.12:
        parts.append("tilt UP" if ascii_only else "위로 기울이기")
    elif dv > 0.12:
        parts.append("tilt DOWN" if ascii_only else "아래로 숙이기")
    if du < -0.12:
        parts.append("pan LEFT" if ascii_only else "왼쪽으로 돌리기")
    elif du > 0.12:
        parts.append("pan RIGHT" if ascii_only else "오른쪽으로 돌리기")
    span_u, span_v = (hi - lo) / np.array([w, h])
    if span_u > 0.85 or span_v > 0.85:
        parts.append("move back / zoom out" if ascii_only else "범위가 화면보다 큼 → 뒤로 빼기")
    if not parts:
        parts.append("centered" if ascii_only else "중앙 정렬됨")
    return ", ".join(parts) + (f"  (offset {du:+.2f}, {dv:+.2f})")


def draw(bgr, ev, title, board_n) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    col = {"ok": (0, 200, 0), "oblique": (0, 220, 255), "out": (0, 0, 255)}
    for e in ev:
        u, v = e["uv"]
        c = col[e["state"]]
        if e["state"] == "out" or not e["infront"]:
            if not e["infront"]:
                continue
            uc, vc = np.clip(u, 30, w - 30), np.clip(v, 30, h - 30)
            cv2.arrowedLine(img, (int(w / 2 + 0.85 * (uc - w / 2)), int(h / 2 + 0.85 * (vc - h / 2))),
                            (int(uc), int(vc)), c, 4, tipLength=0.4)
        else:
            mk = cv2.MARKER_CROSS if e["tag"].startswith("S1") else cv2.MARKER_SQUARE
            cv2.drawMarker(img, (int(u), int(v)), c, mk, 36, 4)
            cv2.putText(img, e["tag"][3:] if e["tag"].startswith("S1") else "p" + e["tag"][3:],
                        (int(u) + 14, int(v) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    lines = [title, summarize(ev, True) if ev else "board not found -> camera pose unknown",
             f"board corners {board_n}" + (" (need 6+)" if board_n < 6 else "")]
    if ev:
        lines.append(aim_hint(ev, (w, h), True))
    for k, t in enumerate(lines):
        y = 50 + 45 * k
        cv2.putText(img, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(img, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return img


def eval_image(bgr, ref, targets, det, c):
    T_cb = board_pose(det, bgr, c["K"], c["D"])
    img_pts, _ = det.detect(bgr)
    nb = 0 if img_pts is None else len(img_pts)
    if T_cb is None:
        return None, nb
    T_cam_base = T_cb @ inv_T(targets.T_base_board)
    return targets.evaluate(T_cam_base, c["K"], c["D"], (bgr.shape[1], bgr.shape[0])), nb


# ------------------------------------------------------------------ #
# 3) check — 저장 사진: 예측 vs 실제 검출
# ------------------------------------------------------------------ #

def cmd_check(args) -> None:
    AprilTagCubeTarget, load_cube_cfg, pose6_to_T = _cih_imports(args.cih_root)
    ref = json.load(open(args.ref))
    targets = Targets(ref, args.cih_root)
    det = BoardDetector(ref["board"])
    intr = load_intrinsics(Path(ref["intrinsics_dir"]))
    cfg, _ = load_cube_cfg(ref["cube_config"])
    cube = AprilTagCubeTarget(cfg)
    X = np.asarray(ref["T_flange_cube"], float)
    agree = total = 0
    for lab in FIXED:
        c = intr[ref["serials"][lab]]
        row = []
        for vd in sorted((args.capture / "session1").glob("[0-9][0-9][0-9]")):
            p = vd / f"cam_{lab}.png"
            if not p.is_file():
                continue
            bgr = cv2.imread(str(p))
            T_cb = board_pose(det, bgr, c["K"], c["D"])
            if T_cb is None:
                row.append(f"{vd.name}:보드X")
                continue
            T_bc = pose6_to_T(json.load(open(vd / "robot.json"))["pose"]) @ X   # 실제 촬영 자세
            targets_one = targets.items
            targets.items = [(vd.name, T_bc)]
            e = targets.evaluate(T_cb @ inv_T(targets.T_base_board), c["K"], c["D"], (bgr.shape[1], bgr.shape[0]))[0]
            targets.items = targets_one
            ok, _, _, used = cube.solve_pnp_cube(bgr, c["K"], c["D"], min_markers=1)
            seen = bool(ok)
            pred = e["state"] == "ok"
            agree += int(seen == pred)
            total += 1
            row.append(f"{vd.name}:{'예측O' if pred else '예측X'}/{'검출O' if seen else '검출X'}")
        print(f"{lab}: " + "  ".join(row))
    print(f"[check] 고정캠 예측·실제 일치 {agree}/{total}")

    # 그리퍼캠: 실제 촬영 자세(robot.json) + T_flange_cam 으로 예측 vs 실제 검출
    gs = ref["serials"].get("gripper")
    if targets.T_flange_cam is None or gs not in intr:
        print("[check] 그리퍼캠: T_flange_cam 또는 intrinsics 없음 → 생략")
        return
    c = intr[gs]
    T_fc = targets.T_flange_cam
    s2 = {t: T for t, T in targets.items if t.startswith("S2")}
    k = int(targets.plan.get("session3_cube_placement_index", 0))
    T_cube3 = s2[f"S2-{targets.plan['session2'][k]['id']}"]
    ga = gt = 0
    board_err = []
    for sess in ("session2", "session3"):
        row = []
        for vd in sorted((args.capture / sess).glob("[0-9][0-9][0-9]")):
            p = vd / "cam_gripper.png"
            if not p.is_file() or not (vd / "robot.json").is_file():
                continue
            bgr = cv2.imread(str(p))
            wh = (bgr.shape[1], bgr.shape[0])
            T_cam_base = inv_T(pose6_to_T(json.load(open(vd / "robot.json"))["pose"]) @ T_fc)
            T_cube = s2.get(f"S2-{vd.name}") if sess == "session2" else T_cube3
            if T_cube is None:
                continue
            e = targets.evaluate(T_cam_base, c["K"], c["D"], wh, items=[(vd.name, T_cube)])[0]
            ok, _, _, _ = cube.solve_pnp_cube(bgr, c["K"], c["D"], min_markers=1)
            nb_pred = targets.board_visible(T_cam_base, c["K"], c["D"], wh)
            img_pts, _ = det.detect(bgr)
            nb = 0 if img_pts is None else len(img_pts)
            board_err.append((nb_pred, nb))
            pred, seen = e["state"] == "ok", bool(ok)
            ga += int(pred == seen)
            gt += 1
            row.append(f"{vd.name}:{'O' if pred else 'X'}/{'O' if seen else 'X'} b{nb_pred}/{nb}")
        print(f"gripper {sess} (큐브 예측/검출, 보드 예측/검출 코너): " + "  ".join(row))
    print(f"[check] 그리퍼캠 큐브 예측·실제 일치 {ga}/{gt}")


# ------------------------------------------------------------------ #
# 2) live
# ------------------------------------------------------------------ #

def cmd_live(args):
    import pyrealsense2 as rs
    args._result = {}
    ref = json.load(open(args.ref))
    targets = Targets(ref, args.cih_root)
    det = BoardDetector(ref["board"])
    intr = load_intrinsics(Path(ref["intrinsics_dir"]))
    labels = [l for l in FIXED if not args.cams or l in args.cams.split(",")]

    connected = {d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()}
    pipes = {}
    try:
        for lab in labels:
            s = ref["serials"][lab]
            if s not in connected:
                print(f"[WARN] {lab} ({s}) 연결 안 됨")
                continue
            last = None
            for attempt in range(4):
                p, cfg = rs.pipeline(), rs.config()
                cfg.enable_device(s)
                cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, args.fps)
                try:
                    p.start(cfg)
                    last = None
                    break
                except RuntimeError as exc:
                    last = exc
                    print(f"[WARN] {lab} 시작 실패 ({exc}) — 재시도 {attempt + 1}/3", flush=True)
                    time.sleep(2.0 * (attempt + 1))
            if last is not None:
                raise RuntimeError(
                    f"{lab} ({s}) 시작 실패: {last}. 다른 프로그램(cih.py capture, realsense-viewer, "
                    f"다른 live/gate, A6_Step1)이 카메라를 쓰는 중인지 확인 → 종료 후 다시") from last
            pipes[lab] = p
            print(f"[INFO] {lab} {s} started")
        if not pipes:
            sys.exit("[ERR] 카메라 없음")
        latest: Dict[str, np.ndarray] = {}
        t_end = time.time() + 4.0
        while args.once and time.time() < t_end or len(latest) < len(pipes):
            for lab, p in pipes.items():
                fs = p.poll_for_frames()
                if fs and fs.get_color_frame():
                    latest[lab] = np.asanyarray(fs.get_color_frame().get_data()).copy()
            time.sleep(0.01)
            if args.once and len(latest) == len(pipes) and time.time() >= t_end:
                break

        if args.show:
            win = PreviewWindow("aim")
            print("q/ESC = 종료, s = 화면 저장, f = 전체화면")
        last_eval = 0.0
        panels: Dict[str, np.ndarray] = {}
        while True:
            for lab, p in pipes.items():
                fs = p.poll_for_frames()
                if fs and fs.get_color_frame():
                    latest[lab] = np.asanyarray(fs.get_color_frame().get_data()).copy()
            if time.time() - last_eval >= args.period_s or args.once:
                last_eval = time.time()
                for lab in pipes:
                    c = intr[ref["serials"][lab]]
                    ev, nb = eval_image(latest[lab], ref, targets, det, c)
                    panels[lab] = draw(latest[lab], ev or [], lab, nb)
                    if args.once:
                        args._result[lab] = {
                            "board_corners": int(nb),
                            "board_found": ev is not None,
                            "s1_ok": sum(e["state"] == "ok" for e in (ev or []) if e["tag"].startswith("S1")),
                            "s1_total": sum(1 for e in targets.items if e[0].startswith("S1")),
                            "s2_ok": sum(e["state"] == "ok" for e in (ev or []) if e["tag"].startswith("S2")),
                            "s2_total": sum(1 for e in targets.items if e[0].startswith("S2")),
                            "missing": [e["tag"] for e in (ev or []) if e["state"] != "ok"],
                            "hint": aim_hint(ev, (latest[lab].shape[1], latest[lab].shape[0])) if ev else "",
                        }
                        print(f"{lab}: board {nb} 코너  " + (summarize(ev) if ev else "보드 미검출"))
                        if ev:
                            outs = [e["tag"] for e in ev if e["state"] != "ok"]
                            print(f"    미달: {', '.join(outs) if outs else '없음'}")
                            print(f"    방향: {aim_hint(ev, (latest[lab].shape[1], latest[lab].shape[0]))}")
            if args.once:
                if args.save:
                    Path(args.save).mkdir(parents=True, exist_ok=True)
                    for lab, im in panels.items():
                        cv2.imwrite(str(Path(args.save) / f"aim_{lab}.jpg"), cv2.resize(im, (960, 540)))
                missing_cams = [l for l in labels if l not in pipes]
                for l in missing_cams:
                    args._result[l] = {"connected": False}
                return args._result
            if args.show and panels:
                ims = [panels.get(l, np.zeros((1080, 1920, 3), np.uint8)) for l in labels]
                if len(ims) == 1:
                    grid = ims[0]                      # 카메라 1대만: 화면 가득
                else:
                    while len(ims) < 4:
                        ims.append(np.zeros((1080, 1920, 3), np.uint8))
                    grid = np.vstack([np.hstack(ims[0:2]), np.hstack(ims[2:4])])
                sc = preview_scale_for((grid.shape[1], grid.shape[0]), args.preview_scale)
                if sc < 1:
                    grid = cv2.resize(grid, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                k = win.show(grid)
                time.sleep(0.02)
                if k in (27, ord("q")):
                    return
                if k == ord("s"):
                    fn = f"aim_{time.strftime('%H%M%S')}.jpg"
                    cv2.imwrite(fn, grid)
                    print(f"[SAVE] {fn}")
            else:
                time.sleep(0.03)
    finally:
        for p in pipes.values():
            try:
                p.stop()
            except Exception:
                pass
        if args.show:
            cv2.destroyAllWindows()


# ------------------------------------------------------------------ #
# gate — cih.py 촬영 전 자동 검사 (A6_cih_round.py 가 매번 호출)
# ------------------------------------------------------------------ #

GATE_DEFAULTS = {"min_s1": -1, "min_s2": -1, "min_board": 6}   # -1 = 전부 (기본: 모든 카메라가 모든 목표)


def gripper_summary(ref: dict, cih_root: Path, min_board: int) -> dict:
    """그리퍼캠 예측 (카메라 연결 불필요): 큐브 목표 전부 + 보드 코너 min_board 이상."""
    targets = Targets(ref, cih_root)
    intr = load_intrinsics(Path(ref["intrinsics_dir"]))
    gs = ref["serials"].get("gripper")
    if targets.T_flange_cam is None or gs not in intr:
        return {"available": False}
    c = intr[gs]
    ev = targets.gripper_eval(c["K"], c["D"], (1920, 1080))
    cubes = [e for e in ev if "state" in e]
    boards = [e for e in ev if "board" in e]
    return {"available": True,
            "cube_ok": sum(e["state"] == "ok" for e in cubes), "cube_total": len(cubes),
            "cube_missing": [e["tag"] for e in cubes if e["state"] != "ok"],
            "board_ok": sum(e["board"] >= min_board for e in boards), "board_total": len(boards),
            "board_missing": [f"{e['tag']}({e['board']})" for e in boards if e["board"] < min_board]}


def run_gate(ref_path: Path, cih_root: Path = CIH_ROOT_DEFAULT, min_s1: int = GATE_DEFAULTS["min_s1"],
             min_s2: int = GATE_DEFAULTS["min_s2"], min_board: int = GATE_DEFAULTS["min_board"],
             save_dir: Optional[Path] = None):
    """모든 카메라 판정: 고정캠 3대(실시간) + 그리퍼캠(로봇 자세·장착값 계산). 반환 (통과, 결과, 실패 사유)."""
    ns = argparse.Namespace(ref=Path(ref_path), cih_root=cih_root, cams="", fps=6, period_s=0.5,
                            show=False, preview_scale=0.45, once=True, save=str(save_dir) if save_dir else "")
    res = cmd_live(ns) or {}
    fails = []
    for lab in FIXED:
        r = res.get(lab)
        if r is None or r.get("connected") is False:
            fails.append(f"{lab}: 연결 안 됨")
            continue
        if not r["board_found"] or r["board_corners"] < min_board:
            fails.append(f"{lab}: 바닥 보드 코너 {r['board_corners']} < {min_board}")
            continue
        n1 = r["s1_total"] if min_s1 < 0 else min_s1
        n2 = r["s2_total"] if min_s2 < 0 else min_s2
        if r["s1_ok"] < n1:
            fails.append(f"{lab}: S1 {r['s1_ok']}/{r['s1_total']} < {n1} → {r['hint']}")
        if r["s2_ok"] < n2:
            fails.append(f"{lab}: S2 {r['s2_ok']}/{r['s2_total']} < {n2} → {r['hint']}")
    g = gripper_summary(json.load(open(ref_path)), cih_root, min_board)
    res["gripper"] = g
    if not g.get("available"):
        fails.append("gripper: T_flange_cam 없음 → fit 다시 (aim_reference 갱신)")
    else:
        print(f"gripper: 큐브 {g['cube_ok']}/{g['cube_total']}  보드 {g['board_ok']}/{g['board_total']} "
              f"(로봇 자세·장착값 계산, 고정캠 조준과 무관)")
        # 그리퍼캠의 큐브 시야는 계획 자세·장착값만으로 정해짐 (고정캠 조준·보드 위치와 무관).
        # 현재 계획에서 G-S3-000 은 원래 안 보임 (1123 실제 촬영에서도 미검출) → 그 외가 빠지면 실패.
        by_design = {"G-S3-000"}
        extra = [t for t in g["cube_missing"] if t not in by_design]
        if extra:
            fails.append(f"gripper: 큐브 미달 {extra} → 그리퍼캠 장착 변경? (T_flange_cam 재추정 필요)")
        elif g["cube_missing"]:
            print(f"gripper: {g['cube_missing']} 는 계획 자세상 원래 안 보임 (조준으로 바뀌지 않음)")
        if g["board_ok"] < g["board_total"]:
            fails.append(f"gripper: 보드 {g['board_ok']}/{g['board_total']} 미달 {g['board_missing']}"
                         " → 바닥 보드 위치 확인")
    return (not fails), res, fails


def cmd_gate(args) -> None:
    ok, res, fails = run_gate(args.ref, args.cih_root, args.min_s1, args.min_s2, args.min_board,
                              args.save or None)
    print("[gate] 통과" if ok else "[gate] 미달\n  " + "\n  ".join(fails))
    sys.exit(0 if ok else 2)


def latest_reference(root: Path = REPO_ROOT / "data_cubeinhand" / "aim") -> Optional[Path]:
    refs = sorted(root.glob("*/aim_reference.json"), key=lambda p: p.stat().st_mtime)
    return refs[-1] if refs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cih_root", type=Path, default=CIH_ROOT_DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--capture", type=Path, required=True, help="S1 이 저장된 cih 촬영 폴더 (dataset.json 포함)")
    f.add_argument("--ref_calibration", type=Path, default=CIH_REF_CAL_DEFAULT, help="T_flange_cube 초기값")
    f.add_argument("--out_dir", type=Path, default=None)
    c = sub.add_parser("check")
    c.add_argument("--ref", type=Path, required=True)
    c.add_argument("--capture", type=Path, required=True)
    l = sub.add_parser("live")
    l.add_argument("--ref", type=Path, required=True)
    l.add_argument("--cams", default="", help="예: fixed3 (기본 3대)")
    l.add_argument("--fps", type=int, default=6)
    l.add_argument("--period_s", type=float, default=0.5, help="판정 갱신 주기")
    l.add_argument("--show", action="store_true")
    l.add_argument("--preview_scale", type=float, default=0.0, help="0 = 화면(1920x1080)에 맞춤")
    l.add_argument("--once", action="store_true", help="화면 없이 1회 판정 출력")
    l.add_argument("--save", default="", help="--once 때 판정 이미지 저장 폴더")
    g = sub.add_parser("gate", help="1회 판정 후 기준 미달이면 종료코드 2")
    g.add_argument("--ref", type=Path, required=True)
    g.add_argument("--min_s1", type=int, default=GATE_DEFAULTS["min_s1"])
    g.add_argument("--min_s2", type=int, default=GATE_DEFAULTS["min_s2"])
    g.add_argument("--min_board", type=int, default=GATE_DEFAULTS["min_board"])
    g.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()
    {"fit": cmd_fit, "check": cmd_check, "live": cmd_live, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
