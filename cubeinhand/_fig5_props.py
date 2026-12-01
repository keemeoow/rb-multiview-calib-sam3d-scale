"""
_fig5_props.py — 그림 ⑤ 3인칭 sim 장면 소품 (순수 numpy): Zeus i611 단순 형상 로봇, 카메라(D435 모양) + 삼각대, 테이블, 바닥, 가상 카메라

로봇: Zeus i611 공칭 DH (Cube_in_hand cube_in_hand/robots/kinematics.py 'zeus_i611' 와 같은 값) + 촬영 때 관절값
      (capture_obj_<set>/robot_state.json 'before') → 관절 위치. 2026-12-01 확인: 플랜지 FK = 컨트롤러 기록 (−80.8, 271.0, 603.4 mm).
      형상은 실물 CAD 가 없어 원기둥으로 만든 단순 형상 (관절 위치·자세만 실제와 같음).
카메라: cameras.yaml 의 T_world_cam (실측 캘리브레이션). 고정캠 = 삼각대, cam4 = 그리퍼 장착.
테이블 판 범위는 그림용 (카메라 삼각대가 테이블 밖에 서도록 정함), 높이 = 패키지 테이블 윗면.
"""
from __future__ import annotations

import numpy as np

DH_A = (0.0, 0.490253, 0.0, 0.0, 0.0, 0.0)
DH_D = (0.139918, 0.0, 0.000001689, 0.3705, 0.099998, 0.070082)
DH_ALPHA = np.radians([90.0, 0.0, 90.0, -90.0, 90.0, 0.0])
DH_OFF = np.radians([90.0, 90.0, 90.0, 0.0, 0.0, 0.0])

BLUE = (0.10, 0.32, 0.72)
SILVER = (0.80, 0.81, 0.83)
DARK = (0.16, 0.16, 0.17)
CAM = (0.20, 0.20, 0.22)
TABLE = (0.40, 0.40, 0.42)          # 회색 테이블 (두 세트 같은 색, 렌더 후 실제 set3 테이블 회색과 비슷)
FLOOR = (0.26, 0.26, 0.27)
TABLE_XY = ((-0.95, 0.25), (-0.20, 0.90))
LEG_H = 0.74


def zeus_frames(q_deg):
    T = np.eye(4); out = [T.copy()]
    for i, q in enumerate(np.radians(q_deg)):
        th = q + DH_OFF[i]
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(DH_ALPHA[i]), np.sin(DH_ALPHA[i])
        A = np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st],
                      [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
        T = T @ A; out.append(T.copy())
    return out


def frame_z(p, z):
    """원점 p, 국소 z = 단위벡터 z 인 4×4."""
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.95 else np.cross([1.0, 0, 0], z)
    x /= np.linalg.norm(x); y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, p
    return T


def cyl(p0, p1, r, col):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return {"kind": "cyl", "T": frame_z((p0 + p1) / 2, p1 - p0), "r": r, "h": float(np.linalg.norm(p1 - p0)), "col": col}


def cyl_axis(c, z, h, r, col):
    z = np.asarray(z, float) / np.linalg.norm(z)
    return cyl(np.asarray(c) - z * h / 2, np.asarray(c) + z * h / 2, r, col)


def box(T, sx, sy, sz, col):
    return {"kind": "box", "T": np.asarray(T, float), "size": (sx, sy, sz), "col": col}


def sphere(c, r, col):
    T = np.eye(4); T[:3, 3] = c
    return {"kind": "sphere", "T": T, "r": r, "col": col}


def robot_props(q_deg, z_top):
    F = zeus_frames(q_deg)
    o = [f[:3, 3] for f in F]; zax = [f[:3, 2] for f in F]
    P = []
    P.append(box(frame_z([0, 0, (z_top + 0.0) / 2], [0, 0, 1]), 0.34, 0.34, abs(z_top), DARK))           # 받침판 (테이블 → base)
    P.append(cyl([0, 0, 0], [0, 0, 0.07], 0.085, SILVER))                                                   # base
    P.append(cyl([0, 0, 0.07], [0, 0, 0.14], 0.07, BLUE))                                                  # J1
    P.append(cyl_axis(o[1], zax[1], 0.17, 0.075, BLUE))                                                     # J2
    P.append(cyl(o[1], o[2], 0.052, SILVER))                                                               # 위팔
    P.append(cyl_axis(o[2], zax[2], 0.14, 0.062, BLUE))                                                     # J3
    P.append(cyl(o[3], o[4], 0.044, SILVER))                                                               # 아래팔
    P.append(cyl_axis(o[4], zax[4], 0.11, 0.048, BLUE))                                                     # J5
    P.append(cyl(o[4], o[5], 0.040, SILVER))
    P.append(cyl_axis(o[5], zax[5], 0.09, 0.042, BLUE))                                                     # J6
    P.append(cyl(o[5], o[6], 0.036, SILVER))
    # 그리퍼: 플랜지에서 z6 방향
    Tg = F[6].copy(); Tg[:3, 3] = o[6] + zax[6] * 0.04
    P.append(box(Tg, 0.075, 0.045, 0.08, DARK))
    for s in (-1, 1):
        Tf = F[6].copy(); Tf[:3, 3] = o[6] + zax[6] * 0.11 + F[6][:3, 0] * s * 0.022
        P.append(box(Tf, 0.012, 0.03, 0.06, DARK))
    return P, F


def camera_props(cams, z_floor, fixed_tripod=True):
    P = []
    for cid, c in cams.items():
        T = np.asarray(c["T_world_cam_opencv"], float)
        P.append(box(T, 0.090, 0.025, 0.025, CAM))                                                            # D435 몸통 (x 가로, z 광축)
        for s in (-1, 1):                                                                                     # 렌즈 2개 (앞면)
            p = T[:3, 3] + T[:3, 2] * 0.0135 + T[:3, 0] * s * 0.025
            P.append(cyl_axis(p, T[:3, 2], 0.004, 0.007, (0.02, 0.02, 0.02)))
        if fixed_tripod and c.get("label") != "gripper" and cid != "cam4":
            top = T[:3, 3] - np.array([0, 0, 0.03]); mid = np.r_[top[:2], top[2] - 0.22]
            P.append(cyl(top, mid, 0.012, DARK))
            for k in range(3):
                a = np.radians(90 + 120 * k)
                foot = np.r_[mid[0] + 0.28 * np.cos(a), mid[1] + 0.28 * np.sin(a), z_floor]
                P.append(cyl(mid, foot, 0.008, DARK))
    return P


def table_props(z_top):
    (x0, x1), (y0, y1) = TABLE_XY
    th = 0.03
    T = np.eye(4); T[:3, 3] = [(x0 + x1) / 2, (y0 + y1) / 2, z_top - th / 2]
    P = [box(T, x1 - x0, y1 - y0, th, TABLE)]
    for x in (x0 + 0.04, x1 - 0.04):
        for y in (y0 + 0.04, y1 - 0.04):
            P.append(cyl([x, y, z_top - LEG_H], [x, y, z_top - th], 0.025, DARK))
    return P


def look_at(eye, target, W, H, fov_deg):
    """OpenCV 카메라 (x 오른쪽, y 아래, z 앞) T_world_cam 과 K."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return T, K
