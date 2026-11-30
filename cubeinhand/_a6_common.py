"""
cubeinhand 공통 함수: A6KSFFP 캘리브 로드, 왜곡 보정(undistort), depth 재격자화, 바닥 보드 재투영 검사.

좌표 규약 (Cube_in_hand calibration.json 과 동일)
  T_A_B : B 좌표계의 점을 A 좌표계로.  T_base_cam = 카메라 → base (= 기존 repo 의 T_cam_to_world).

왜곡 처리 방침
  A6 는 K 와 D(OpenCV 5계수)를 외부 파라미터와 같이 다시 추정함.
  기존 Obj_Step2/3/5 는 핀홀(왜곡 없음) 가정 → 촬영 직후 rgb·depth 를 같은 K 의 핀홀 영상으로 바꿔 저장.
    rgb   : cv2.initUndistortRectifyMap(K, D, None, K)  (newK = K, 크기 유지)
    depth : rs.align 출력(공장 color K 기준 격자) → 새 핀홀 K 격자로 nearest 재샘플
            (같은 광선이면 Z(color 좌표계 깊이)는 같으므로 값은 그대로, 위치만 이동)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

A6_CAMERAS_JSON = "a6_cameras.json"


# ------------------------------------------------------------------ #
# 캘리브 로드
# ------------------------------------------------------------------ #

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_a6_calib(calib_dir: Path) -> dict:
    """A6_Step0 출력(a6_cameras.json) 로드. 행렬은 np.ndarray 로 변환."""
    calib_dir = Path(calib_dir)
    with open(calib_dir / A6_CAMERAS_JSON, "r", encoding="utf-8") as f:
        c = json.load(f)
    cams = {}
    for k, v in c["cameras"].items():
        cams[int(k)] = {
            **v,
            "K": np.asarray(v["K"], dtype=np.float64).reshape(3, 3),
            "D": np.asarray(v["D"], dtype=np.float64).reshape(-1),
            "T_base_cam": np.asarray(v["T_base_cam"], dtype=np.float64).reshape(4, 4),
        }
    c["cameras"] = cams
    if c.get("T_base_board") is not None:
        c["T_base_board"] = np.asarray(c["T_base_board"], dtype=np.float64).reshape(4, 4)
    return c


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


# ------------------------------------------------------------------ #
# 왜곡 보정
# ------------------------------------------------------------------ #

def undistort_maps(K: np.ndarray, D: np.ndarray, size_wh: Tuple[int, int]):
    """newK = K. 반환 (map_x, map_y) float32."""
    return cv2.initUndistortRectifyMap(K, D, None, K, tuple(int(x) for x in size_wh), cv2.CV_32FC1)


def undistort_rgb(img: np.ndarray, maps) -> np.ndarray:
    return cv2.remap(img, maps[0], maps[1], interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def depth_regrid_maps(K_new: np.ndarray, size_new_wh: Tuple[int, int],
                      K_src: np.ndarray, D_src: Optional[np.ndarray] = None):
    """새 핀홀 K_new 격자의 각 픽셀 → 원본 depth 격자(K_src, D_src 로 투영된) 좌표.

    K_src/D_src = rs.align 이 쓴 color 스트림의 공장 intrinsics.
    D_src 가 0 이면 아핀 변환과 같음.
    """
    w, h = int(size_new_wh[0]), int(size_new_wh[1])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = (u - K_new[0, 2]) / K_new[0, 0]
    y = (v - K_new[1, 2]) / K_new[1, 1]
    if D_src is None or not np.any(np.abs(np.asarray(D_src)) > 0):
        mx = K_src[0, 0] * x + K_src[0, 1] * y + K_src[0, 2]
        my = K_src[1, 1] * y + K_src[1, 2]
    else:
        pts = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=1)
        proj, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K_src, np.asarray(D_src, dtype=np.float64))
        mx = proj[:, 0, 0].reshape(h, w)
        my = proj[:, 0, 1].reshape(h, w)
    return mx.astype(np.float32), my.astype(np.float32)


def regrid_depth(depth: np.ndarray, maps) -> np.ndarray:
    """nearest 재샘플 (깊이 경계 섞임 방지). 범위 밖 = 0."""
    return cv2.remap(depth, maps[0], maps[1], interpolation=cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ------------------------------------------------------------------ #
# 바닥 보드 (ChArUco) 재투영 검사 — 카메라가 캘리브 이후 움직였는지 확인용
# ------------------------------------------------------------------ #

class BoardDetector:
    """Cube_in_hand core/charuco.py CharucoTarget 와 같은 보드 정의(사용자 지정 ID, legacy_pattern, y 배율)."""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        dict_id = getattr(cv2.aruco, cfg.get("dictionary_name", "DICT_4X4_250"))
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        sx, sy = int(cfg["squares_x"]), int(cfg["squares_y"])
        start = int(cfg.get("marker_id_start", 0))
        ids = np.arange(start, start + (sx * sy) // 2, dtype=np.int32)
        self.board = cv2.aruco.CharucoBoard((sx, sy), float(cfg["square_length_m"]),
                                            float(cfg["marker_length_m"]), self.dictionary, ids)
        if bool(cfg.get("legacy_pattern", False)):
            self.board.setLegacyPattern(True)
        sq_y = cfg.get("square_length_y_m")
        self.y_scale = 1.0 if sq_y is None else float(sq_y) / float(cfg["square_length_m"])
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        self.detector = cv2.aruco.CharucoDetector(self.board, cv2.aruco.CharucoParameters(), params)
        self.all_obj = np.asarray(self.board.getChessboardCorners(), dtype=np.float64).reshape(-1, 3)

    def detect(self, bgr: np.ndarray):
        """반환 (img_pts Nx2, obj_pts Nx3) 또는 (None, None)."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) < 4:
            return None, None
        ids = ids.reshape(-1)
        obj = self.all_obj[ids].copy()
        obj[:, 1] *= self.y_scale
        return corners.reshape(-1, 2).astype(np.float64), obj


def board_reprojection(bgr: np.ndarray, detector: BoardDetector, T_base_board: np.ndarray,
                       T_base_cam: np.ndarray, K: np.ndarray, D: Optional[np.ndarray]) -> Optional[dict]:
    """검출 코너 vs (T_base_board, T_base_cam, K, D) 예측 코너. D=None → 핀홀."""
    img_pts, obj = detector.detect(bgr)
    if img_pts is None:
        return None
    T_cam_board = inv_T(T_base_cam) @ T_base_board
    rv, _ = cv2.Rodrigues(T_cam_board[:3, :3])
    Dz = np.zeros(5) if D is None else np.asarray(D, dtype=np.float64)
    pred, _ = cv2.projectPoints(obj, rv, T_cam_board[:3, 3], K, Dz)
    err = np.linalg.norm(pred.reshape(-1, 2) - img_pts, axis=1)
    return {
        "n_corners": int(len(err)),
        "rms_px": float(np.sqrt(np.mean(err ** 2))),
        "median_px": float(np.median(err)),
        "max_px": float(np.max(err)),
        "mean_dxdy_px": (pred.reshape(-1, 2) - img_pts).mean(axis=0).tolist(),
    }


def save_json(path: Path, obj) -> None:
    def _conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_conv)


def cam_label_map(a6: dict) -> Dict[int, str]:
    return {ci: c["label"] for ci, c in a6["cameras"].items()}


# ------------------------------------------------------------------ #
# 미리보기 창: 화면에 꽉 차게 (기본 1920x1080 모니터), f = 전체화면 전환
# ------------------------------------------------------------------ #

def preview_scale_for(grid_wh, scale: float, screen_wh=(1900, 1000)) -> float:
    """scale > 0 이면 그대로, 0 이면 화면에 맞는 최대 배율."""
    if scale and scale > 0:
        return float(scale)
    return min(screen_wh[0] / grid_wh[0], screen_wh[1] / grid_wh[1], 1.0)


class PreviewWindow:
    def __init__(self, name: str):
        self.name, self.sized, self.full = name, False, False
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    def show(self, img) -> int:
        if not self.sized:
            cv2.resizeWindow(self.name, img.shape[1], img.shape[0])
            cv2.moveWindow(self.name, 0, 0)
            self.sized = True
        cv2.imshow(self.name, img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("f"):
            self.full = not self.full
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.full else cv2.WINDOW_NORMAL)
        return k
