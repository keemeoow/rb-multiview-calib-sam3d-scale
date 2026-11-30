"""
그리퍼캠(D435, 플랜지 장착) → base 자세 계산.

  T_base_gcam = F_corr · T_flange_cam,   F_corr = FK_err(q) · FK(q)^-1 · F_recorded
  (calibration.json robot_dh_errors.usage 그대로. q = 관절 읽음값, F_recorded = 컨트롤러 pose,
   dback(백래시)은 joint_approach_dir 부호 × 값을 dtheta 에 더함 — Cube_in_hand corrected_fk.corrected_poses 와 같음)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np


def _cih(cih_root: Path):
    if str(cih_root) not in sys.path:
        sys.path.insert(0, str(cih_root))
    from cube_in_hand.robots.kinematics import DH_ANGLE_KINDS, fk_with_errors, get_model  # noqa
    from cube_in_hand.robots.zeus import pose6_to_T  # noqa
    return DH_ANGLE_KINDS, fk_with_errors, get_model, pose6_to_T


def inv_T(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


class GripperModel:
    def __init__(self, calibration_json: Path, cih_root: Path):
        DH_ANGLE_KINDS, self._fk_err, get_model, self._pose6_to_T = _cih(cih_root)
        cal = json.load(open(calibration_json, encoding="utf-8"))
        g = cal["T_gripper_camera"]
        self.label, self.serial = g["label"], str(g["serial"])
        self.T_flange_cam = np.asarray(g["T_flange_cam"], float).reshape(4, 4)
        intr = cal["camera_intrinsics"][self.label]
        self.K = np.asarray(intr["K"], float).reshape(3, 3)
        self.D = np.asarray(intr["D"], float).reshape(-1)
        robot = cal.get("robot", "zeus_i611")
        self.model = get_model(robot)
        errs = cal.get("robot_dh_errors", {}).get("errors", [])
        conv = lambda e: np.radians(e["value"]) if e["kind"] in DH_ANGLE_KINDS else e["value"] / 1000.0  # noqa: E731
        self.base_layout = [(int(e["joint"]) - 1, e["kind"]) for e in errs if e["kind"] != "dback"]
        self.base_vals = [conv(e) for e in errs if e["kind"] != "dback"]
        self.back = {int(e["joint"]) - 1: conv(e) for e in errs if e["kind"] == "dback"}
        if cal.get("robot_joint_offsets") and not errs:
            raise NotImplementedError("robot_joint_offsets 형식 (DH 오차 없음) 미지원")

    def T_base_flange(self, pose6, joints_deg, approach_dir: Optional[list] = None, corrected: bool = True):
        T_rec = self._pose6_to_T(pose6)
        if not corrected or not self.base_layout:
            return T_rec
        q = np.radians(np.asarray(joints_deg, float))
        sgn = np.zeros(self.model.n_joints) if approach_dir is None else np.asarray(approach_dir, float)
        lay = list(self.base_layout) + [(j, "dtheta") for j in self.back]
        vals = list(self.base_vals) + [sgn[j] * v for j, v in self.back.items()]
        return self._fk_err(self.model, q, lay, vals) @ inv_T(self.model.fk(q)) @ T_rec

    def T_base_cam(self, robot_state: dict, corrected: bool = True) -> np.ndarray:
        return self.T_base_flange(robot_state["pose"], robot_state["joints"],
                                  robot_state.get("joint_approach_dir"), corrected) @ self.T_flange_cam
