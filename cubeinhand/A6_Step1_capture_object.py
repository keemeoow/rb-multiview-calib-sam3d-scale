#!/usr/bin/env python3
"""
A6_Step1_capture_object.py — 고정캠 3대 + 그리퍼캠(파킹 탑뷰) 물체 촬영 → base 기준 flat layout (②③④)

기존 Obj_Step1_capture_object.py 와 다른 점
  ② color 1920×1080 + depth 1280×720 (스트림 해상도 따로), depth 는 rs.align 으로 color 에 정렬
  ③ A6 K, D 로 rgb 왜곡 보정, depth 는 같은 핀홀 K 격자로 재샘플 → 저장 K = A6 K (핀홀)
  ④ 카메라 번호 = Cube_in_hand 번호 (cam1·cam2·cam3, cam0 없음), world = robot base
  + 그리퍼캠(cam4, D435) 기본 포함: 로봇은 절대 움직이지 않음 (관절값 읽기만)
      위치 = 촬영 순간 관절값 → 보정 FK × T_flange_cam. 기본 자세 = S2 파킹(탑뷰)
      로봇이 파킹 자세가 아니면 경고만 (그 자세 그대로 계산해서 촬영)
      저장 전후 관절값이 0.05° 넘게 다르면 cam4 무효 처리
      --no_gripper : 고정캠 3대만
  + 검사 생략 (바닥 보드 제거). 보드를 다시 깔았을 때만 --board_check

출력 (--out_dir)
  cam{i}_rgb.png  cam{i}_depth.png(uint16 mm, 보정 후 격자)  cam{i}_K.txt  cam{i}_T_cam_to_world.txt(= T_base_cam)
  cam{i}_T_R_cam.json   Obj_Step5 --t_r_c0 입력용 (key transformation_matrix_camera_to_robot)
  calib_info.json       world_frame=robot_base, 출처 캘리브 해시, 공장 K, depth scale
  raw/cam{i}_rgb_raw.png, raw/cam{i}_depth_aligned_raw.png   보정 전 원본
  robot_state.json      촬영 전후 관절값·자세 (cam4 위치 계산 근거)
  board_check.json      (--board_check 때만)

예)
python cubeinhand/A6_Step1_capture_object.py \
  --calib_dir data_cubeinhand/calib/1127_16:59_cube_1920x1080 \
  --out_dir data_cubeinhand/capture_obj_set1 --show
SPACE = 저장 후 종료, q/ESC = 취소
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pyrealsense2 as rs  # noqa: E402

from _camera import RealSenseCamera  # noqa: E402
from _a6_common import PreviewWindow, preview_scale_for  # noqa: E402
from _a6_common import (A6_CAMERAS_JSON, BoardDetector, board_reprojection,  # noqa: E402
                        depth_regrid_maps, load_a6_calib, regrid_depth, save_json, sha256_file,
                        undistort_maps, undistort_rgb)
from Obj_Step1_capture_object import capture_depth_burst, median_depth_ignore_zero  # noqa: E402
from _gripper_pose import GripperModel  # noqa: E402

CIH_ROOT_DEFAULT = Path("/home/jysim/*jiwoo/Cube_in_hand Calibration")


def connect_robot(cih_root: Path):
    if str(cih_root) not in sys.path:
        sys.path.insert(0, str(cih_root))
    import json as _json
    from cube_in_hand.robots.zeus import ZeusClient
    cfg = _json.load(open(cih_root / "robots" / "zeus_i611" / "config.json"))
    rb = ZeusClient(cfg["ip"], cfg.get("port", 12350), timeout=cfg.get("session2", {}).get("robot_timeout_s", 30.0))
    rb.connect()
    return rb, cfg


def read_robot_state(rb) -> dict:
    st = rb.get_state()     # get_state 가 approach tracker 갱신
    return {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "pose": list(map(float, st["pose"])),
            "joints": list(map(float, st["joints"])), "gripper": st.get("gripper"), **rb.approach.record()}


class A6RealSense(RealSenseCamera):
    """color·depth 해상도를 따로 여는 RealSenseCamera (기존 _camera.py 는 그대로)."""

    def __init__(self, serial: str, color_wh, depth_wh, fps: int, **kw):
        self.color_wh = tuple(int(x) for x in color_wh)
        self.depth_wh = tuple(int(x) for x in depth_wh)
        super().__init__(serial=serial, width=self.color_wh[0], height=self.color_wh[1], fps=fps,
                         use_color=True, use_depth=True, align_depth_to_color=True, **kw)

    # 다른 카메라가 스트리밍 중일 때 rs.context().query_devices() 를 부르면
    # GB10 + librealsense 2.58 에서 "failed to set power state" → 시작 전 1회 읽은 값 사용.
    _info_cache: Dict[str, Dict[str, str]] = {}

    @classmethod
    def cache_device_info(cls) -> Dict[str, str]:
        out = {}
        for dev in rs.context().query_devices():
            s = dev.get_info(rs.camera_info.serial_number)
            info = {"serial": s, "name": dev.get_info(rs.camera_info.name)}
            try:
                info["usb_type"] = dev.get_info(rs.camera_info.usb_type_descriptor)
            except Exception:
                info["usb_type"] = "unknown"
            cls._info_cache[s] = info
            out[s] = info["name"]
        return out

    def probe_device_info(self, serial: str) -> Dict[str, str]:
        return self._info_cache.get(str(serial), {"serial": str(serial), "name": "unknown", "usb_type": "unknown"})

    def _build_pipeline_config(self):
        self.pipeline = rs.pipeline()
        self.cfg = rs.config()
        self.cfg.enable_device(self.serial)
        self.cfg.enable_stream(rs.stream.color, self.color_wh[0], self.color_wh[1], rs.format.bgr8, self.fps)
        self.cfg.enable_stream(rs.stream.depth, self.depth_wh[0], self.depth_wh[1], rs.format.z16, self.fps)

    def live_info(self) -> dict:
        prof = self.pipeline.get_active_profile()
        ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1]], dtype=np.float64)
        dev = prof.get_device()
        return {
            "color_K_factory": K,
            "color_D_factory": np.asarray(ci.coeffs, dtype=np.float64),
            "color_model": str(ci.model),
            "color_wh": [ci.width, ci.height],
            "depth_scale_m_per_unit": float(dev.first_depth_sensor().get_depth_scale()),
            "name": dev.get_info(rs.camera_info.name),
            "usb": dev.get_info(rs.camera_info.usb_type_descriptor),
            "firmware": dev.get_info(rs.camera_info.firmware_version),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--cams", default="", help="예: 1,2,3 (기본: 캘리브의 고정캠 전부)")
    ap.add_argument("--depth_w", type=int, default=1280)
    ap.add_argument("--depth_h", type=int, default=720)
    ap.add_argument("--fps", type=int, default=6, help="color·depth 공통 (1920x1080: 6/15/30). 정지 장면 → 6 (USB 대역폭 여유)")
    ap.add_argument("--depth_burst_n", type=int, default=10)
    ap.add_argument("--depth_burst_max_wait_ms", type=int, default=3000)
    ap.add_argument("--warmup_seconds", type=float, default=2.0)
    ap.add_argument("--show", action="store_true", help="프리뷰. SPACE=저장, q/ESC=취소")
    ap.add_argument("--preview_scale", type=float, default=0.0, help="0 = 화면(1920x1080)에 맞춤")
    ap.add_argument("--board_check", action="store_true", help="바닥 보드가 있을 때만: 저장 직후 보드 재투영 검사")
    ap.add_argument("--board_warn_px", type=float, default=3.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_gripper", action="store_true", help="그리퍼캠(cam4) 제외")
    ap.add_argument("--cih_root", type=Path, default=CIH_ROOT_DEFAULT)
    ap.add_argument("--park_warn_deg", type=float, default=0.5, help="파킹 자세와 관절 차이 경고 기준")
    args = ap.parse_args()

    a6 = load_a6_calib(args.calib_dir)
    cam_ids = sorted(a6["cameras"]) if not args.cams else [int(x) for x in args.cams.split(",")]
    for ci in cam_ids:
        if ci not in a6["cameras"]:
            sys.exit(f"[ERR] cam{ci} 가 캘리브에 없음 (있는 것: {sorted(a6['cameras'])})")

    out_dir = args.out_dir
    if (out_dir / "calib_info.json").exists() and not args.overwrite:
        sys.exit(f"[ERR] {out_dir} 에 이미 촬영본 있음 → 다른 --out_dir 또는 --overwrite")
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    rb, robot_before, gidx = None, None, None
    if not args.no_gripper:
        g = a6.get("gripper")
        if not g:
            sys.exit("[ERR] a6_cameras.json 에 gripper 없음 → A6_Step0 다시 실행")
        gm = GripperModel(Path(a6["source_calibration"]), args.cih_root)
        rb, _ = connect_robot(args.cih_root)          # 읽기 전용: 이동 명령 없음
        robot_before = read_robot_state(rb)
        plan = json.load(open(args.cih_root / "configs" / "capture_plan.json"))
        park = plan["session2_parameters"]["cam_pose_joints"]
        dpark = float(np.max(np.abs(np.asarray(robot_before["joints"]) - np.asarray(park))))
        if dpark > args.park_warn_deg:
            print(f"[WARN] 로봇이 파킹 자세가 아님 (관절 최대 차이 {dpark:.2f}°) — 현재 자세 그대로 cam4 위치 계산")
        else:
            print(f"[robot] 파킹 자세 (관절 차이 {dpark:.3f}°)")
        gidx = int(g["idx"])
        a6["cameras"][gidx] = {
            "label": g["label"], "serial": g["serial"], "width": int(g["width"]), "height": int(g["height"]),
            "K": gm.K, "D": gm.D, "T_base_cam": gm.T_base_cam(robot_before),
        }
        cam_ids.append(gidx)
        print(f"[robot] cam{gidx} gripper 위치 (base, m) {np.round(a6['cameras'][gidx]['T_base_cam'][:3, 3], 3).tolist()}")

    devs = A6RealSense.cache_device_info()
    for ci in cam_ids:
        s = a6["cameras"][ci]["serial"]
        if s not in devs:
            sys.exit(f"[ERR] cam{ci} ({a6['cameras'][ci]['label']}, {s}) 연결 안 됨. 연결된 것: {sorted(devs)}")

    cams: Dict[int, A6RealSense] = {}
    live: Dict[int, dict] = {}
    try:
        for ci in cam_ids:
            c = a6["cameras"][ci]
            cam = A6RealSense(c["serial"], (c["width"], c["height"]), (args.depth_w, args.depth_h), args.fps,
                              warmup_frames=10, frame_timeout_ms=3000, log_timeouts=True, log_errors=True)
            cam.start()
            cams[ci] = cam
            live[ci] = cam.live_info()
            li = live[ci]
            print(f"  cam{ci} {c['label']} {c['serial']} {li['name']} USB{li['usb']} fw {li['firmware']}")
            if not str(li["usb"]).startswith("3"):
                print(f"[WARN] cam{ci}: USB{li['usb']} — USB3 아니면 1080p 프레임 누락 가능")
            if np.any(np.abs(li["color_D_factory"]) > 0):
                print(f"[WARN] cam{ci}: 공장 color 왜곡계수 {li['color_D_factory']} (model {li['color_model']}) "
                      f"≠ 0 → depth 재격자화에 반영")

        print(f"[INFO] warmup {args.warmup_seconds:.1f}s")
        time.sleep(args.warmup_seconds)

        if args.show:
            win = PreviewWindow("a6_capture")
            print("SPACE = 저장 후 종료, q/ESC = 취소, f = 전체화면")
        while True:
            frames = {ci: cam.get_latest() for ci, cam in cams.items()}
            ok = all(f[0] is not None and f[1] is not None for f in frames.values())
            if args.show:
                panels = []
                for ci in cam_ids:
                    col = frames[ci][0]
                    c = a6["cameras"][ci]
                    img = np.zeros((c["height"], c["width"], 3), np.uint8) if col is None else col.copy()
                    txt = f"cam{ci} {c['label']}  SPACE=save q=quit"
                    cv2.putText(img, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
                    cv2.putText(img, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 2)
                    panels.append(img)
                h0, w0 = panels[0].shape[:2]
                panels = [p if p.shape[:2] == (h0, w0) else cv2.resize(p, (w0, h0)) for p in panels]
                while len(panels) < 4:
                    panels.append(np.zeros((h0, w0, 3), np.uint8))
                grid = np.vstack([np.hstack(panels[0:2]), np.hstack(panels[2:4])])
                sc = preview_scale_for((grid.shape[1], grid.shape[0]), args.preview_scale)
                if sc < 1:
                    grid = cv2.resize(grid, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                key = win.show(grid)
                if key in (27, ord("q")):
                    print("[INFO] 취소")
                    return
                if key != 32:
                    continue
            if not ok:
                if not args.show:
                    time.sleep(0.05)
                else:
                    print("[INFO] 아직 프레임 없는 카메라 있음")
                continue
            break

        det = BoardDetector(a6["board"]) if (args.board_check and a6.get("board")) else None
        cam_info, board_rows = [], []
        for ci in cam_ids:
            c, li = a6["cameras"][ci], live[ci]
            color = frames[ci][0]
            burst = capture_depth_burst(cams[ci], args.depth_burst_n, args.depth_burst_max_wait_ms)
            depth = median_depth_ignore_zero(burst)
            if depth is None:
                depth = frames[ci][1]
            elif burst.shape[0] < args.depth_burst_n:
                print(f"[WARN] cam{ci}: depth burst {burst.shape[0]}/{args.depth_burst_n}")
            if color.shape[:2] != (c["height"], c["width"]) or depth.shape[:2] != color.shape[:2]:
                sys.exit(f"[ERR] cam{ci}: color {color.shape} depth {depth.shape} ≠ {c['width']}x{c['height']}")

            # depth 단위 → mm (Obj_Step3 --depth_scale 0.001)
            ds = li["depth_scale_m_per_unit"]
            if abs(ds - 0.001) > 1e-7:
                depth = np.clip(np.round(depth.astype(np.float64) * ds * 1000.0), 0, 65535).astype(np.uint16)

            cv2.imwrite(str(out_dir / "raw" / f"cam{ci}_rgb_raw.png"), color)
            cv2.imwrite(str(out_dir / "raw" / f"cam{ci}_depth_aligned_raw.png"), depth)

            K, D, wh = c["K"], c["D"], (c["width"], c["height"])
            rgb_u = undistort_rgb(color, undistort_maps(K, D, wh))
            depth_u = regrid_depth(depth, depth_regrid_maps(K, wh, li["color_K_factory"], li["color_D_factory"]))
            cv2.imwrite(str(out_dir / f"cam{ci}_rgb.png"), rgb_u)
            cv2.imwrite(str(out_dir / f"cam{ci}_depth.png"), depth_u)
            np.savetxt(out_dir / f"cam{ci}_K.txt", K)
            np.savetxt(out_dir / f"cam{ci}_T_cam_to_world.txt", c["T_base_cam"])
            save_json(out_dir / f"cam{ci}_T_R_cam.json", {
                "transformation_matrix_camera_to_robot": c["T_base_cam"],
                "note": f"cam{ci} ({c['label']}) → robot base, A6KSFFP"
                        + (" (gripper: 촬영 순간 관절값 + 보정 FK)" if ci == gidx else ""),
            })
            cam_info.append({
                "cam_id": ci, "label": c["label"], "serial": c["serial"],
                "depth_scale_m_per_unit": 0.001, "K_source": "a6_refined_K (undistorted pinhole)",
                "D_removed": D, "color_K_factory_live": li["color_K_factory"],
                "color_D_factory_live": li["color_D_factory"], "device": li["name"], "usb": li["usb"],
                "firmware": li["firmware"], "depth_valid_ratio": float((depth_u > 0).mean()),
            })
            print(f"[cam{ci}] saved  depth valid {(depth_u > 0).mean() * 100:.1f}%")

            if det is not None:
                r = board_reprojection(rgb_u, det, a6["T_base_board"], c["T_base_cam"], K, None)
                board_rows.append({"cam": ci, "undist_K": r})
                if r is None:
                    print(f"[cam{ci}] 보드 미검출 (가려짐/시야 밖) → 이동 검사 불가")
                else:
                    flag = "  >>> 카메라 이동 의심, 재캘리브 권장" if r["median_px"] > args.board_warn_px else ""
                    print(f"[cam{ci}] 보드 재투영 median {r['median_px']:.2f} px / rms {r['rms_px']:.2f} "
                          f"({r['n_corners']} 코너){flag}")

        robot_info = None
        if rb is not None:
            robot_after = read_robot_state(rb)
            dq = float(np.max(np.abs(np.asarray(robot_after["joints"]) - np.asarray(robot_before["joints"]))))
            valid = dq <= 0.05
            robot_info = {"mode": "read_only", "park_joint_diff_deg": dpark, "before": robot_before, "after": robot_after,
                          "max_joint_change_deg": dq, "gripper_cam_valid": valid}
            save_json(out_dir / "robot_state.json", robot_info)
            if not valid:
                for suf in ("rgb.png", "depth.png", "K.txt", "T_cam_to_world.txt", "T_R_cam.json"):
                    pth = out_dir / f"cam{gidx}_{suf}"
                    if pth.exists():
                        pth.rename(out_dir / "raw" / f"INVALID_cam{gidx}_{suf}")
                print(f"[WARN] 촬영 중 로봇 관절 변화 {dq:.3f}° > 0.05° → cam{gidx} 무효 (raw/INVALID_* 로 이동)")
            else:
                print(f"[robot] 촬영 중 관절 변화 {dq:.4f}° (정지 확인)")

        save_json(out_dir / "calib_info.json", {
            "world_frame": "robot_base",
            "pipeline": "cubeinhand",
            "calib_dir": str(args.calib_dir.resolve()),
            "a6_cameras_sha256": sha256_file(args.calib_dir / A6_CAMERAS_JSON),
            "source_calibration": a6["source_calibration"],
            "source_calibration_sha256": a6["source_calibration_sha256"],
            "method_row": a6["method_row"],
            "images_undistorted": True,
            "depth_stream_wh": [args.depth_w, args.depth_h], "fps": args.fps,
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cameras": cam_info,
            "robot": robot_info,
        })
        if board_rows:
            save_json(out_dir / "board_check.json", {"calib_dir": str(args.calib_dir), "rows": board_rows})
        print(f"\n[OK] {out_dir.resolve()}")
        print("다음: SAM2 마스크 (Obj_Step2_mask_sam2.py --capture_dir 이 폴더)")
    finally:
        for cam in cams.values():
            cam.stop()
        if rb is not None:
            try:
                rb.close()
            except Exception:
                pass
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
