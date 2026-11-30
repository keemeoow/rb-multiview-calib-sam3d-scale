#!/usr/bin/env python3
"""
A6_cih_round.py — Cube_in_hand 캘리브 1회차를 항상 같은 순서로 실행

  1) 모든 카메라 검사 (A6_aim_fixed_cameras gate, 로봇 이동 없음) — 하나라도 미달이면 여기서 중단
     고정캠 3대: 실시간 영상, S1 16/16 + S2 15/15 + 바닥 보드 (전부)
     그리퍼캠: 계획 자세 + 장착값 계산, S2 파킹·S3 보드 16/16 + 큐브 (계획상 안 보이는 S3-000 제외)
  2) cih.py new → check → capture --execute → calibrate --execute
  3) A6_Step0_import_calibration (→ data_cubeinhand/calib/<회차>/)
  4) 이번 회차 S1 로 조준 기준 갱신 (A6_aim_fixed_cameras fit → data_cubeinhand/aim/<회차>/)

조준 기준(aim_reference.json)은 기본으로 data_cubeinhand/aim/ 의 가장 최근 것을 사용.
Cube_in_hand 폴더의 파일은 수정하지 않음 (cih.py 를 그대로 호출).

예)
PY=~/miniconda3/bin/python
$PY cubeinhand/A6_cih_round.py                 # 전체
$PY cubeinhand/A6_cih_round.py --dry_run       # 조준 검사 + cih.py check 만 (로봇 이동 없음)
$PY cubeinhand/A6_cih_round.py --resume "<촬영 폴더>"   # 촬영 끝난 회차: calibrate 부터
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from A6_aim_fixed_cameras import (CIH_ROOT_DEFAULT, GATE_DEFAULTS, latest_reference,  # noqa: E402
                                  run_gate)

PY = sys.executable


def run(cmd, cwd: Path, capture: bool = False) -> str:
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    if capture:
        r = subprocess.run([str(c) for c in cmd], cwd=str(cwd), check=True, stdout=subprocess.PIPE, text=True)
        return r.stdout.strip()
    subprocess.run([str(c) for c in cmd], cwd=str(cwd), check=True)
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cih_root", type=Path, default=CIH_ROOT_DEFAULT)
    ap.add_argument("--aim_ref", type=Path, default=None, help="기본: data_cubeinhand/aim/ 최신")
    ap.add_argument("--min_s1", type=int, default=GATE_DEFAULTS["min_s1"], help="-1 = 전부 (기본)")
    ap.add_argument("--min_s2", type=int, default=GATE_DEFAULTS["min_s2"], help="-1 = 전부 (기본)")
    ap.add_argument("--min_board", type=int, default=GATE_DEFAULTS["min_board"])
    ap.add_argument("--dry_run", action="store_true", help="조준 검사 + cih.py check 만")
    ap.add_argument("--resume", type=Path, default=None, help="촬영 완료 회차 폴더 → calibrate 부터")
    args = ap.parse_args()

    if PY.endswith("python") and "envs" in PY:
        print(f"[WARN] python = {PY}. pyrealsense2 가 있는 base (~/miniconda3/bin/python) 권장")

    cih = args.cih_root
    if args.resume is None:
        # 1) 조준 검사 — 항상
        ref = args.aim_ref or latest_reference()
        if ref is None:
            sys.exit("[ERR] 조준 기준 없음 → 큐브를 든 S1 촬영본으로 "
                     "`A6_aim_fixed_cameras.py fit --capture <회차>` 먼저")
        print(f"[1/4] 고정캠 조준 검사  기준 {ref}")
        save = REPO_ROOT / "data_cubeinhand" / "aim" / "last_gate"
        ok, _, fails = run_gate(ref, cih, args.min_s1, args.min_s2, args.min_board, save)
        if not ok:
            print("\n[중단] 조준 미달 — 로봇은 움직이지 않았음\n  " + "\n  ".join(fails))
            print(f"  판정 이미지: {save}/aim_fixed*.jpg")
            print(f"  조정: {PY} {THIS_DIR / 'A6_aim_fixed_cameras.py'} live --ref '{ref}' --show")
            sys.exit(2)
        print("[1/4] 조준 통과")

        # 2) cih.py
        D = Path(run([PY, "cih.py", "new"], cih, capture=True).splitlines()[-1])
        print(f"[2/4] 회차 {D}")
        run([PY, "cih.py", "check"], cih)
        if args.dry_run:
            print("\n[dry_run] 조준 검사·경로 검사 통과. 촬영은 하지 않음 (회차 폴더 미생성)")
            return
        run([PY, "cih.py", "capture", D, "--execute"], cih)
    else:
        D = args.resume.resolve()
        print(f"[resume] {D}")

    run([PY, "cih.py", "calibrate", D, "--execute"], cih)
    cal = cih / "results" / D.parent.name / D.name / "calibration.json"
    if not cal.is_file():
        sys.exit(f"[ERR] {cal} 없음")

    # 3) 가져오기
    print("[3/4] base 기준 형식으로 가져오기")
    run([PY, THIS_DIR / "A6_Step0_import_calibration.py", "--calibration", cal], REPO_ROOT)

    # 4) 조준 기준 갱신 (다음 회차·카메라 재조정용)
    print("[4/4] 조준 기준 갱신")
    run([PY, THIS_DIR / "A6_aim_fixed_cameras.py", "--cih_root", cih, "fit", "--capture", D,
         "--ref_calibration", cal], REPO_ROOT)
    print(f"\n[완료] CAL=data_cubeinhand/calib/{D.name}")


if __name__ == "__main__":
    main()
