"""외부 도구 명령 실행기. 산출물이 있으면 건너뛰고 dry-run과 로그를 지원한다."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field


@dataclass
class Step:
    name: str
    cmd: str                       # 셸 명령. 환경변수가 확장된다
    outputs: list = field(default_factory=list)
    tool: str | None = None        # 존재를 확인할 실행 파일. 기본은 명령 첫 단어

    def done(self) -> bool:
        return bool(self.outputs) and all(os.path.exists(os.path.expandvars(o)) for o in self.outputs)


def missing_tools(steps) -> list[str]:
    tools = {s.tool or shlex.split(s.cmd)[0] for s in steps}
    return sorted(t for t in tools if shutil.which(os.path.expandvars(t)) is None)


def run_steps(steps, log_path: str, dry_run: bool = False, force: bool = False) -> list[dict]:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    report = []
    if not dry_run:
        miss = missing_tools([s for s in steps if force or not s.done()])
        if miss:
            raise RuntimeError(f"PATH에 없는 도구: {miss} (모듈 로드 또는 컨테이너 확인)")
    with open(log_path, "a") as log:
        for s in steps:
            if s.done() and not force:
                report.append({"step": s.name, "status": "skip (산출물 있음)"})
                continue
            if dry_run:
                print(f"[dry-run] {s.name}\n    {s.cmd}")
                report.append({"step": s.name, "status": "dry-run"})
                continue
            for o in s.outputs:
                os.makedirs(os.path.dirname(os.path.expandvars(o)) or ".", exist_ok=True)
            t0 = time.time()
            log.write(f"\n### {s.name}\n$ {s.cmd}\n")
            log.flush()
            proc = subprocess.run(s.cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, executable="/bin/bash")
            dt = time.time() - t0
            if proc.returncode != 0:
                report.append({"step": s.name, "status": f"실패 (코드 {proc.returncode})", "sec": dt})
                raise RuntimeError(f"{s.name} 실패 - 로그: {log_path}")
            if s.outputs and not s.done():
                raise RuntimeError(f"{s.name}: 명령은 끝났지만 산출물이 없음 {s.outputs}")
            report.append({"step": s.name, "status": "ok", "sec": round(dt, 1)})
    return report
