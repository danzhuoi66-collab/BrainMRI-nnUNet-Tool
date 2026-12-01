"""
外部 nnU-Net v2 命令执行与环境管理工具（支持 Windows & macOS 跨平台）。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional


class CommandRunner:
    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None

    def build_env(
        self,
        python_exe: str,
        raw_dir: str,
        pre_dir: str,
        res_dir: str,
    ) -> dict[str, str]:
        env = os.environ.copy()
        if raw_dir.strip():
            env["nnUNet_raw"] = str(Path(raw_dir.strip()))
        if pre_dir.strip():
            env["nnUNet_preprocessed"] = str(Path(pre_dir.strip()))
        if res_dir.strip():
            res_p = Path(res_dir.strip())
            res_p.mkdir(parents=True, exist_ok=True)
            env["nnUNet_results"] = str(res_p)

        # 将所选 Python/Conda 环境的 bin / Scripts 加入 PATH，确保子进程可找到全部依赖库
        if python_exe.strip():
            py_path = Path(python_exe.strip())
            extra_paths = []
            if py_path.is_file():
                env_root = py_path.parent
                extra_paths.extend([
                    str(env_root),
                    str(env_root / "Scripts"),
                    str(env_root / "Library" / "bin"),
                    str(env_root / "bin"),
                ])
            elif py_path.is_dir():
                extra_paths.extend([
                    str(py_path),
                    str(py_path / "Scripts"),
                    str(py_path / "bin"),
                ])
            valid_extra = [p for p in extra_paths if os.path.isdir(p)]
            if valid_extra:
                env["PATH"] = os.pathsep.join(valid_extra) + os.pathsep + env.get("PATH", "")

        env["PYTHONUNBUFFERED"] = "1"
        return env

    def resolve_nnunet_exe(self, python_exe: str, cmd_name: str) -> Optional[str]:
        """优先在所选 Python 所属环境中查找 nnUNetv2_* 可执行文件，其次查系统 PATH。"""
        candidates: list[Path] = []
        if python_exe.strip():
            py_path = Path(python_exe.strip())
            roots = [py_path.parent, py_path.parent / "Scripts", py_path.parent / "bin"] if py_path.is_file() else [
                py_path, py_path / "Scripts", py_path / "bin"
            ]
            for r in roots:
                if os.name == "nt":
                    candidates.append(r / f"{cmd_name}.exe")
                    candidates.append(r / f"{cmd_name}.bat")
                candidates.append(r / cmd_name)

        for c in candidates:
            if c.is_file():
                return str(c)

        found = shutil.which(cmd_name)
        return found

    def run(
        self,
        cmd: list[str],
        env: dict[str, str],
        log_fn: Callable[[str], None] = print,
    ) -> int:
        log_fn("执行命令: " + " ".join(cmd))
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creationflags,
        )
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            log_fn(line.rstrip("\r\n"))
        code = self._proc.wait()
        self._proc = None
        if code != 0:
            raise RuntimeError(f"命令执行失败，退出码: {code}")
        return code

    def stop(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
