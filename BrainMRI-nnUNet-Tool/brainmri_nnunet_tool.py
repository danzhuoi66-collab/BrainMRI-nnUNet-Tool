"""
通用脑影像处理与 nnU-Net v2 训练工具 (v2.1 漏洞修复增强版)

完整保留原版 4 大核心功能模块：
  Tab 1: DICOM 转 NIfTI 与双向 6 自由度刚性配准（批量 / 单病例 / 一键联动）
  Tab 2: 构建通用 nnU-Net 数据集（支持 3D Slicer .seg.nrrd/.nrrd/.nii.gz，任务 A 单通道 / 任务 B 双通道）
  Tab 3: nnU-Net v2 模型训练（预处理 + 训练）
  Tab 4: 新病例一键推理（DICOM/NIfTI 自动转换 → 配准 → 侧脑室 & STN/SN/RN 预测 → 逆变换回 T1 空间）

本次重点修补的漏洞：
  1. 修复 Tab 3 无法自由选择任务一/任务二的问题：取消仅限 501/502 的只读限制，自动扫描
     nnUNet_raw / nnUNet_preprocessed / nnUNet_results 下全部 DatasetXXX 文件夹，并支持手动输入任意任务 ID。
  2. 修复跳过预处理直接训练提示“找不到文件”的问题：支持完全跳过前置步骤，新增「训练前文件体检」
     自动定位缺失文件与路径，并检测旧版 TaskXXX 命名规范错误。
  3. 新增续训 (--c)、保存验证概率 (--npz) 与 Mac mps 设备支持。
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Callable, Optional

from core.dicom_reg import (
    apply_inverse_transform_to_mask,
    batch_convert_dicom_patients,
    batch_rigid_register,
    convert_dicom_dir_to_nifti,
    get_ascii_temp_root,
    is_nifti_file,
    rigid_register,
    rigid_register_t1_to_t2,
)
from core.nnunet_builder import build_universal_dataset, sanitize_dataset_filenames
from core.runner import CommandRunner

APP_TITLE = "通用脑影像处理与 nnU-Net v2 训练工具 (v2.4 支持 T1+T2+SWI 三模态)"


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


CONFIG_PATH = get_app_dir() / "config.json"


class BrainNucleiApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1060x800")
        self.root.minsize(920, 680)

        self.runner = CommandRunner()
        self.log_queue: queue.Queue[str] = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._init_vars()
        self._load_config()
        self._build_ui()
        self._refresh_detected_datasets(silent=True)
        self._poll_logs()

    def _init_vars(self):
        default_data_root = get_app_dir() / "nnUNet_data"
        default_py = "" if getattr(sys, "frozen", False) else sys.executable

        self.var_python = tk.StringVar(value=default_py)
        self.var_raw = tk.StringVar(value=os.environ.get("nnUNet_raw", str(default_data_root / "nnUNet_raw")))
        self.var_pre = tk.StringVar(
            value=os.environ.get("nnUNet_preprocessed", str(default_data_root / "nnUNet_preprocessed"))
        )
        self.var_res = tk.StringVar(value=os.environ.get("nnUNet_results", str(default_data_root / "nnUNet_results")))

        # Tab 1: DICOM & Registration
        self.var_dicom_in = tk.StringVar()
        self.var_dicom_out = tk.StringVar()
        self.var_reg_direction = tk.StringVar(value="T1_to_T2")
        self.var_reg_init = tk.StringVar(value="physical")
        self.var_reg_mode = tk.StringVar(value="batch")
        self.var_reg_root = tk.StringVar()
        self.var_reg_t1_kw = tk.StringVar(value="T1")
        self.var_reg_t2_kw = tk.StringVar(value="T2")
        self.var_reg_swi_kw = tk.StringVar(value="SWI")
        self.var_single_t1 = tk.StringVar()
        self.var_single_t2 = tk.StringVar()
        self.var_single_out = tk.StringVar()

        # Tab 2: Build nnU-Net Datasets
        self.var_ds_root = tk.StringVar()
        self.var_ds1_id = tk.StringVar(value="501")
        self.var_ds1_name = tk.StringVar(value="Task1_T1")
        self.var_ds1_t1_kw = tk.StringVar(value="T1")
        self.var_ds1_lbl_kw = tk.StringVar(value="T1seg")

        self.var_ds2_id = tk.StringVar(value="502")
        self.var_ds2_name = tk.StringVar(value="Task2_T2T1SWI")
        self.var_ds2_t2_kw = tk.StringVar(value="T2")
        self.var_ds2_t1reg_kw = tk.StringVar(value="T1_in_T2")
        self.var_ds2_swireg_kw = tk.StringVar(value="SWI_in_T2")
        self.var_ds2_lbl_kw = tk.StringVar(value="T2seg")
        self.var_ds2_dual = tk.BooleanVar(value=True)
        self.var_ds2_swi = tk.BooleanVar(value=False)

        # Tab 3: Train
        self.var_train_ds = tk.StringVar(value="501")
        self.var_train_cfg = tk.StringVar(value="3d_fullres")
        self.var_train_fold = tk.StringVar(value="0")
        self.var_train_trainer = tk.StringVar(value="nnUNetTrainer_250epochs")
        self.var_train_device = tk.StringVar(value="cuda")
        self.var_train_continue = tk.BooleanVar(value=False)
        self.var_train_npz = tk.BooleanVar(value=False)

        # Tab 4: Infer
        self.var_inf_t1 = tk.StringVar()
        self.var_inf_t2 = tk.StringVar()
        self.var_inf_swi = tk.StringVar()
        self.var_inf_out = tk.StringVar()
        self.var_inf_run_vent = tk.BooleanVar(value=True)
        self.var_inf_vent_ds = tk.StringVar(value="501")
        self.var_inf_vent_cfg = tk.StringVar(value="3d_lowres")
        self.var_inf_vent_folds = tk.StringVar(value="0")
        self.var_inf_run_nuc = tk.BooleanVar(value=True)
        self.var_inf_nuc_ds = tk.StringVar(value="502")
        self.var_inf_nuc_cfg = tk.StringVar(value="3d_fullres")
        self.var_inf_nuc_folds = tk.StringVar(value="0")
        self.var_inf_nuc_dual = tk.BooleanVar(value=True)
        self.var_inf_nuc_swi = tk.BooleanVar(value=False)
        self.var_inf_inv_t1 = tk.BooleanVar(value=True)
        self.var_inf_trainer = tk.StringVar(value="nnUNetTrainer_250epochs")
        self.var_inf_device = tk.StringVar(value="cuda")

    def _load_config(self):
        if CONFIG_PATH.exists():
            try:
                cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if cfg.get("python"):
                    self.var_python.set(cfg["python"])
                if cfg.get("nnUNet_raw"):
                    self.var_raw.set(cfg["nnUNet_raw"])
                if cfg.get("nnUNet_preprocessed"):
                    self.var_pre.set(cfg["nnUNet_preprocessed"])
                if cfg.get("nnUNet_results"):
                    self.var_res.set(cfg["nnUNet_results"])
            except Exception:
                pass

    def _save_config(self):
        cfg = {
            "python": self.var_python.get().strip(),
            "nnUNet_raw": self.var_raw.get().strip(),
            "nnUNet_preprocessed": self.var_pre.get().strip(),
            "nnUNet_results": self.var_res.get().strip(),
        }
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log(f"[配置已保存] {CONFIG_PATH}")
        self._refresh_detected_datasets(silent=False)

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style()
        for theme in ("vista", "clam"):
            try:
                style.theme_use(theme)
                break
            except Exception:
                continue

        container = ttk.Frame(self.root, padding=8)
        container.pack(fill=tk.BOTH, expand=True)

        # 顶部全局环境设置
        env_frame = ttk.LabelFrame(container, text="全局环境设置（nnU-Net v2 与 Python 路径）", padding=8)
        env_frame.pack(fill=tk.X, pady=(0, 6))
        env_frame.columnconfigure(1, weight=1)

        self._add_path_row(env_frame, 0, "Python/nnU-Net 路径:", self.var_python, mode="file")
        self._add_path_row(env_frame, 1, "nnUNet_raw:", self.var_raw, mode="dir")
        self._add_path_row(env_frame, 2, "nnUNet_preprocessed:", self.var_pre, mode="dir")
        self._add_path_row(env_frame, 3, "nnUNet_results:", self.var_res, mode="dir")

        btn_col = ttk.Frame(env_frame)
        btn_col.grid(row=0, column=3, rowspan=4, sticky="ns", padx=(8, 0))
        ttk.Button(btn_col, text="保存环境配置", command=self._save_config).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(
            btn_col,
            text="扫描已有任务",
            command=lambda: self._refresh_detected_datasets(silent=False),
        ).pack(fill=tk.X)

        hint = ttk.Label(
            env_frame,
            text=(
                "查找提示：① Python/nnU-Net 路径：选已安装 nnU-Net v2 的环境 python.exe（Mac 选 python3）；"
                "② 若你之前已自行完成预处理，请把 nnUNet_preprocessed 直接选为你已有的预处理目录，然后点「扫描已有任务」即可跳过前置步骤直接训练。"
            ),
            foreground="#555",
            wraplength=980,
            justify="left",
        )
        hint.grid(row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))

        # 上下可拖拽分隔区：上面 4 个标签页，下面日志区
        paned = ttk.PanedWindow(container, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(paned)
        paned.add(self.notebook, weight=3)

        self._build_tab1_dicom_reg()
        self._build_tab2_dataset()
        self._build_tab3_train()
        self._build_tab4_infer()

        log_frame = ttk.LabelFrame(paned, text="实时运行日志（可上下拖拽分隔线调整高度）", padding=6)
        paned.add(log_frame, weight=2)

        ctrl_row = ttk.Frame(log_frame)
        ctrl_row.pack(fill=tk.X, pady=(0, 4))
        self.progress = ttk.Progressbar(ctrl_row, mode="indeterminate", length=140)
        self.progress.pack(side=tk.LEFT)
        self.lbl_status = ttk.Label(ctrl_row, text="就绪", foreground="#1a7f37")
        self.lbl_status.pack(side=tk.LEFT, padx=10)
        ttk.Button(ctrl_row, text="清空日志", command=self._clear_log).pack(side=tk.RIGHT)
        ttk.Button(ctrl_row, text="中止当前任务", command=self._stop_current_task).pack(side=tk.RIGHT, padx=6)

        self.txt_log = scrolledtext.ScrolledText(log_frame, state=tk.DISABLED, wrap=tk.WORD, height=10)
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def _add_path_row(self, parent: ttk.Widget, row: int, label: str, var: tk.StringVar, mode: str = "dir", col: int = 0):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=col + 1, sticky="ew", pady=2)

        def browse():
            if mode == "dir":
                chosen = filedialog.askdirectory(initialdir=var.get().strip() or str(get_app_dir()))
            elif mode == "save":
                chosen = filedialog.asksaveasfilename(defaultextension=".nii.gz")
            else:
                chosen = filedialog.askopenfilename()
            if chosen:
                var.set(chosen)
                if var in (self.var_raw, self.var_pre, self.var_res):
                    self._refresh_detected_datasets(silent=True)

        ttk.Button(parent, text="浏览", command=browse, width=7).grid(row=row, column=col + 2, padx=(6, 0), pady=2)

    def _add_file_or_dir_row(self, parent: ttk.Widget, row: int, label: str, var: tk.StringVar):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", pady=3)
        bf = ttk.Frame(parent)
        bf.grid(row=row, column=2, padx=(6, 0), pady=3)

        def pick_file():
            chosen = filedialog.askopenfilename(filetypes=[("NIfTI", "*.nii.gz *.nii"), ("All", "*.*")])
            if chosen:
                var.set(chosen)

        def pick_dir():
            chosen = filedialog.askdirectory()
            if chosen:
                var.set(chosen)

        ttk.Button(bf, text="选NIfTI", command=pick_file, width=8).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(bf, text="选DICOM夹", command=pick_dir, width=9).pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Tab 1: DICOM 转 NIfTI 与双向配准
    # ------------------------------------------------------------------
    def _build_tab1_dicom_reg(self):
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="1. DICOM 转 NIfTI 与双向配准")

        f1 = ttk.LabelFrame(tab, text="步骤 A：DICOM 转 NIfTI (.nii.gz)（支持按病人子文件夹，可一键联动配准）", padding=8)
        f1.pack(fill=tk.X, pady=(0, 8))
        f1.columnconfigure(1, weight=1)
        self._add_path_row(f1, 0, "DICOM 根目录:", self.var_dicom_in, mode="dir")
        self._add_path_row(f1, 1, "NIfTI 输出目录:", self.var_dicom_out, mode="dir")
        b1 = ttk.Frame(f1)
        b1.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(b1, text="一键执行：DICOM 转 NIfTI + 自动配准", command=self._on_run_dicom_and_reg).pack(side=tk.LEFT)
        ttk.Button(b1, text="仅执行 DICOM 转 NIfTI", command=self._on_run_dicom).pack(side=tk.LEFT, padx=10)

        f2 = ttk.LabelFrame(tab, text="步骤 B：6自由度刚性配准（支持 T1→T2 与 T2→T1 双向选择，自适应任意层数）", padding=8)
        f2.pack(fill=tk.X)
        f2.columnconfigure(1, weight=1)

        r_dir = ttk.Frame(f2)
        r_dir.grid(row=0, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(r_dir, text="配准方向:").pack(side=tk.LEFT)
        ttk.Radiobutton(
            r_dir, text="T1 → T2",
            variable=self.var_reg_direction, value="T1_to_T2"
        ).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(
            r_dir, text="SWI → T2",
            variable=self.var_reg_direction, value="SWI_to_T2"
        ).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(
            r_dir, text="一键配准 T1→T2 且 SWI→T2（三模态推荐）",
            variable=self.var_reg_direction, value="T1_AND_SWI_to_T2"
        ).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(
            r_dir, text="T2 → T1",
            variable=self.var_reg_direction, value="T2_to_T1"
        ).pack(side=tk.LEFT, padx=6)

        r_init = ttk.Frame(f2)
        r_init.grid(row=1, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(r_init, text="初始对齐:").pack(side=tk.LEFT)
        ttk.Radiobutton(
            r_init, text="保留同机物理坐标（推荐：适配任意层数与局部视野）",
            variable=self.var_reg_init, value="physical"
        ).pack(side=tk.LEFT, padx=8)
        ttk.Radiobutton(
            r_init, text="几何中心对齐（不同次扫描偏移较大时选用）",
            variable=self.var_reg_init, value="geometry"
        ).pack(side=tk.LEFT, padx=8)

        r_mode = ttk.Frame(f2)
        r_mode.grid(row=2, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(r_mode, text="运行范围:").pack(side=tk.LEFT)
        ttk.Radiobutton(
            r_mode, text="批量模式（按病人子文件夹）", variable=self.var_reg_mode, value="batch", command=self._toggle_reg_mode
        ).pack(side=tk.LEFT, padx=8)
        ttk.Radiobutton(
            r_mode, text="单病例模式（指定单个 T1 和 T2 文件）", variable=self.var_reg_mode, value="single", command=self._toggle_reg_mode
        ).pack(side=tk.LEFT, padx=8)

        self.reg_batch_frame = ttk.Frame(f2)
        self.reg_batch_frame.columnconfigure(1, weight=1)
        self._add_path_row(self.reg_batch_frame, 0, "病人 NIfTI 根目录:", self.var_reg_root, mode="dir")
        kw_row = ttk.Frame(self.reg_batch_frame)
        kw_row.grid(row=1, column=0, columnspan=3, sticky="w", pady=3)
        ttk.Label(kw_row, text="T1 关键字:").pack(side=tk.LEFT)
        ttk.Entry(kw_row, textvariable=self.var_reg_t1_kw, width=9).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(kw_row, text="T2 关键字:").pack(side=tk.LEFT)
        ttk.Entry(kw_row, textvariable=self.var_reg_t2_kw, width=9).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(kw_row, text="SWI 关键字:").pack(side=tk.LEFT)
        ttk.Entry(kw_row, textvariable=self.var_reg_swi_kw, width=9).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(kw_row, text="（输出 *_T1_in_T2 / *_SWI_in_T2 及 .tfm）", foreground="#555").pack(side=tk.LEFT)

        self.reg_single_frame = ttk.Frame(f2)
        self.reg_single_frame.columnconfigure(1, weight=1)
        self._add_path_row(self.reg_single_frame, 0, "T1 影像文件:", self.var_single_t1, mode="file")
        self._add_path_row(self.reg_single_frame, 1, "T2 影像文件:", self.var_single_t2, mode="file")
        self._add_path_row(self.reg_single_frame, 2, "配准输出文件:", self.var_single_out, mode="save")

        self._toggle_reg_mode()
        ttk.Button(f2, text="仅执行刚性配准", command=self._on_run_reg).grid(row=4, column=0, sticky="w", pady=(6, 0))

    def _toggle_reg_mode(self):
        if self.var_reg_mode.get() == "batch":
            self.reg_single_frame.grid_forget()
            self.reg_batch_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)
        else:
            self.reg_batch_frame.grid_forget()
            self.reg_single_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)

    # ------------------------------------------------------------------
    # Tab 2: 构建通用 nnU-Net 数据集
    # ------------------------------------------------------------------
    def _build_tab2_dataset(self):
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="2. 构建通用 nnU-Net 数据集")

        ttk.Label(
            tab,
            text="通用自动识别：直接支持 3D Slicer 保存的 .seg.nrrd / .nrrd 及 .nii.gz 标注！自动对齐裁剪网格、自动检测任意数量标签（含左右分侧）并写入 dataset.json。",
            foreground="#1a5fb4",
            wraplength=980,
        ).pack(anchor="w", pady=(0, 6))

        fr = ttk.LabelFrame(tab, text="病人数据根目录（每个病人一个子文件夹，内含影像 .nii.gz 与 3D Slicer 标注 .seg.nrrd/.nrrd/.nii.gz）", padding=6)
        fr.pack(fill=tk.X, pady=(0, 6))
        fr.columnconfigure(1, weight=1)
        self._add_path_row(fr, 0, "病人数据根目录:", self.var_ds_root, mode="dir")

        fa = ttk.LabelFrame(tab, text="任务 A（单通道模式，如 T1 侧脑室或任意单模态结构，标签数全自动识别）", padding=6)
        fa.pack(fill=tk.X, pady=(0, 6))
        row_a = ttk.Frame(fa)
        row_a.pack(fill=tk.X)
        ttk.Label(row_a, text="Dataset ID:").pack(side=tk.LEFT)
        ttk.Entry(row_a, textvariable=self.var_ds1_id, width=8).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(row_a, text="任务名:").pack(side=tk.LEFT)
        ttk.Entry(row_a, textvariable=self.var_ds1_name, width=16).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(row_a, text="影像关键字:").pack(side=tk.LEFT)
        ttk.Entry(row_a, textvariable=self.var_ds1_t1_kw, width=12).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(row_a, text="标注关键字:").pack(side=tk.LEFT)
        ttk.Entry(row_a, textvariable=self.var_ds1_lbl_kw, width=14).pack(side=tk.LEFT, padx=4)

        fb = ttk.LabelFrame(tab, text="任务 B（支持 T2 单通道 / T2+T1 双通道 / T2+T1+SWI 三模态，标签数全自动识别）", padding=6)
        fb.pack(fill=tk.X, pady=(0, 6))
        row_b1 = ttk.Frame(fb)
        row_b1.pack(fill=tk.X)
        ttk.Label(row_b1, text="Dataset ID:").pack(side=tk.LEFT)
        ttk.Entry(row_b1, textvariable=self.var_ds2_id, width=7).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row_b1, text="任务名:").pack(side=tk.LEFT)
        ttk.Entry(row_b1, textvariable=self.var_ds2_name, width=15).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row_b1, text="主影像:").pack(side=tk.LEFT)
        ttk.Entry(row_b1, textvariable=self.var_ds2_t2_kw, width=8).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row_b1, text="配准T1:").pack(side=tk.LEFT)
        ttk.Entry(row_b1, textvariable=self.var_ds2_t1reg_kw, width=10).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row_b1, text="配准SWI:").pack(side=tk.LEFT)
        ttk.Entry(row_b1, textvariable=self.var_ds2_swireg_kw, width=10).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row_b1, text="标注:").pack(side=tk.LEFT)
        ttk.Entry(row_b1, textvariable=self.var_ds2_lbl_kw, width=9).pack(side=tk.LEFT, padx=4)
        row_b2 = ttk.Frame(fb)
        row_b2.pack(fill=tk.X, pady=(4, 0))
        ttk.Checkbutton(
            row_b2,
            text="启用 T1 通道（T2 + 配准T1）",
            variable=self.var_ds2_dual,
        ).pack(side=tk.LEFT)
        ttk.Checkbutton(
            row_b2,
            text="启用 SWI 通道（加入配准SWI，提升 SN/STN/RN 边界对比度）",
            variable=self.var_ds2_swi,
        ).pack(side=tk.LEFT, padx=16)

        bf = ttk.Frame(tab)
        bf.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(bf, text="仅生成任务 A", command=lambda: self._on_build_datasets(True, False)).pack(side=tk.LEFT)
        ttk.Button(bf, text="仅生成任务 B", command=lambda: self._on_build_datasets(False, True)).pack(side=tk.LEFT, padx=10)
        ttk.Button(bf, text="一键生成任务 A + B", command=lambda: self._on_build_datasets(True, True)).pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Tab 3: nnU-Net 模型训练（重点修复：自由选任务 + 跳过预处理体检 + 续训）
    # ------------------------------------------------------------------
    def _build_tab3_train(self):
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="3. nnU-Net 模型训练")

        ttk.Label(
            tab,
            text=(
                "推荐训练组合：\n"
                "• 任务 1（侧脑室，默认 501 或自定义 ID）：配置选 3d_lowres（全局视野防漏检），先用 250epochs + Fold 0 试跑。\n"
                "• 任务 2（STN/SN/RN，默认 502 或自定义 ID）：配置选 3d_fullres 或 3d_cascade_fullres，先用 250epochs + Fold 0 验证效果，确认无误再跑 5 折。\n"
                "• 已自行完成预处理？无需运行「步骤 1」，选好顶部 nnUNet_preprocessed 目录和下方 Dataset ID，点「训练前文件体检」确认无误后直接点「步骤 2：开始训练」！"
            ),
            foreground="#333",
            justify="left",
            wraplength=980,
        ).pack(anchor="w", pady=(0, 8))

        pf = ttk.LabelFrame(tab, text="训练参数配置（支持下拉选择已扫描任务，也可直接手动输入任意任务号如 1、2、501、502）", padding=8)
        pf.pack(fill=tk.X, pady=(0, 8))
        pf.columnconfigure(1, weight=1)

        ttk.Label(pf, text="Dataset ID:").grid(row=0, column=0, sticky="w", pady=4)
        ds_row = ttk.Frame(pf)
        ds_row.grid(row=0, column=1, columnspan=3, sticky="ew", pady=4)
        # 修复点 1：不再设为 readonly，支持自动扫描 + 自由手动输入任意任务 ID
        self.train_ds_combo = ttk.Combobox(ds_row, textvariable=self.var_train_ds, width=42)
        self.train_ds_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(
            ds_row,
            text="刷新扫描任务",
            command=lambda: self._refresh_detected_datasets(silent=False),
        ).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(pf, text="网络配置:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(
            pf,
            textvariable=self.var_train_cfg,
            values=["3d_fullres", "3d_lowres", "2d", "3d_cascade_fullres"],
            state="readonly",
            width=22,
        ).grid(row=1, column=1, sticky="w", padx=(0, 16), pady=4)

        ttk.Label(pf, text="Fold:").grid(row=1, column=2, sticky="w", pady=4)
        ttk.Combobox(
            pf,
            textvariable=self.var_train_fold,
            values=["0", "1", "2", "3", "4", "all"],
            width=12,
        ).grid(row=1, column=3, sticky="w", pady=4)

        ttk.Label(pf, text="Trainer:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(
            pf,
            textvariable=self.var_train_trainer,
            values=[
                "nnUNetTrainer_250epochs",
                "nnUNetTrainerNoMirroring",
                "nnUNetTrainer",
                "nnUNetTrainer_100epochs",
                "nnUNetTrainer_50epochs",
                "nnUNetTrainer_5epochs",
            ],
            width=26,
        ).grid(row=2, column=1, sticky="w", padx=(0, 16), pady=4)

        ttk.Label(pf, text="计算设备:").grid(row=2, column=2, sticky="w", pady=4)
        ttk.Combobox(
            pf,
            textvariable=self.var_train_device,
            values=["cuda", "cpu", "mps"],
            state="readonly",
            width=12,
        ).grid(row=2, column=3, sticky="w", pady=4)

        opt_row = ttk.Frame(pf)
        opt_row.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Checkbutton(opt_row, text="继续上次中断的训练 (--c)", variable=self.var_train_continue).pack(side=tk.LEFT)
        ttk.Checkbutton(opt_row, text="保存验证集概率图 (--npz，用于集成融合)", variable=self.var_train_npz).pack(
            side=tk.LEFT, padx=16
        )

        act = ttk.Frame(tab)
        act.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(act, text="一键脱敏中文文件名（防 blosc2 报错）", command=self._on_sanitize_filenames).pack(
            side=tk.LEFT
        )
        ttk.Button(act, text="步骤 1：预处理与规划（已预处理可跳过）", command=self._on_run_preprocess).pack(
            side=tk.LEFT, padx=8
        )
        ttk.Button(act, text="训练前文件体检", command=self._on_check_train_files).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(act, text="步骤 2：开始训练 (nnUNetv2_train)", command=self._on_run_train).pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Tab 4: 新病例一键推理
    # ------------------------------------------------------------------
    def _build_tab4_infer(self):
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="4. 新病例一键推理")

        fin = ttk.LabelFrame(tab, text="新病例输入（支持直接选 .nii.gz 文件，或选 DICOM 文件夹）", padding=6)
        fin.pack(fill=tk.X, pady=(0, 6))
        fin.columnconfigure(1, weight=1)
        self._add_file_or_dir_row(fin, 0, "新病例 T1:", self.var_inf_t1)
        self._add_file_or_dir_row(fin, 1, "新病例 T2:", self.var_inf_t2)
        self._add_file_or_dir_row(fin, 2, "新病例 SWI:", self.var_inf_swi)
        self._add_path_row(fin, 3, "结果输出目录:", self.var_inf_out, mode="dir")

        fp = ttk.LabelFrame(tab, text="推理任务与模型参数", padding=6)
        fp.pack(fill=tk.X, pady=(0, 6))

        r1 = ttk.Frame(fp)
        r1.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(r1, text="预测侧脑室（T1）", variable=self.var_inf_run_vent).pack(side=tk.LEFT)
        ttk.Label(r1, text="Dataset:").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(r1, textvariable=self.var_inf_vent_ds, width=8).pack(side=tk.LEFT)
        ttk.Label(r1, text="配置:").pack(side=tk.LEFT, padx=(10, 4))
        ttk.Combobox(
            r1, textvariable=self.var_inf_vent_cfg, values=["3d_lowres", "3d_fullres", "2d"], state="readonly", width=12
        ).pack(side=tk.LEFT)
        ttk.Label(r1, text="Folds(空格分隔):").pack(side=tk.LEFT, padx=(10, 4))
        ttk.Entry(r1, textvariable=self.var_inf_vent_folds, width=14).pack(side=tk.LEFT)

        r2 = ttk.Frame(fp)
        r2.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(r2, text="预测 STN/SN/RN", variable=self.var_inf_run_nuc).pack(side=tk.LEFT)
        ttk.Label(r2, text="Dataset:").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(r2, textvariable=self.var_inf_nuc_ds, width=8).pack(side=tk.LEFT)
        ttk.Label(r2, text="配置:").pack(side=tk.LEFT, padx=(10, 4))
        ttk.Combobox(
            r2,
            textvariable=self.var_inf_nuc_cfg,
            values=["3d_fullres", "3d_lowres", "2d", "3d_cascade_fullres"],
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT)
        ttk.Label(r2, text="Folds(空格分隔):").pack(side=tk.LEFT, padx=(10, 4))
        ttk.Entry(r2, textvariable=self.var_inf_nuc_folds, width=14).pack(side=tk.LEFT)

        r3 = ttk.Frame(fp)
        r3.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(r3, text="核团模型使用配准 T1 通道", variable=self.var_inf_nuc_dual).pack(side=tk.LEFT)
        ttk.Checkbutton(r3, text="核团模型使用配准 SWI 通道", variable=self.var_inf_nuc_swi).pack(side=tk.LEFT, padx=14)
        ttk.Checkbutton(r3, text="将预测核团逆变换回 T1 空间保存", variable=self.var_inf_inv_t1).pack(side=tk.LEFT, padx=14)

        r4 = ttk.Frame(fp)
        r4.pack(fill=tk.X, pady=2)
        ttk.Label(r4, text="训练器名称:").pack(side=tk.LEFT)
        ttk.Entry(r4, textvariable=self.var_inf_trainer, width=26).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(r4, text="设备:").pack(side=tk.LEFT)
        ttk.Combobox(r4, textvariable=self.var_inf_device, values=["cuda", "cpu", "mps"], state="readonly", width=10).pack(
            side=tk.LEFT, padx=4
        )

        ttk.Button(tab, text="开始一键推理（自动转换 → 配准 → 预测）", command=self._on_run_infer).pack(
            anchor="w", pady=(4, 0)
        )

    # ------------------------------------------------------------------
    # 自动扫描 Dataset 与训练前体检
    # ------------------------------------------------------------------
    def _parse_dataset_id(self, text: str) -> Optional[str]:
        s = text.strip()
        m = re.match(r"^(\d+)", s)
        if m:
            return str(int(m.group(1)))
        m2 = re.search(r"Dataset(\d{3})", s, re.IGNORECASE)
        if m2:
            return str(int(m2.group(1)))
        return None

    def _find_dataset_folder(self, base_dir: str, ds_id: str) -> Optional[Path]:
        if not base_dir or not os.path.isdir(base_dir):
            return None
        prefix = f"Dataset{int(ds_id):03d}_"
        for entry in sorted(os.listdir(base_dir)):
            full = Path(base_dir) / entry
            if full.is_dir() and entry.startswith(prefix):
                return full
        return None

    def _refresh_detected_datasets(self, silent: bool = False):
        found: dict[int, dict] = {}
        old_v1_folders: list[str] = []

        for tag, d in [
            ("raw", self.var_raw.get().strip()),
            ("preprocessed", self.var_pre.get().strip()),
            ("results", self.var_res.get().strip()),
        ]:
            if not d or not os.path.isdir(d):
                continue
            try:
                for entry in sorted(os.listdir(d)):
                    full = os.path.join(d, entry)
                    if not os.path.isdir(full):
                        continue
                    m = re.match(r"^Dataset(\d{3})_(.+)$", entry)
                    if m:
                        ds_num = int(m.group(1))
                        found.setdefault(ds_num, {"name": entry, "tags": set()})
                        found[ds_num]["tags"].add(tag)
                    elif re.match(r"^Task\d+", entry, re.IGNORECASE):
                        old_v1_folders.append(full)
            except Exception:
                pass

        options: list[str] = []
        for ds_num in sorted(found.keys()):
            info = found[ds_num]
            tags = "/".join(sorted(info["tags"]))
            options.append(f"{ds_num} | {info['name']} [{tags}]")

        # 同时保留 Tab 2 的任务 A/B ID 及 501/502 作为快捷备选
        seen_ids = set(found.keys())
        for fallback in (self.var_ds1_id.get().strip(), self.var_ds2_id.get().strip(), "501", "502"):
            if fallback.isdigit() and int(fallback) not in seen_ids:
                seen_ids.add(int(fallback))
                options.append(fallback)

        if hasattr(self, "train_ds_combo"):
            self.train_ds_combo["values"] = options
            if found and not self._find_dataset_folder(self.var_pre.get().strip(), self._parse_dataset_id(self.var_train_ds.get()) or "0"):
                self.var_train_ds.set(options[0])

        if not silent:
            if found:
                self.log(f"[扫描任务] 共发现 {len(found)} 个数据集: " + ", ".join(options[: len(found)]))
            else:
                self.log("[扫描任务] 当前 nnUNet_raw / nnUNet_preprocessed 下暂未发现 DatasetXXX_xxx 文件夹（仍可手动输入数字 ID）。")
            if old_v1_folders:
                messagebox.showwarning(
                    "检测到旧版 Task 命名",
                    "以下文件夹使用了 nnU-Net v1 的 Task 命名，nnU-Net v2 无法识别：\n\n"
                    + "\n".join(old_v1_folders[:5])
                    + "\n\n请重命名为 Dataset001_任务名、Dataset002_任务名 格式！",
                )

    def _find_duplicate_dataset_names(self, ds_id: str) -> dict[str, list[str]]:
        """检查 raw/preprocessed/results 三个目录中同一个 Dataset ID 是否存在多个不同名字。"""
        prefix = f"Dataset{int(ds_id):03d}_"
        name_to_paths: dict[str, list[str]] = {}
        for d in (self.var_raw.get().strip(), self.var_pre.get().strip(), self.var_res.get().strip()):
            if not d or not os.path.isdir(d):
                continue
            for entry in sorted(os.listdir(d)):
                full = os.path.join(d, entry)
                if os.path.isdir(full) and entry.startswith(prefix):
                    name_to_paths.setdefault(entry, []).append(full)
        return name_to_paths if len(name_to_paths) > 1 else {}

    def _has_non_ascii_cases(self, ds_raw_dir: Path) -> list[str]:
        bad = []
        for sub in ("imagesTr", "labelsTr"):
            p = ds_raw_dir / sub
            if not p.is_dir():
                continue
            for f in sorted(p.glob("*.nii.gz")):
                try:
                    f.name.encode("ascii")
                except UnicodeEncodeError:
                    bad.append(f.name)
        return bad

    def _check_train_files(self) -> tuple[Optional[str], list[str]]:
        issues: list[str] = []
        ds_id = self._parse_dataset_id(self.var_train_ds.get())
        if not ds_id:
            issues.append("Dataset ID 无效：请选择一个扫描到的任务，或手动输入纯数字（如 1、2、501、502）。")
            return None, issues

        dups = self._find_duplicate_dataset_names(ds_id)
        if dups:
            detail = "\n".join(f"  - {name}: {', '.join(paths)}" for name, paths in dups.items())
            issues.append(
                f"编号 {ds_id} 存在多个不同名字的冲突文件夹（会导致 nnU-Net 报 More than one dataset name）：\n{detail}\n"
                "  请删掉旧的/不用的文件夹，确保三个目录里名字完全一致！"
            )

        py_exe = self.var_python.get().strip()
        if not py_exe or not Path(py_exe).exists():
            issues.append("顶部「Python/nnU-Net 路径」无效，请选择已安装 nnU-Net v2 的 python.exe（Mac 选 python3）。")
        else:
            train_exe = self.runner.resolve_nnunet_exe(py_exe, "nnUNetv2_train")
            if not train_exe:
                issues.append(f"在所选 Python 环境中未找到 nnUNetv2_train 命令：{py_exe}")

        pre_dir = self.var_pre.get().strip()
        cfg = self.var_train_cfg.get().strip()
        if not pre_dir or not os.path.isdir(pre_dir):
            issues.append(f"nnUNet_preprocessed 预处理目录不存在：{pre_dir or '(未填写)'}\n  请在顶部选为你之前自己预处理好的文件夹！")
        else:
            ds_pre = self._find_dataset_folder(pre_dir, ds_id)
            if not ds_pre:
                issues.append(
                    f"在 {pre_dir} 下未找到 Dataset{int(ds_id):03d}_xxx 文件夹。\n"
                    f"  请检查：① 文件夹名是否以 Dataset{int(ds_id):03d}_ 开头（不能是 Task{int(ds_id):03d}_）；② 顶部 nnUNet_preprocessed 是否选对了位置。"
                )
            else:
                for fname in ("dataset.json", "nnUNetPlans.json", "dataset_fingerprint.json"):
                    if not (ds_pre / fname).is_file():
                        issues.append(f"缺少预处理核心文件：{ds_pre / fname}")
                plan_dir = ds_pre / f"nnUNetPlans_{cfg}"
                if not plan_dir.is_dir():
                    avail = [p.name.replace("nnUNetPlans_", "") for p in ds_pre.iterdir() if p.is_dir() and p.name.startswith("nnUNetPlans_")]
                    hint = f"（当前目录已有配置: {', '.join(avail)}）" if avail else ""
                    issues.append(f"缺少网络配置 {cfg} 对应的预处理数据目录：{plan_dir} {hint}")

        if not self.var_res.get().strip():
            issues.append("顶部 nnUNet_results 模型输出目录不能为空。")

        return ds_id, issues

    def _on_check_train_files(self):
        ds_id, issues = self._check_train_files()
        if not issues:
            messagebox.showinfo(
                "体检通过",
                f"任务 Dataset{int(ds_id):03d} 的预处理文件、网络配置 ({self.var_train_cfg.get()}) 与 nnUNetv2_train 环境全部就绪！\n可直接点击「步骤 2：开始训练」。",
            )
        else:
            messagebox.showerror("训练前体检发现以下问题", "\n\n".join(f"• {m}" for m in issues))

    # ------------------------------------------------------------------
    # 日志与后台线程管理
    # ------------------------------------------------------------------
    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_queue.put(f"[{ts}] {msg}")

    def _poll_logs(self):
        try:
            while True:
                line = self.log_queue.get_nowait()
                self.txt_log.configure(state=tk.NORMAL)
                self.txt_log.insert(tk.END, line + "\n")
                self.txt_log.see(tk.END)
                self.txt_log.configure(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(120, self._poll_logs)

    def _clear_log(self):
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _set_busy(self, busy: bool, status_text: str):
        def _update():
            self.lbl_status.configure(text=status_text, foreground="#0b66c3" if busy else "#1a7f37")
            if busy:
                self.progress.start(10)
            else:
                self.progress.stop()

        self.root.after(0, _update)

    def _start_worker(self, task_name: str, fn: Callable[[], None]):
        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showwarning("任务进行中", "当前已有任务正在运行，请等待完成或点击「中止当前任务」。")
            return
        self._stop_event.clear()

        def wrapper():
            self._set_busy(True, f"运行中：{task_name} ...")
            self.log(f"========== 开始：{task_name} ==========")
            try:
                fn()
            except Exception as exc:
                self.log(f"[错误] {exc}")
            finally:
                self.log(f"========== 结束：{task_name} ==========\n")
                self._set_busy(False, "就绪")

        self._worker_thread = threading.Thread(target=wrapper, daemon=True)
        self._worker_thread.start()

    def _stop_current_task(self):
        self._stop_event.set()
        self.runner.stop()
        self.log("[提示] 正在中止当前任务...")

    def _require_python_env(self) -> Optional[str]:
        py = self.var_python.get().strip()
        if not py or not Path(py).exists():
            messagebox.showerror("缺少 Python 路径", "请在顶部「Python/nnU-Net 路径」选择已安装 nnU-Net v2 的 python.exe。")
            return None
        return py

    # ------------------------------------------------------------------
    # 按钮事件处理
    # ------------------------------------------------------------------
    def _on_run_dicom(self):
        in_dir = Path(self.var_dicom_in.get().strip())
        out_dir = Path(self.var_dicom_out.get().strip())
        if not str(in_dir) or not in_dir.exists():
            messagebox.showerror("路径错误", "请选择有效的 DICOM 根目录。")
            return
        if not self.var_dicom_out.get().strip():
            messagebox.showerror("路径错误", "请选择 NIfTI 输出目录。")
            return

        def job():
            n = batch_convert_dicom_patients(in_dir, out_dir, log_fn=self.log, stop_check=self._stop_event.is_set)
            self.log(f"[完成] 共转换生成 {n} 个 NIfTI 文件。")

        self._start_worker("DICOM 转 NIfTI", job)

    def _on_run_dicom_and_reg(self):
        in_dir = Path(self.var_dicom_in.get().strip())
        out_dir = Path(self.var_dicom_out.get().strip())
        if not str(in_dir) or not in_dir.exists():
            messagebox.showerror("路径错误", "请选择有效的 DICOM 根目录。")
            return
        if not self.var_dicom_out.get().strip():
            messagebox.showerror("路径错误", "请选择 NIfTI 输出目录。")
            return
        t1_kw = self.var_reg_t1_kw.get().strip() or "T1"
        t2_kw = self.var_reg_t2_kw.get().strip() or "T2"
        swi_kw = self.var_reg_swi_kw.get().strip() or "SWI"
        direction = self.var_reg_direction.get()
        init_mode = self.var_reg_init.get()

        def job():
            n = batch_convert_dicom_patients(in_dir, out_dir, log_fn=self.log, stop_check=self._stop_event.is_set)
            self.log(f"[阶段1完成] 共转换生成 {n} 个 NIfTI 文件。")
            if self._stop_event.is_set():
                return
            self.root.after(0, lambda: self.var_reg_root.set(str(out_dir)))
            self.log(f"[阶段2开始] 自动对 {out_dir} 执行 {direction} 刚性配准...")
            batch_rigid_register(
                out_dir, t1_kw=t1_kw, t2_kw=t2_kw, swi_kw=swi_kw, direction=direction, init_mode=init_mode,
                log_fn=self.log, stop_check=self._stop_event.is_set
            )

        self._start_worker(f"一键 DICOM 转 NIfTI + {direction} 配准", job)

    def _on_run_reg(self):
        direction = self.var_reg_direction.get()
        init_mode = self.var_reg_init.get()
        if self.var_reg_mode.get() == "batch":
            root_dir = Path(self.var_reg_root.get().strip())
            if not str(root_dir) or not root_dir.exists():
                messagebox.showerror("路径错误", "请选择有效的病人 NIfTI 根目录。")
                return
            t1_kw = self.var_reg_t1_kw.get().strip() or "T1"
            t2_kw = self.var_reg_t2_kw.get().strip() or "T2"
            swi_kw = self.var_reg_swi_kw.get().strip() or "SWI"

            def job():
                batch_rigid_register(
                    root_dir, t1_kw=t1_kw, t2_kw=t2_kw, swi_kw=swi_kw, direction=direction, init_mode=init_mode,
                    log_fn=self.log, stop_check=self._stop_event.is_set
                )

            self._start_worker(f"批量刚性配准 ({direction})", job)
        else:
            t1 = Path(self.var_single_t1.get().strip())
            t2 = Path(self.var_single_t2.get().strip())
            out = Path(self.var_single_out.get().strip())
            if not t1.exists() or not t2.exists() or not self.var_single_out.get().strip():
                messagebox.showerror("路径错误", "请完整选择 T1、T2 文件及输出路径。")
                return
            tfm = Path(str(out).removesuffix(".nii.gz")).with_suffix(".tfm") if out.name.endswith(".nii.gz") else out.with_suffix(".tfm")

            def job():
                if direction == "T2_to_T1":
                    rigid_register(t1, t2, out, tfm, init_mode=init_mode, log_fn=self.log)
                else:
                    rigid_register(t2, t1, out, tfm, init_mode=init_mode, log_fn=self.log)

            self._start_worker(f"单病例刚性配准 ({direction})", job)

    def _on_build_datasets(self, run_t1: bool, run_t2: bool):
        ds_root = Path(self.var_ds_root.get().strip())
        raw_dir = Path(self.var_raw.get().strip())
        if not str(ds_root) or not ds_root.exists():
            messagebox.showerror("路径错误", "请选择有效的病人数据根目录。")
            return

        def job():
            raw_dir.mkdir(parents=True, exist_ok=True)
            if run_t1:
                build_universal_dataset(
                    patient_root=ds_root,
                    nnunet_raw_dir=raw_dir,
                    dataset_id=int(self.var_ds1_id.get().strip()),
                    dataset_name=self.var_ds1_name.get().strip() or "TaskA",
                    primary_img_kw=self.var_ds1_t1_kw.get().strip(),
                    label_kw=self.var_ds1_lbl_kw.get().strip(),
                    use_dual_channel=False,
                    log_fn=self.log,
                )
            if run_t2:
                build_universal_dataset(
                    patient_root=ds_root,
                    nnunet_raw_dir=raw_dir,
                    dataset_id=int(self.var_ds2_id.get().strip()),
                    dataset_name=self.var_ds2_name.get().strip() or "TaskB",
                    primary_img_kw=self.var_ds2_t2_kw.get().strip(),
                    label_kw=self.var_ds2_lbl_kw.get().strip(),
                    secondary_img_kw=self.var_ds2_t1reg_kw.get().strip(),
                    use_dual_channel=self.var_ds2_dual.get(),
                    tertiary_img_kw=self.var_ds2_swireg_kw.get().strip(),
                    use_swi_channel=self.var_ds2_swi.get(),
                    log_fn=self.log,
                )
            self.root.after(0, lambda: self._refresh_detected_datasets(silent=True))

        self._start_worker("构建 nnU-Net 数据集", job)

    def _on_sanitize_filenames(self):
        ds_id = self._parse_dataset_id(self.var_train_ds.get())
        if not ds_id:
            messagebox.showerror("参数错误", "请先选择或输入有效的 Dataset ID（如 501 或 502）。")
            return
        ds_raw = self._find_dataset_folder(self.var_raw.get().strip(), ds_id)
        if not ds_raw:
            messagebox.showerror(
                "未找到数据集",
                f"在 nnUNet_raw ({self.var_raw.get().strip()}) 下未找到 Dataset{int(ds_id):03d}_xxx 文件夹。",
            )
            return
        ok = messagebox.askyesno(
            "确认一键脱敏重命名",
            f"即将把 {ds_raw.name} 下 imagesTr 和 labelsTr 中的全部病例统一重命名为纯英文 Case001, Case002...\n"
            f"（自动在同目录保存 name_mapping.csv 对照表，彻底避免 Windows 下 blosc2 中文报错）\n\n是否继续？",
        )
        if not ok:
            return
        try:
            count, map_path = sanitize_dataset_filenames(ds_raw, log_fn=self.log)
            messagebox.showinfo(
                "脱敏重命名完成",
                f"已成功重命名 {count} 例病例为 Case001~Case{count:03d}！\n对照表已保存至：\n{map_path}\n\n"
                "提示：如果之前预处理失败过，建议先清空 nnUNet_preprocessed 里对应的旧文件夹再重新点「步骤 1：预处理」。",
            )
        except Exception as exc:
            messagebox.showerror("重命名失败", str(exc))

    def _on_run_preprocess(self):
        py = self._require_python_env()
        if not py:
            return
        ds_id = self._parse_dataset_id(self.var_train_ds.get())
        if not ds_id:
            messagebox.showerror("参数错误", "请选择或输入有效的 Dataset ID（如 1、2、501、502）。")
            return

        # 预处理前自动检查重名冲突
        dups = self._find_duplicate_dataset_names(ds_id)
        if dups:
            detail = "\n".join(f"• {name}: {', '.join(paths)}" for name, paths in dups.items())
            messagebox.showerror(
                "检测到 Dataset 重名冲突",
                f"编号 {ds_id} 在 raw/preprocessed/results 中存在多个不同文件夹名：\n\n{detail}\n\n"
                "请先删除或统一重命名后再运行预处理！",
            )
            return

        # 预处理前自动检查中文文件名（防止 blosc2 报错）
        ds_raw = self._find_dataset_folder(self.var_raw.get().strip(), ds_id)
        if ds_raw:
            bad_files = self._has_non_ascii_cases(ds_raw)
            if bad_files:
                ans = messagebox.askyesno(
                    "检测到中文病例文件名（会导致 blosc2 报错）",
                    f"在 {ds_raw.name} 中检测到 {len(bad_files)} 个包含中文的文件名（例如：{bad_files[0]}）。\n"
                    "Windows 下 nnU-Net v2 的 blosc2 无法写入中文路径。\n\n"
                    "是否现在一键自动脱敏重命名为 Case001, Case002...（自动保存 name_mapping.csv 对照表）并继续预处理？",
                )
                if ans:
                    sanitize_dataset_filenames(ds_raw, log_fn=self.log)
                else:
                    return

        env = self.runner.build_env(py, self.var_raw.get(), self.var_pre.get(), self.var_res.get())
        exe = self.runner.resolve_nnunet_exe(py, "nnUNetv2_plan_and_preprocess")
        if not exe:
            messagebox.showerror("未找到命令", "未在所选 Python 环境中找到 nnUNetv2_plan_and_preprocess。")
            return
        cmd = [exe, "-d", ds_id, "--verify_dataset_integrity", "-np", "4"]
        self._start_worker(f"nnU-Net 预处理 (Dataset {ds_id})", lambda: self.runner.run(cmd, env, log_fn=self.log))

    def _on_run_train(self):
        ds_id, issues = self._check_train_files()
        if issues:
            messagebox.showerror("无法开始训练（请先修复以下问题）", "\n\n".join(f"• {m}" for m in issues))
            return
        assert ds_id is not None
        py = self.var_python.get().strip()
        cfg = self.var_train_cfg.get().strip()
        fold = self.var_train_fold.get().strip()
        trainer = self.var_train_trainer.get().strip()
        device = self.var_train_device.get().strip()

        env = self.runner.build_env(py, self.var_raw.get(), self.var_pre.get(), self.var_res.get())
        exe = self.runner.resolve_nnunet_exe(py, "nnUNetv2_train")
        assert exe is not None
        cmd = [exe, ds_id, cfg, fold, "-tr", trainer, "-device", device]
        if self.var_train_continue.get():
            cmd.append("--c")
        if self.var_train_npz.get():
            cmd.append("--npz")

        self._start_worker(
            f"nnU-Net 训练 (Dataset {ds_id} | {cfg} | fold {fold})",
            lambda: self.runner.run(cmd, env, log_fn=self.log),
        )

    def _ensure_nifti(self, path: Path, work_dir: Path, tag: str) -> Path:
        if is_nifti_file(path):
            return path
        if path.is_dir():
            self.log(f"[推理准备] 检测到 {tag} 为 DICOM 目录，正在自动转换...")
            converted = convert_dicom_dir_to_nifti(path, work_dir / f"dcm_{tag}", prefix=tag, log_fn=self.log)
            if not converted:
                raise RuntimeError(f"{tag} DICOM 目录未转换出有效 NIfTI 文件。")
            return converted[0]
        raise RuntimeError(f"无效的 {tag} 路径: {path}")

    def _on_run_infer(self):
        py = self._require_python_env()
        if not py:
            return
        out_dir = Path(self.var_inf_out.get().strip())
        if not self.var_inf_out.get().strip():
            messagebox.showerror("路径错误", "请选择推理结果输出目录。")
            return
        run_vent = self.var_inf_run_vent.get()
        run_nuc = self.var_inf_run_nuc.get()
        if not run_vent and not run_nuc:
            messagebox.showwarning("未选择任务", "请至少勾选一个预测任务。")
            return

        t1_raw = self.var_inf_t1.get().strip()
        t2_raw = self.var_inf_t2.get().strip()
        swi_raw = self.var_inf_swi.get().strip()
        env = self.runner.build_env(py, self.var_raw.get(), self.var_pre.get(), self.var_res.get())
        trainer = self.var_inf_trainer.get().strip()
        device = self.var_inf_device.get().strip()

        def job():
            out_dir.mkdir(parents=True, exist_ok=True)
            pred_exe = self.runner.resolve_nnunet_exe(py, "nnUNetv2_predict")
            if not pred_exe:
                raise RuntimeError("未在所选 Python 环境中找到 nnUNetv2_predict。")

            with tempfile.TemporaryDirectory(prefix="brain_inf_", dir=str(get_ascii_temp_root())) as tmp_str:
                tmp = Path(tmp_str)
                t1_nii = self._ensure_nifti(Path(t1_raw), tmp, "T1") if t1_raw else None
                t2_nii = self._ensure_nifti(Path(t2_raw), tmp, "T2") if t2_raw else None
                swi_nii = self._ensure_nifti(Path(swi_raw), tmp, "SWI") if swi_raw else None

                if run_vent:
                    if not t1_nii:
                        raise RuntimeError("预测侧脑室必须提供新病例 T1 影像。")
                    in_v = tmp / "in_vent"
                    out_v = tmp / "out_vent"
                    in_v.mkdir()
                    out_v.mkdir()
                    shutil.copy2(t1_nii, in_v / "patient_0000.nii.gz")
                    folds = self.var_inf_vent_folds.get().strip().split()
                    cmd = [
                        pred_exe, "-i", str(in_v), "-o", str(out_v),
                        "-d", self.var_inf_vent_ds.get().strip(),
                        "-c", self.var_inf_vent_cfg.get().strip(),
                        "-tr", trainer, "-device", device, "-f", *folds,
                    ]
                    self.runner.run(cmd, env, log_fn=self.log)
                    pred_v = out_v / "patient.nii.gz"
                    if pred_v.exists():
                        dest_v = out_dir / "pred_ventricle_in_T1.nii.gz"
                        shutil.copy2(pred_v, dest_v)
                        self.log(f"[结果已保存] 侧脑室分割: {dest_v}")

                if run_nuc:
                    if not t2_nii:
                        raise RuntimeError("预测 STN/SN/RN 必须提供新病例 T2 影像。")
                    in_n = tmp / "in_nuc"
                    out_n = tmp / "out_nuc"
                    in_n.mkdir()
                    out_n.mkdir()
                    shutil.copy2(t2_nii, in_n / "patient_0000.nii.gz")

                    ch_idx = 1
                    tfm_path = tmp / "T1_to_T2.tfm"
                    if self.var_inf_nuc_dual.get() or self.var_inf_inv_t1.get():
                        if not t1_nii:
                            raise RuntimeError("启用 T1 通道或逆变换回 T1 空间时，必须同时提供 T1 影像。")
                        t1_in_t2 = tmp / "T1_registered_in_T2.nii.gz"
                        rigid_register_t1_to_t2(t1_nii, t2_nii, t1_in_t2, tfm_path, log_fn=self.log)
                        if self.var_inf_nuc_dual.get():
                            shutil.copy2(t1_in_t2, in_n / f"patient_{ch_idx:04d}.nii.gz")
                            ch_idx += 1

                    if self.var_inf_nuc_swi.get():
                        if not swi_nii:
                            raise RuntimeError("已勾选 SWI 通道，请提供新病例 SWI 影像。")
                        swi_in_t2 = tmp / "SWI_registered_in_T2.nii.gz"
                        swi_tfm = tmp / "SWI_to_T2.tfm"
                        rigid_register(t2_nii, swi_nii, swi_in_t2, swi_tfm, init_mode="physical", log_fn=self.log)
                        shutil.copy2(swi_in_t2, in_n / f"patient_{ch_idx:04d}.nii.gz")
                        ch_idx += 1

                    folds = self.var_inf_nuc_folds.get().strip().split()
                    cmd = [
                        pred_exe, "-i", str(in_n), "-o", str(out_n),
                        "-d", self.var_inf_nuc_ds.get().strip(),
                        "-c", self.var_inf_nuc_cfg.get().strip(),
                        "-tr", trainer, "-device", device, "-f", *folds,
                    ]
                    self.runner.run(cmd, env, log_fn=self.log)
                    pred_n = out_n / "patient.nii.gz"
                    if pred_n.exists():
                        dest_t2 = out_dir / "pred_STN_SN_RN_in_T2.nii.gz"
                        shutil.copy2(pred_n, dest_t2)
                        self.log(f"[结果已保存] 核团分割 (T2 空间): {dest_t2}")
                        if self.var_inf_inv_t1.get() and t1_nii and tfm_path.exists():
                            dest_t1 = out_dir / "pred_STN_SN_RN_in_T1.nii.gz"
                            apply_inverse_transform_to_mask(pred_n, t1_nii, tfm_path, dest_t1, log_fn=self.log)

        self._start_worker("新病例一键推理", job)


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    BrainNucleiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
