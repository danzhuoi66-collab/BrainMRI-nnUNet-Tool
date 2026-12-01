"""
DICOM 转 NIfTI 与 6 自由度刚性配准模块（基于 SimpleITK，支持中文路径安全中转）。
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional


def _require_sitk():
    try:
        import SimpleITK as sitk
        return sitk
    except ImportError as exc:
        raise RuntimeError(
            "未安装 SimpleITK，无法执行 DICOM 转换或刚性配准。\n"
            "请在你的 Python/Conda 环境中运行：pip install SimpleITK"
        ) from exc


def get_ascii_temp_root() -> Path:
    """返回纯 ASCII 临时目录，避免 Windows 下 SimpleITK 读取中文路径报错。"""
    candidates = [
        Path(tempfile.gettempdir()) / "brainmri_nnunet_tmp",
        Path("C:/Temp/brainmri_nnunet_tmp") if os.name == "nt" else Path("/tmp/brainmri_nnunet_tmp"),
    ]
    for p in candidates:
        try:
            str(p).encode("ascii")
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    fallback = Path(tempfile.gettempdir()) / "brainmri_nnunet_tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def is_nifti_file(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and (name.endswith(".nii.gz") or name.endswith(".nii"))


def _safe_read_image(sitk, path: Path, pixel_type=None):
    try:
        str(path).encode("ascii")
        if pixel_type is not None:
            return sitk.ReadImage(str(path), pixel_type)
        return sitk.ReadImage(str(path))
    except UnicodeEncodeError:
        with tempfile.TemporaryDirectory(dir=str(get_ascii_temp_root())) as tmp:
            suffix = ".nii.gz" if path.name.lower().endswith(".nii.gz") else path.suffix
            tmp_file = Path(tmp) / f"in{suffix}"
            shutil.copy2(path, tmp_file)
            if pixel_type is not None:
                return sitk.ReadImage(str(tmp_file), pixel_type)
            return sitk.ReadImage(str(tmp_file))


def _safe_write_image(sitk, image, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        str(out_path).encode("ascii")
        sitk.WriteImage(image, str(out_path))
    except UnicodeEncodeError:
        with tempfile.TemporaryDirectory(dir=str(get_ascii_temp_root())) as tmp:
            suffix = ".nii.gz" if out_path.name.lower().endswith(".nii.gz") else out_path.suffix
            tmp_file = Path(tmp) / f"out{suffix}"
            sitk.WriteImage(image, str(tmp_file))
            shutil.copy2(tmp_file, out_path)


def _safe_write_transform(sitk, transform, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        str(out_path).encode("ascii")
        sitk.WriteTransform(transform, str(out_path))
    except UnicodeEncodeError:
        with tempfile.TemporaryDirectory(dir=str(get_ascii_temp_root())) as tmp:
            tmp_file = Path(tmp) / "tx.tfm"
            sitk.WriteTransform(transform, str(tmp_file))
            shutil.copy2(tmp_file, out_path)


def _safe_read_transform(sitk, path: Path):
    try:
        str(path).encode("ascii")
        return sitk.ReadTransform(str(path))
    except UnicodeEncodeError:
        with tempfile.TemporaryDirectory(dir=str(get_ascii_temp_root())) as tmp:
            tmp_file = Path(tmp) / "tx.tfm"
            shutil.copy2(path, tmp_file)
            return sitk.ReadTransform(str(tmp_file))


def convert_dicom_dir_to_nifti(
    dicom_dir: Path,
    out_dir: Path,
    prefix: str = "",
    log_fn: Callable[[str], None] = print,
) -> list[Path]:
    """将单个包含 DICOM 序列的文件夹转换为 .nii.gz 文件列表。"""
    sitk = _require_sitk()
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = sitk.ImageSeriesReader()

    # 若路径含中文则先拷到 ASCII 临时目录读取
    work_dir = dicom_dir
    temp_ctx = None
    try:
        str(dicom_dir).encode("ascii")
    except UnicodeEncodeError:
        temp_ctx = tempfile.TemporaryDirectory(dir=str(get_ascii_temp_root()))
        work_dir = Path(temp_ctx.name) / "dcm"
        shutil.copytree(dicom_dir, work_dir)

    saved_files: list[Path] = []
    try:
        series_ids = reader.GetGDCMSeriesIDs(str(work_dir))
        if not series_ids:
            return []
        for idx, sid in enumerate(series_ids, start=1):
            dcm_files = reader.GetGDCMSeriesFileNames(str(work_dir), sid)
            if not dcm_files:
                continue
            reader.SetFileNames(dcm_files)
            image = reader.Execute()
            tag = f"{prefix}_" if prefix else ""
            suffix = f"series{idx}" if len(series_ids) > 1 else dicom_dir.name
            safe_name = f"{tag}{suffix}.nii.gz".replace(" ", "_")
            out_path = out_dir / safe_name
            _safe_write_image(sitk, image, out_path)
            saved_files.append(out_path)
            log_fn(f"[DICOM->NIfTI] 已输出: {out_path}")
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return saved_files


def batch_convert_dicom_patients(
    dicom_root: Path,
    nifti_out_root: Path,
    log_fn: Callable[[str], None] = print,
    stop_check: Optional[Callable[[], bool]] = None,
) -> int:
    """批量递归扫描病人 DICOM 子文件夹并转换为按病人归档的 NIfTI。"""
    nifti_out_root.mkdir(parents=True, exist_ok=True)
    total = 0
    patient_dirs = [p for p in sorted(dicom_root.iterdir()) if p.is_dir()]
    if not patient_dirs:
        patient_dirs = [dicom_root]

    for pdir in patient_dirs:
        if stop_check and stop_check():
            log_fn("[已中止] 批量 DICOM 转换已停止。")
            break
        out_pdir = nifti_out_root / pdir.name
        # 遍历该病人下所有包含文件的叶目录
        sub_dirs = [d for d in sorted(pdir.rglob("*")) if d.is_dir()]
        candidates = [pdir] + sub_dirs
        for cdir in candidates:
            if stop_check and stop_check():
                break
            files = convert_dicom_dir_to_nifti(cdir, out_pdir, prefix=cdir.name if cdir != pdir else "", log_fn=log_fn)
            total += len(files)
    return total


def rigid_register(
    fixed_path: Path,
    moving_path: Path,
    out_image_path: Path,
    out_tfm_path: Optional[Path] = None,
    init_mode: str = "physical",
    log_fn: Callable[[str], None] = print,
) -> Path:
    """6 自由度刚性配准（互信息 Mattes MI），将 moving 配准到 fixed 空间。"""
    sitk = _require_sitk()
    fixed = _safe_read_image(sitk, fixed_path, sitk.sitkFloat32)
    moving = _safe_read_image(sitk, moving_path, sitk.sitkFloat32)

    if init_mode == "geometry":
        initial_tx = sitk.CenteredTransformInitializer(
            fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
        )
    else:
        initial_tx = sitk.Euler3DTransform()

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.15)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=200,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial_tx, inPlace=False)

    final_tx = reg.Execute(fixed, moving)
    resampled = sitk.Resample(
        moving,
        fixed,
        final_tx,
        sitk.sitkLinear,
        0.0,
        moving.GetPixelID(),
    )
    _safe_write_image(sitk, resampled, out_image_path)
    if out_tfm_path is not None:
        _safe_write_transform(sitk, final_tx, out_tfm_path)
    log_fn(f"[配准完成] {moving_path.name} -> {fixed_path.name} | 输出: {out_image_path.name}")
    return out_image_path


def rigid_register_t1_to_t2(
    t1_path: Path,
    t2_path: Path,
    out_t1_in_t2: Path,
    out_tfm_path: Path,
    init_mode: str = "physical",
    log_fn: Callable[[str], None] = print,
) -> Path:
    return rigid_register(
        fixed_path=t2_path,
        moving_path=t1_path,
        out_image_path=out_t1_in_t2,
        out_tfm_path=out_tfm_path,
        init_mode=init_mode,
        log_fn=log_fn,
    )


def apply_inverse_transform_to_mask(
    mask_path: Path,
    reference_path: Path,
    tfm_path: Path,
    out_mask_path: Path,
    log_fn: Callable[[str], None] = print,
) -> Path:
    """将配准后空间的分割 Mask 通过逆变换映射回原始参考空间（最近邻插值保持整数标签）。"""
    sitk = _require_sitk()
    mask = _safe_read_image(sitk, mask_path)
    ref = _safe_read_image(sitk, reference_path)
    tx = _safe_read_transform(sitk, tfm_path)
    inv_tx = tx.GetInverse()
    warped = sitk.Resample(
        mask,
        ref,
        inv_tx,
        sitk.sitkNearestNeighbor,
        0,
        mask.GetPixelID(),
    )
    _safe_write_image(sitk, warped, out_mask_path)
    log_fn(f"[逆变换完成] 已将核团 Mask 映射回原始空间: {out_mask_path}")
    return out_mask_path


def _find_file_by_keyword(folder: Path, keyword: str, exclude_keywords: tuple[str, ...] = ()) -> Optional[Path]:
    kw = keyword.lower()
    for p in sorted(folder.iterdir()):
        if not is_nifti_file(p):
            continue
        lname = p.name.lower()
        if any(ex.lower() in lname for ex in exclude_keywords):
            continue
        if kw in lname:
            return p
    return None


def batch_rigid_register(
    patient_root: Path,
    t1_kw: str = "T1",
    t2_kw: str = "T2",
    swi_kw: str = "SWI",
    direction: str = "T1_to_T2",
    init_mode: str = "physical",
    log_fn: Callable[[str], None] = print,
    stop_check: Optional[Callable[[], bool]] = None,
) -> int:
    """
    批量对病人子文件夹中的 T1 / SWI / T2 执行刚性配准。
    支持方向:
      - T1_to_T2: 仅将 T1 配准到 T2
      - T2_to_T1: 仅将 T2 配准到 T1
      - SWI_to_T2: 仅将 SWI 配准到 T2
      - T1_AND_SWI_to_T2: 同时将 T1 和 SWI 配准到 T2（三模态核团训练推荐）
    """
    count = 0
    for pdir in sorted(patient_root.iterdir()):
        if not pdir.is_dir():
            continue
        if stop_check and stop_check():
            log_fn("[已中止] 批量刚性配准已停止。")
            break

        t1_file = _find_file_by_keyword(pdir, t1_kw, exclude_keywords=("_in_", "seg", "mask", "label")) if t1_kw else None
        t2_file = _find_file_by_keyword(pdir, t2_kw, exclude_keywords=("_in_", "seg", "mask", "label")) if t2_kw else None
        swi_file = _find_file_by_keyword(pdir, swi_kw, exclude_keywords=("_in_", "seg", "mask", "label")) if swi_kw else None

        if direction == "T2_to_T1":
            if not t1_file or not t2_file:
                log_fn(f"[跳过] {pdir.name}: 未同时匹配到 T1({t1_kw}) 与 T2({t2_kw})。")
                continue
            out_img = pdir / f"{pdir.name}_T2_in_T1.nii.gz"
            out_tfm = pdir / f"{pdir.name}_T2_to_T1.tfm"
            rigid_register(t1_file, t2_file, out_img, out_tfm, init_mode=init_mode, log_fn=log_fn)
            count += 1
        elif direction == "SWI_to_T2":
            if not swi_file or not t2_file:
                log_fn(f"[跳过] {pdir.name}: 未同时匹配到 SWI({swi_kw}) 与 T2({t2_kw})。")
                continue
            out_img = pdir / f"{pdir.name}_SWI_in_T2.nii.gz"
            out_tfm = pdir / f"{pdir.name}_SWI_to_T2.tfm"
            rigid_register(t2_file, swi_file, out_img, out_tfm, init_mode=init_mode, log_fn=log_fn)
            count += 1
        elif direction == "T1_AND_SWI_to_T2":
            if not t2_file:
                log_fn(f"[跳过] {pdir.name}: 未找到基准 T2({t2_kw})。")
                continue
            did_any = False
            if t1_file:
                rigid_register(
                    t2_file, t1_file, pdir / f"{pdir.name}_T1_in_T2.nii.gz", pdir / f"{pdir.name}_T1_to_T2.tfm",
                    init_mode=init_mode, log_fn=log_fn,
                )
                did_any = True
            else:
                log_fn(f"[警告] {pdir.name}: 未找到 T1({t1_kw})，仅继续检查 SWI。")
            if swi_file:
                rigid_register(
                    t2_file, swi_file, pdir / f"{pdir.name}_SWI_in_T2.nii.gz", pdir / f"{pdir.name}_SWI_to_T2.tfm",
                    init_mode=init_mode, log_fn=log_fn,
                )
                did_any = True
            else:
                log_fn(f"[警告] {pdir.name}: 未找到 SWI({swi_kw})。")
            if did_any:
                count += 1
        else:
            if not t1_file or not t2_file:
                log_fn(f"[跳过] {pdir.name}: 未同时匹配到 T1({t1_kw}) 与 T2({t2_kw})。")
                continue
            out_img = pdir / f"{pdir.name}_T1_in_T2.nii.gz"
            out_tfm = pdir / f"{pdir.name}_T1_to_T2.tfm"
            rigid_register(t2_file, t1_file, out_img, out_tfm, init_mode=init_mode, log_fn=log_fn)
            count += 1

    log_fn(f"[批量配准汇总] 共完成 {count} 例病人配准。")
    return count
