"""
通用 nnU-Net v2 数据集构建模块：
- 支持直接读取 3D Slicer 保存的 .seg.nrrd / .nrrd 以及 .nii / .nii.gz 标注
- 自动将标注以最近邻插值对齐到主影像几何网格
- 自动扫描全部病例中的整数标签并生成符合 nnU-Net v2 规范的 dataset.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Optional

from core.dicom_reg import _require_sitk, _safe_read_image, _safe_write_image


def _is_safe_ascii_id(name: str) -> bool:
    try:
        name.encode("ascii")
        return " " not in name and all(c.isalnum() or c in ("_", "-") for c in name)
    except UnicodeEncodeError:
        return False


def sanitize_dataset_filenames(
    dataset_dir: Path,
    log_fn: Callable[[str], None] = print,
) -> tuple[int, Path]:
    """
    将 nnUNet_raw/DatasetXXX_Name 中含中文或空格的病例文件名批量重命名为
    Case001, Case002 ... 并保存 name_mapping.csv 对照表，彻底防止 Windows 下 blosc2 报错。
    """
    img_dir = dataset_dir / "imagesTr"
    lbl_dir = dataset_dir / "labelsTr"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise RuntimeError(f"目录缺少 imagesTr 或 labelsTr: {dataset_dir}")

    labels = sorted(lbl_dir.glob("*.nii.gz"))
    if not labels:
        raise RuntimeError(f"在 {lbl_dir} 中未找到 .nii.gz 标注文件。")

    # 第一遍：先加临时前缀避免重名冲突
    plan = []
    for idx, lbl in enumerate(labels, start=1):
        old_id = lbl.name[:-7]
        new_id = f"Case{idx:03d}"
        plan.append((old_id, new_id))

    for old_id, new_id in plan:
        src_lbl = lbl_dir / f"{old_id}.nii.gz"
        if src_lbl.exists():
            src_lbl.rename(lbl_dir / f"__tmp_{new_id}.nii.gz")
        for ch in ("0000", "0001", "0002", "0003"):
            src_img = img_dir / f"{old_id}_{ch}.nii.gz"
            if src_img.exists():
                src_img.rename(img_dir / f"__tmp_{new_id}_{ch}.nii.gz")

    # 第二遍：去掉临时前缀落盘最终名称
    rows = []
    for old_id, new_id in plan:
        tmp_lbl = lbl_dir / f"__tmp_{new_id}.nii.gz"
        if tmp_lbl.exists():
            tmp_lbl.rename(lbl_dir / f"{new_id}.nii.gz")
        for ch in ("0000", "0001", "0002", "0003"):
            tmp_img = img_dir / f"__tmp_{new_id}_{ch}.nii.gz"
            if tmp_img.exists():
                tmp_img.rename(img_dir / f"{new_id}_{ch}.nii.gz")
        rows.append([new_id, old_id])

    map_path = dataset_dir / "name_mapping.csv"
    with open(map_path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["new_case_id", "original_name"])
        w.writerows(rows)

    log_fn(f"[脱敏完成] 共重命名 {len(rows)} 例为 Case001~Case{len(rows):03d}，对照表: {map_path}")
    return len(rows), map_path


def _match_image_file(folder: Path, keyword: str, exclude: tuple[str, ...] = ()) -> Optional[Path]:
    kw = keyword.lower().strip()
    if not kw:
        return None
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        lname = p.name.lower()
        if not (lname.endswith(".nii.gz") or lname.endswith(".nii")):
            continue
        if any(ex.lower() in lname for ex in exclude):
            continue
        if kw in lname:
            return p
    return None


def _match_label_file(folder: Path, keyword: str) -> Optional[Path]:
    kw = keyword.lower().strip()
    if not kw:
        return None
    valid_exts = (".seg.nrrd", ".nrrd", ".nii.gz", ".nii")
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        lname = p.name.lower()
        if not any(lname.endswith(ext) for ext in valid_exts):
            continue
        if kw in lname:
            return p
    return None


def _extract_slicer_segments_or_labels(sitk, np, lbl, global_name_to_id: dict[str, int]):
    """
    智能解析 3D Slicer 导出的 .seg.nrrd / .nrrd 或普通 .nii.gz 标注：
    - 若包含 Slicer 元数据 (SegmentX_Name / SegmentX_Layer / SegmentX_LabelValue)，
      严格按解剖名称映射到全局一致的整数标签 ID（防止不同病人画核团顺序不同导致标签串位），
      同时完美兼容单层 3D、多层 3D VectorImage 及 4D 标注。
    - 否则按常规整数标签图处理。
    """
    meta_keys = set(lbl.GetMetaDataKeys())
    seg_indices = sorted(
        {
            int(k[len("Segment") : k.index("_Name")])
            for k in meta_keys
            if k.startswith("Segment") and k.endswith("_Name") and k[len("Segment") : k.index("_Name")].isdigit()
        }
    )

    arr = sitk.GetArrayFromImage(lbl)
    n_comp = lbl.GetNumberOfComponentsPerPixel()

    if seg_indices:
        if lbl.GetDimension() == 4:
            spatial_shape = arr.shape[1:]
            def get_layer(layer_idx: int):
                return arr[layer_idx]
        elif n_comp > 1:
            spatial_shape = arr.shape[:-1]
            def get_layer(layer_idx: int):
                return arr[..., layer_idx]
        else:
            spatial_shape = arr.shape
            def get_layer(layer_idx: int):
                return arr

        merged = np.zeros(spatial_shape, dtype=np.uint8)
        present_ids: list[int] = []
        for si in seg_indices:
            raw_seg_name = lbl.GetMetaData(f"Segment{si}_Name").strip()
            norm_name = raw_seg_name.replace(" ", "_") or f"segment_{si}"
            layer_idx = int(lbl.GetMetaData(f"Segment{si}_Layer")) if f"Segment{si}_Layer" in meta_keys else 0
            label_val = int(lbl.GetMetaData(f"Segment{si}_LabelValue")) if f"Segment{si}_LabelValue" in meta_keys else 1

            layer_arr = get_layer(layer_idx)
            mask = layer_arr == label_val
            if not np.any(mask):
                continue
            if norm_name not in global_name_to_id:
                global_name_to_id[norm_name] = len(global_name_to_id) + 1
            gid = global_name_to_id[norm_name]
            merged[mask] = gid
            present_ids.append(gid)

        out_img = sitk.GetImageFromArray(merged)
        if lbl.GetDimension() == 4:
            out_img.SetOrigin(lbl.GetOrigin()[:3])
            out_img.SetSpacing(lbl.GetSpacing()[:3])
            d4 = lbl.GetDirection()
            out_img.SetDirection((d4[0], d4[1], d4[2], d4[4], d4[5], d4[6], d4[8], d4[9], d4[10]))
        else:
            out_img.SetOrigin(lbl.GetOrigin())
            out_img.SetSpacing(lbl.GetSpacing())
            out_img.SetDirection(lbl.GetDirection())
        return out_img, sorted(set(present_ids))

    if lbl.GetDimension() == 4:
        merged = np.zeros(arr.shape[1:], dtype=np.uint8)
        for idx in range(arr.shape[0]):
            merged[arr[idx] > 0] = idx + 1
        out_img = sitk.GetImageFromArray(merged)
        out_img.SetOrigin(lbl.GetOrigin()[:3])
        out_img.SetSpacing(lbl.GetSpacing()[:3])
        d4 = lbl.GetDirection()
        out_img.SetDirection((d4[0], d4[1], d4[2], d4[4], d4[5], d4[6], d4[8], d4[9], d4[10]))
        return out_img, [int(v) for v in np.unique(merged) if int(v) > 0]

    if n_comp > 1:
        merged = np.zeros(arr.shape[:-1], dtype=np.uint8)
        for idx in range(n_comp):
            merged[arr[..., idx] > 0] = idx + 1
        out_img = sitk.GetImageFromArray(merged)
        out_img.SetOrigin(lbl.GetOrigin())
        out_img.SetSpacing(lbl.GetSpacing())
        out_img.SetDirection(lbl.GetDirection())
        return out_img, [int(v) for v in np.unique(merged) if int(v) > 0]

    return lbl, [int(v) for v in np.unique(arr) if int(v) > 0]


def build_universal_dataset(
    patient_root: Path,
    nnunet_raw_dir: Path,
    dataset_id: int,
    dataset_name: str,
    primary_img_kw: str,
    label_kw: str,
    secondary_img_kw: str = "",
    use_dual_channel: bool = False,
    tertiary_img_kw: str = "",
    use_swi_channel: bool = False,
    log_fn: Callable[[str], None] = print,
) -> Path:
    """从按病人分目录的数据构建 nnU-Net v2 标准 DatasetXXX_Name 目录（支持 1/2/3 通道：如 T2 + T1_in_T2 + SWI_in_T2）。"""
    sitk = _require_sitk()
    import numpy as np

    clean_name = dataset_name.strip().replace(" ", "_") or f"Task{dataset_id}"
    ds_dir = nnunet_raw_dir / f"Dataset{int(dataset_id):03d}_{clean_name}"
    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    # 重建时先清空目录中旧的 .nii.gz 文件，防止新旧病例叠加导致数量翻倍
    for old_dir in (images_tr, labels_tr):
        for old_file in old_dir.glob("*.nii*"):
            old_file.unlink()

    all_label_ids: set[int] = set()
    global_name_to_id: dict[str, int] = {}
    case_count = 0
    mapping_rows: list[list[str]] = []

    extra_specs: list[tuple[str, str]] = []
    if use_dual_channel and secondary_img_kw.strip():
        extra_specs.append(("T1_reg", secondary_img_kw.strip()))
    if use_swi_channel and tertiary_img_kw.strip():
        extra_specs.append(("SWI_reg", tertiary_img_kw.strip()))

    for pdir in sorted(patient_root.iterdir()):
        if not pdir.is_dir():
            continue

        img0_path = _match_image_file(pdir, primary_img_kw, exclude=(label_kw, "mask", "seg"))
        lbl_path = _match_label_file(pdir, label_kw)
        if not img0_path or not lbl_path:
            log_fn(f"[跳过] {pdir.name}: 未同时找到主影像({primary_img_kw})与标注({label_kw})。")
            continue

        extra_paths: list[Path] = []
        missing_extra = False
        for tag, kw in extra_specs:
            ep = _match_image_file(pdir, kw, exclude=(label_kw, "mask", "seg"))
            if not ep:
                log_fn(f"[跳过] {pdir.name}: 已启用 {tag} 通道但未找到文件({kw})。")
                missing_extra = True
                break
            extra_paths.append(ep)
        if missing_extra:
            continue

        # 自动保证病例 ID 为纯 ASCII 英文（防止 Windows 下 SimpleITK / blosc2 中文路径报错）
        raw_name = pdir.name.strip()
        if _is_safe_ascii_id(raw_name):
            case_id = raw_name
        else:
            case_id = f"Case{case_count + 1:03d}"
        mapping_rows.append([case_id, raw_name])
        img0 = _safe_read_image(sitk, img0_path)
        lbl_raw = _safe_read_image(sitk, lbl_path)
        lbl_parsed, _ = _extract_slicer_segments_or_labels(sitk, np, lbl_raw, global_name_to_id)

        # 最近邻重采样确保标注与主影像尺寸、原点、方向严格一致
        lbl_aligned = sitk.Resample(
            lbl_parsed,
            img0,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        arr_lbl = sitk.GetArrayFromImage(lbl_aligned)
        unique_vals = [int(v) for v in np.unique(arr_lbl) if int(v) > 0]
        all_label_ids.update(unique_vals)

        _safe_write_image(sitk, img0, images_tr / f"{case_id}_0000.nii.gz")
        for ch_idx, ep in enumerate(extra_paths, start=1):
            img_extra = _safe_read_image(sitk, ep)
            img_extra_aligned = sitk.Resample(
                img_extra, img0, sitk.Transform(), sitk.sitkLinear, 0.0, img_extra.GetPixelID()
            )
            _safe_write_image(sitk, img_extra_aligned, images_tr / f"{case_id}_{ch_idx:04d}.nii.gz")
        _safe_write_image(sitk, lbl_aligned, labels_tr / f"{case_id}.nii.gz")

        case_count += 1
        log_fn(f"[已加入] {case_id} ({lbl_path.name} | {1 + len(extra_paths)}通道) | 检测到前景标签: {unique_vals}")

    if case_count == 0:
        raise RuntimeError(f"未在 {patient_root} 中构建出任何有效病例，请检查影像关键字与标注关键字。")

    channel_names = {"0": primary_img_kw.strip() or "Modal0"}
    for ch_idx, (tag, kw) in enumerate(extra_specs, start=1):
        channel_names[str(ch_idx)] = kw or tag

    labels_dict: dict[str, int] = {"background": 0}
    if global_name_to_id:
        for seg_name, gid in sorted(global_name_to_id.items(), key=lambda kv: kv[1]):
            if gid in all_label_ids:
                labels_dict[seg_name] = gid
    else:
        for lid in sorted(all_label_ids):
            labels_dict[f"label_{lid}"] = lid

    ds_json = {
        "channel_names": channel_names,
        "labels": labels_dict,
        "numTraining": case_count,
        "file_ending": ".nii.gz",
    }
    (ds_dir / "dataset.json").write_text(json.dumps(ds_json, indent=2, ensure_ascii=False), encoding="utf-8")
    map_path = ds_dir / "name_mapping.csv"
    with open(map_path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["case_id", "original_folder_name"])
        w.writerows(mapping_rows)
    log_fn(f"[构建完成] {ds_dir} | 病例数: {case_count} | 标签: {labels_dict} | 对照表: {map_path.name}")
    return ds_dir
