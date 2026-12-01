[README.md](https://github.com/user-attachments/files/35679995/README.md)
# 通用脑影像处理与 nnU-Net v2 训练工具 (v2.4 三模态全流程版)

跨平台（**Windows & macOS 通用**）脑影像处理与 `nnU-Net v2` 训练/推理图形化工具，支持 **T1 + T2 + SWI 三模态**全流程，源码仅 ~30 KB，解压双击即用。

---

## 一、4 大核心功能

1. **Tab 1：DICOM 转 NIfTI 与双向/三模态刚性配准**
   * 支持按病人子文件夹批量 DICOM 转 `.nii.gz`，可一键联动配准。
   * 支持 6 自由度刚性配准（`T1→T2`、`SWI→T2`、**一键同时配准 `T1→T2` 且 `SWI→T2`**、`T2→T1`），支持物理坐标 (`physical`) 与几何中心 (`geometry`) 两种初始化方式，自动兼容 Windows 中文路径。
2. **Tab 2：构建通用 nnU-Net 数据集（自动脱敏 + 多核团名称对齐）**
   * 完美支持 **3D Slicer `.seg.nrrd` / `.nrrd`** 与 `.nii.gz` 标注，按 `SegmentX_Name` 自动全局对齐多核团（如左/右 RN、SN、STN）标签编号，默认关键字为 `T1seg` / `T2seg`。
   * 任务 B 支持自由组合 **1 / 2 / 3 通道**（T2、配准 T1、配准 SWI）。
   * 重建时自动清空旧文件，并将中文病人文件夹名自动脱敏为 `Case001~CaseNNN`（同时保存 `name_mapping.csv` 对照表），从源头杜绝 Windows `blosc2` 中文路径报错。
3. **Tab 3：nnU-Net v2 模型训练**
   * 自动扫描 `nnUNet_raw / nnUNet_preprocessed / nnUNet_results` 下的所有 `DatasetXXX` 任务，同时支持手动输入任意任务号。
   * 支持**跳过预处理直接训练**，内置 **「一键脱敏中文文件名」**、**「训练前文件体检」**（自动检查重名冲突、缺失文件及旧版 `TaskXXX` 命名）、续训（`--c`）、`nnUNetTrainerNoMirroring`（防左右翻转）及 Mac `mps` 设备。
4. **Tab 4：新病例一键推理**
   * 支持 `.nii.gz` 或 DICOM 文件夹输入，一键完成：自动转换 → T1/SWI 配准到 T2 → 侧脑室（T1）与核团（T2 / T2+T1 / T2+T1+SWI）预测 → 核团逆变换回 T1 空间保存。

---

## 二、零代码使用方法

1. 下载并全部解压压缩包。
2. 双击启动：
   * **Windows**：双击 **`Start_Windows.bat`**
   * **macOS**：右键 **`双击启动_Mac.command`** → 打开
3. 在顶部选好你的 `Python/nnU-Net 路径` 与 `nnUNet_raw / nnUNet_preprocessed / nnUNet_results` 目录，点 **「保存环境配置」**（自动记忆，下次无需重选）。
