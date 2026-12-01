# 更新日志 (Changelog)

## v2.4.0 (2026-12-01)
* **全流程新增 SWI 模态支持（T1 + T2 + SWI 三模态）**：
  * Tab 1 配准新增 **`SWI → T2`** 及 **`一键配准 T1→T2 且 SWI→T2`** 选项，批量生成 `*_SWI_in_T2.nii.gz`。
  * Tab 2 任务 B 支持自由组合 **1 / 2 / 3 通道**（T2、配准 T1、配准 SWI），自动生成多通道 `imagesTr` 与 `dataset.json`。
  * Tab 3 训练器下拉框新增 **`nnUNetTrainerNoMirroring`**（防止左右核团翻转串位）。
  * Tab 4 新病例一键推理新增 **新病例 SWI** 输入与自动配准到 T2 通道。

## v2.3.0 (2026-12-01)
* **精准修复多核团 `.nrrd` 解析与文件匹配问题**：
  * Tab 2 默认标注关键字更新为 `T1seg`（任务 A）与 `T2seg`（任务 B），避免模糊关键字 `seg` 误匹配到 `Segmentation.SWIseg.nrrd`。
  * 全面升级 3D Slicer `.seg.nrrd` / `.nrrd` 解析：支持单层 3D、多层 3D VectorImage 与 4D 标注，并严格读取 `SegmentX_Name` 按解剖名称（如 `left_RN`、`left_SN`、`left_STN`、`right_RN`、`right_SN`、`right_STN`）全局对齐整数标签 ID 并写入 `dataset.json`。

## v2.2.0 (2026-12-01)
* **彻底根治 Windows 下 `blosc2` 中文路径报错**：
  * Tab 2 构建数据集时，自动将含中文/空格的病人文件夹名脱敏为纯英文 `Case001`、`Case002`... 并生成 `name_mapping.csv` 对照表。
  * Tab 3 新增 **「一键脱敏中文文件名（防 blosc2 报错）」** 按钮，可一键批量转换已有数据集。
  * 点击「步骤 1：预处理与规划」前自动检测中文文件名并弹窗询问一键脱敏，预处理默认加 `-np 4` 防止多进程冲突。
* **自动检测重名冲突**：预处理与训练前自动扫描 `raw/preprocessed/results` 是否存在同 ID 不同名的冲突文件夹，精准列出冲突路径。

## v2.1.0 (2026-12-01)
* 完整还原并模块化重构原版 4 大功能（DICOM 转 NIfTI + 双向刚性配准、3D Slicer 标注构建通用数据集、nnU-Net v2 训练、新病例一键推理与逆变换）。
* **漏洞修复 1**：修复 Tab 3 无法选择任务一/任务二的问题，取消 `501/502` 只读限制，新增自动扫描全部 `DatasetXXX` 任务及自由手动输入任务编号。
* **漏洞修复 2**：修复跳过预处理直接训练报“找不到文件”的问题，新增「训练前文件体检」自动检测 `nnUNet_preprocessed` 目录结构、`nnUNetPlans.json`、配置目录及旧版 `TaskXXX` 命名冲突。
* 新增续训 (`--c`)、保存验证集概率 (`--npz`) 及 macOS `mps` 设备支持。
* 体积从 41 MB 精简为纯源码 **~20 KB**，可直接拖拽上传 GitHub。

## v1.0.0 (2026-11-30)
* 初始 Windows 可执行版本 `BrainMRI_nnUNet_Tool_final.exe`。
