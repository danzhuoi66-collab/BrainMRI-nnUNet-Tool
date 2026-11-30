# BrainMRI nnU-Net Tool

一款面向脑影像（Brain MRI）与 `nnU-Net` 分割流程的 **Windows 图形化桌面小工具**（双击即用，无需配置 Python 环境）。

---

## 一、快速下载与使用（Windows）

1. 点击本页面右侧的 **[Releases](../../releases)**，下载最新版本的 **`BrainMRI_nnUNet_Tool_final.exe`**。
2. 直接双击运行即可使用。
   * *提示*：首次运行如遇到 Windows Defender / SmartScreen 提示“已保护你的电脑”，点击 **“更多信息” → “仍要运行”** 即可。

---

## 二、主要功能（可根据实际工具内容补充修改）

* 面向脑部 MRI（`.nii` / `.nii.gz`）的批量预处理 / `nnU-Net` 推理与结果整理
* 图形化界面操作，适合临床医生与科研人员在 Windows 电脑上直接使用
* 支持配合 3D Slicer / ITK-SNAP 查看和评估分割结果

---

## 三、系统要求

* **操作系统**：Windows 10 / Windows 11（64 位）
* **数据格式**：NIfTI（`.nii` / `.nii.gz`）
* **注意**：本工具仅用于科研与教学评估（For Research Use Only），请确保输入影像已完成患者隐私脱敏。

---

## 四、版本更新记录

详见 [CHANGELOG.md](./CHANGELOG.md)。

---

## 五、相关项目

* 配套 3D Slicer 核团勾画插件组合包：可与你的 `BrainNuclei-Slicer-Plugins` 仓库配合使用（本工具负责批量处理/推理，3D Slicer 插件负责临床核团审核、微调与打分）。
