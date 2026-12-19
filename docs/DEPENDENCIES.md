# 依赖与版本说明

## 1. OpenRadioss 求解器

| 项 | 值 |
|---|---|
| 上游 | https://github.com/OpenRadioss/OpenRadioss |
| 版本描述 | `latest-20260728-118-g2a2467739` |
| commit | `2a24677398e934e5cd38b5fde1e6c9c37ac1d07a` |
| 外部库 | extlib v75（`EXTLIB_VERSION.json`，交付日期 2026-09-01） |
| 构建 | CMake；Linux x86-64 使用 `gfortran`/GCC，Windows 见 `build_windows.bat`、`CMakeSettings.json` |
| 许可证 | GNU AGPL-3.0-or-later（`LICENSE.md`、`COPYRIGHT.md`） |

构建说明见 `FEM/Fortran/OpenRadioss/INSTALL.md` 与 `HOWTO.md`。本仓库**不含** extlib 压缩包、编译产物和求解器二进制；需按上游说明自行获取 extlib v75。

## 2. Python 依赖

核心算法与脚本使用的第三方包（由入库脚本 import 扫描得出）：

| 包 | 用途 | 备注 |
|---|---|---|
| `numpy` | 数组与线性代数 | 必需 |
| `scipy` | `linalg`（cholesky/cho_solve/cho_factor）、`spatial.distance.cdist`、`stats.qmc`、`integrate` | 必需 |
| `joblib` | GP 模型序列化 | 必需 |
| `psutil` | 进程/资源检查 | 必需 |
| `threadpoolctl` | BLAS 线程控制 | 仓库内 `c2f/deployment/code/threadpoolctl.py` 为自带副本 |
| `matplotlib` | 结果可视化 | 绘图脚本需要 |
| `Pillow` (PIL) | 图像生成 | 部分可视化脚本需要 |

Python 版本：3.9+（脚本使用 `from __future__ import annotations`、`pathlib`、`dataclasses`）。各版本 `code/` 目录下多为自包含模块，依赖同目录内的 `body_gp.py`、`experiment.py`、`rollout.py` 等，不应单独提取文件运行。

## 3. 第三方源码再分发审计

- **OpenRadioss 本体**：AGPL-3.0-or-later。Copyright (C) 2026 SISW Siemens Industry Software Inc. 及上游贡献者。上游许可证文本、版权声明、`CODE_OF_CONDUCT.md`、`CONTRIBUTING.md` 均随源码保留。
- **extlib**：未入库。extlib v75 由上游单独发布，使用前须阅读其自身许可；常见组件含 LAPACK（BSD 风格）、hm_reader 等，不得假定与 OpenRadioss 同许可。
- **hm_cfg_files**：OpenRadioss 分发中的 LS-DYNA 关键字配置（约 2,492 个文件），按上游许可随源码保留。
- **Python 包**：均未随仓库打包，通过 pip 安装，遵循各自许可证。
- **NURBS/GPTS 桥接**：`c2f/learning/boundary_gp_v57/code/` 与 `c2f/feedback/w01/runs/` 中的 `*.cpp/*.hpp` 为项目自有代码，含历史冻结源码。

## 4. 需项目负责人确认

- AGPL-3.0 对本仓库公开发布的影响（尤其与闭源脚本/数据混合分发时）。
- extlib v75 及其中第三方组件的再分发是否需要单独声明。
