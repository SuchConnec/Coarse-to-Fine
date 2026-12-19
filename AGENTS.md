# AGENTS.md — 后续 AI Agent 协作规范

本文件约定后续 AI Agent 在本仓库中的行为边界。请在动手前完整阅读 `README.md`、`handoff.md`、`REPOSITORY_AUDIT.md`。

## 项目性质

这是一个**科研存档 + 在研仓库**：包含修改后的 OpenRadioss 求解器源码、C2F 学习修正力算法、代表性算例和研究笔记。代码以 Fortran/C++ 为主，算法脚本为 Python。大量结论来自历史实验，文件精神路径与当前仓库路径并不总是一致。

## 硬性约束

1. **不得 force push，不得重写已发布历史。** 远程 `main` 已有初始提交，所有工作基于 `git clone` 的独立副本进行。
2. **不得提交密钥、Token、密码、私钥、云凭证。** 提交前运行敏感信息扫描。
3. **保留上游许可证与版权声明。** `FEM/Fortran/OpenRadioss/` 为 AGPL-3.0；修改该文件前确认合规，不要删除 `LICENSE.md`、`COPYRIGHT.md` 或文件头版权注释。
4. **不擅自重构核心算法、不改变现有程序逻辑。** 本仓库是研究记录，历史版本（如 `c2f/learning/*`）具有证据价值。算法改动须显式开新版本目录，不要就地改动历史版本。
5. **不上传全量历史数据、GP 模型缓存、大规模求解输出。** 新增数据须遵循 `docs/DATA_INVENTORY.md` 的抽样原则，并在该清单登记来源与哈希。
6. **不引入 Git LFS**，除非有无法替代的大型必要文件，且需在 `REPOSITORY_AUDIT.md` 单独说明并经项目负责人批准。

## 目录职责

| 路径 | 职责 | 改动要求 |
|---|---|---|
| `FEM/Fortran/OpenRadioss/` | 修改后的求解器源码 | 保持上游布局；任何修改同步更新 `OPENRADIOSS_SOURCE.json` 与 `provenance/OPENRADIOSS_PATCH.diff` |
| `FEM/Fortran/force_correction_pipeline/` | 自由度映射、真实修正力生成 | 保持脚本间接口一致 |
| `c2f/learning/` | GP/自主闭环/全场恢复代码版本 | 按版本目录组织，不覆盖旧版本 |
| `c2f/deployment/` | 数据生成流水线源码 | 不含运行时二进制、seeds、hm_cfg_files |
| `c2f/feedback/w01/` | W01 反馈与 PD 稳定化源码 | 保留 `runs/` 中的冻结源码，不上传运行产物 |
| `examples/` | 代表性算例与样本 | 保留 `README.md`、`SHA256SUMS`/`manifest.json` |
| `docs/` | 文档 | 结构变更时同步更新 README |

## 工作流程

1. 确认当前分支与工作区状态：`git status -sb`。
2. 在独立工作副本中修改；不要改动原始科研项目目录 `D:/2026Spring/Coarse-to-Fine/`。
3. 提交前检查：`git status`、文件体积、大文件/二进制、绝对路径、敏感信息、许可证。
4. 提交信息写明动机、影响范围和验证方式；不提交调试产物。
5. 推送前须经项目负责人 review 和明确批准。

## 已知陷阱

- **绝对路径**：部分历史脚本硬编码 `D:/2026Spring/Coarse-to-Fine/...` 或 `/mnt/f/Coarse-to-Fine/...`。这是历史事实，不要静默改写；复现时按 `docs/REPRODUCTION.md` 设置路径映射。
- **路径语义**：`c2f/feedback/w01/runs/` 下是冻结源码，不是运行输出；删除会破坏脚本引用。
- **双重位置**：W01 算例同时存在于 `examples/radioss/w01_preload_v02/`（入库样本）与 `c2f/feedback/w01/`（算法源码）。前者是数据，后者是代码，职责不同。
- **空文件有意义**：`otto_gpts.on` 为空但必须保留（启用标志）。
- **GP 模型**：`CURRENT_BASELINE.json` 指向的 `v93` 为历史基线，模型文件不入库。

## 待确认决策

见 `REPOSITORY_AUDIT.md` 第 9 节。未获批准前不要自行处理这些事项。
