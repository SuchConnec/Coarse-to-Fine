# handoff.md — 研究进度、技术决策与已知问题

本文件是入库时点的研究交接快照。详细历史记录见 `docs/source_notes/` 与原始 `FEM/handoff.md`（未入库，保留在科研项目目录中）。

## 当前研究进度（截至 2026-12-18）

- **主线**：粗网格 FEM + 学习修正力。以粗网格物理时间为主时间轴，用细网格结果构造真实修正力，训练 GP 并反馈到粗网格，实现自主闭环。
- **W01 弹性轮越障**：已建立粗网格预载与越障算例（`examples/radioss/w01_preload_v02/`），完成 2 μs 名义力、仅用粗网格状态的 GP 反馈、90 ms 闭环、多档速度数据集与留出验证。根问题仍是"用粗网格偏离后的恢复样本训练 GP"与参考预测的证据链。
- **PALP01 偏心触探**：机器人偏心触探硅胶内硬块；`examples/palp01/` 入库 11 帧训练样本（压入/保压/回撤）。已有增量补力实测与论文判断（`docs/source_notes/increment_identifiability_20261218.md`）。
- **全场预测与在线积分**：2026-12-18 列为投稿前最高优先级，框架见 `docs/source_notes/full_field_increment_20261218.md`，恢复代码见 `c2f/learning/autonomous_residual_gp_v101/recover.py`。
- **COMAN 足底气室**：已有三气室减震足底与 `coman_c2f_v01/v02` 脚本，但缺少自包含的最小样本与运行说明，**本次未作为入库算例**（见 `REPOSITORY_AUDIT.md`）。
- **LUG01 销轴—耳板**：快速粗网格 + 真实修正力 + GP 链路已验证；未作为本次入库算例。
- **EJS01 星形弹性关节 / PADTHR / SOLE01**：历史探索分支，未入库。

## 关键技术决策

1. **上游版本**：OpenRadioss `latest-20260728-118-g2a2467739`，commit `2a24677398e934e5cd38b5fde1e6c9c37ac1d07a`，extlib v75。
2. **源码布局**：保持上游相对路径 `FEM/Fortran/OpenRadioss/`，便于与上游 diff 对照；不重构目录。
3. **修改范围**：5 个修改文件 + 6 个新增 Fortran 子程序，全部保留完整内容并校验 SHA-256（见 `OPENRADIOSS_SOURCE.json`）。
4. **数据分层**：仅入库代表性样本与结果节选；全量轨迹、GP 缓存、求解输出留在原项目目录。
5. **算法版本**：`c2f/learning/` 按历史版本保留代码，不合并、不覆盖；基线记录见 `CURRENT_BASELINE.json`。
6. **不引入 Git LFS**。

## 已知问题与风险

1. **绝对路径依赖**：36 个文件含 `D:/2026Spring/...`、`/mnt/f/...` 或 `C:/Users/win10/...` 的历史路径，其中算法脚本 30 个。为不改变程序逻辑未改写；复现需路径映射。
2. **求解器二进制未入库**：复算需要自行构建 OpenRadioss 扩展版并提供 extlib v75；W01 的 GPTS Engine 还依赖 `panel_impact_v157` 版本的桥接代码（见算例 README）。
3. **COMAN 与 LUG01 未入库**：缺少自包含样本，待项目负责人决定是否补充。
4. **AGPL-3.0 合规**：OpenRadioss 为 AGPL-3.0，本仓库公开前需项目负责人确认再分发合规（见 `docs/DEPENDENCIES.md`）。
5. **研究结论的证据边界**：全场预测与在线积分仍是投稿前待联合论证的根本问题；入库数据只支持趋势核查，不支持完整训练/评测复现。
6. **git 身份**：原项目目录中存在一个由其他用户创建的 `gitlab_import_20261219/` 暂存目录（git init，无 remote），本次入库未使用其内容作为 git 历史，仅复用其已整理的算例样本。

## 下一步建议

1. 项目负责人 review `REPOSITORY_AUDIT.md`，确认待决策项。
2. 批准后提交并推送；随后可考虑补充 COMAN 最小算例与路径映射脚本。
3. 持续开发时遵循 `AGENTS.md`，新算法开新版本目录，数据入库先登记清单。
