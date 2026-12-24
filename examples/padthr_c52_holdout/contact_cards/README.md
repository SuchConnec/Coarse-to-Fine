# C52 / F16 Starter 接触卡（PADTHR_0000.rad）

本目录提供 18.25° 与 19.75° 两档留出工况的 **C52（52 单元粗网格）** 与 **F16（26,624 单元细解）** 原始 Starter 接触卡与对应几何模型，可直接作为 OpenRadioss 输入核查接触定义。

| 文件 | 说明 |
|---|---|
| `a18p25/C52_PADTHR_0000.rad` | 18.25° 粗网格 Starter（34,578 B），含 `/INTER/TYPE24/2` 接触卡 |
| `a18p25/F16_PADTHR_0000.rad` | 18.25° 细解 Starter（4,435,204 B），含相同 TYPE24 接触卡 + 细化地形 |
| `a19p75/C52_PADTHR_0000.rad` | 19.75° 粗网格 Starter |
| `a19p75/F16_PADTHR_0000.rad` | 19.75° 细解 Starter |
| `*/{C52,F16}_PADTHR_0001.rad` | 对应 Engine 卡（216 B，`/TFILE/4` = 20 μs） |
| `*/{C52,F16}_model.npz` | 生成接触卡所需的节点/单元/地形几何（0-based 索引） |

## 接触卡要点

- `/INTER/TYPE24/2`：后跟用 `/RWALL/PLANE/1` 无摩擦地面（节点组 201），前掌用显式节点到 `/SURF/SEG/990` 固定地形；`Iedge=0`（无边接触），`gap=10 μm`，`VISs=0.05`（数值接触阻尼，非材料滞回），`stiffness_scale=1.0`。
- `/MAT/ELAST/2` + `/PROP/SHELL/2`：固定地形弹性支撑，`E=100 MPa`、`ν=0.3`、厚度 `DEPTH=0.05 m`，用于设置数值接触刚度。
- 节点组 990 + `/BCS/990` 固定地形；`/SURF/SEG/990` 朝 +Y 定向。
- 传感器：`/TH/RWALL/3`（FNY，后跟）、`/TH/INTER/5`（FNX/FNY/FNZ/MZ，前掌 TYPE24）、`/TH/INTER/6`（接触弹/摩擦能）、`/TH/NODE/7`（地形固定性检查）。
- 参数来源见 `dual_pad_landing_r01/threshold.py:type24_card()` 的注释（2023 COMAN TYPE24 参数选择）。

## 逐字节复现

```bash
python scripts/generate_contact_card.py \
    --model contact_cards/a18p25/C52_model.npz \
    --out PADTHR_0000.rad
```

以上四份 `*_PADTHR_0000.rad` 均已用该脚本验证为**逐字节一致**。原始生成链脚本见 `../scripts/`。

来源：`F:/Coarse-to-Fine/PADTHR-C2F/c52_gp_angle_holdout_20261129_r01/{a18p25,reference_pd,raw,references}/`。
