# 待确认｜线弹性 FEM 误差动力学与离线 PD 选择：OpenRadioss 对齐版

修订日期：2026-12-07。**状态：待确认。** 本文对齐当前 A000_LE10 的原生运动更新时间层，并区分原生阻尼、数值阻尼与外加 PD。完整原生状态的误差认证、GP 未见工况校准及部署范围仍待验证。既有单算例回放支持局部传播预测，不能代替这些验证。

目标：在离线阶段测量原生响应、估计预测误差，比较无 PD 与有 PD 两种方案，冻结部署选择和增益；在线根据当前粗状态计算已选定的反馈力。

## 1. 适用范围与原生阻尼

只讨论**线弹性材料**：不包含塑性、损伤或黏弹性本构。允许接触活动集、法向和构形变化；这些变化会使总力非线性、切线时变。材料线弹性不等于整个离散系统线性，也不保证数值算法没有内部状态。

本文的位移—速度矩阵适用于：当前显式 Lagrange 推进、固定且已消去约束的独立自由度、固定正定质量矩阵 \(M\)、给定原生时间步序列、逐步施力，以及可在局部闭合为位移—速度函数的原生合力。当前 A000_LE10 使用 196 个自由 XY 分量，\(M\) 为对应的集中质量矩阵。

### 1.1 OpenRadioss 是否有阻尼

**有。线弹性材料可以与阻尼同时使用。** 应依据输入卡、Starter 实际解析和启用的力计算分支判断。

| 来源 | 含义 | 本次 A000_LE10 |
|---|---|---|
| /DAMP 等原生阻尼设置 | 可指定质量、刚度比例阻尼；经典 Rayleigh 表达为 \(C=\alpha M+\beta K\)，具体离散实现仍须核对 | 实际 Starter 输出 NDAMP=0，未启用该项 |
| 单元数值阻尼 | 用于抑制单元的数值振荡，不等同于材料黏性 | QBAT 的 dn=1e-20，接近零；实际解析已核实 |
| 接触速度项 | 是否存在取决于具体接触实现 | 当前自定义 GPTS 接触核不使用速度，无额外接触速度阻尼 |
| 外加 PD 的 D 项 | 相对预测参考速度的反馈，\(-k_dM(w-\hat w^\star)\) | 仅有 PD 的回放启用，由包装器另行加入 |

原始 A000 的 QBAT 卡中 dn=0 会使用默认值 \(10^{-3}\)，不能解释为关闭数值阻尼；A000_LE10 使用很小的正值避开这一默认行为。当前未配置 /DYREL、/ADYREL、/KEREL 动态松弛卡。

Rayleigh 阻尼选项和 QBAT 数值阻尼定义分别见官方 [/DAMP 说明](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/damp_starter_r.htm) 与 [/PROP/TYPE1 说明](https://2025.help.altair.com/2025/hwsolvers/rad/topics/solvers/rad/prop_type1_shell_starter_r.htm)；本次是否启用仍以第 9 节的实际输入与日志为准。

后文的

$$
C_n=-\left.\frac{\partial F_n}{\partial w}\right|_\star
\tag{1}
$$

表示约化原生力的**局部速度敏感矩阵**。只有力确实包含线性黏性项 \(-Cw\) 时，它才直接对应通常的阻尼矩阵。不能由软件“支持阻尼”就假定当前模型有恒定正定 \(C\)，也不能把全部算法速度敏感性都解释为物理耗散。

当前实验使用 \(C_n\approx0\) 的近零原生阻尼局部模型。已有初始构形诊断测得 \(\|C_{\rm rate}\|_F\approx3.83\times10^{-10}\ {\rm N\,s/m}\)；该诊断比较相容驱动与后续保持段，历史状态不完全相同，因此不是严格的冻结状态偏导测量，也不能证明整条碰撞轨迹上 \(C_n=0\)。它与输入配置共同支持本轮近似，推广时仍需检查速度响应。

### 1.2 需要扩展状态的情况

若应变增量、单元转架、接触缓存或其他算法历史不能由当前位移与速度唯一确定，应保留完整状态 \(s=(q,w,z)\)。材料线弹性并不免除这一要求。状态依赖的时间步、质量缩放、额外约束投影或反馈保持器，也须纳入实际单步算子；不能直接使用后文的 \(2d\) 维矩阵。

尤其是当前源码中的 /DAMP 处理位于 ACCELE 之后、VELOCITY 之前，并可使用前步保存状态直接修改加速度。开启该分支时，仅测 CORRECT 位置的力导数不能代表完整阻尼效应；须包含该阶段的完整单步雅可比，或另行证明等价约化。本次 NDAMP=0，未启用这一分支。

## 2. 原生推进、相容目标与离散修正力

省略粗网格下标 \(H\)。\(q_n\) 为整步位置或位移；\(w_n\) 为进入第 \(n\) 步时的原生速度：

$$
w_n=v_{n-\frac12},\qquad
a_n=\frac{DT1_n+DT2_n}{2},\qquad b_n=DT2_n.
\tag{2}
$$

\(DT1_n\) 是上一位移步长，\(DT2_n=t_{n+1}-t_n\) 是当前位移步长。非首步的 \(w_n\) 对应 \(t_n-DT1_n/2\)；首步 DT1=0，\(w_0\) 就是给定初始速度。

当前自由平动自由度的原生更新为

$$
\boxed{
\begin{aligned}
w_{n+1}&=w_n+a_nM^{-1}\bigl(F_n+r_n\bigr),\\
q_{n+1}&=q_n+b_nw_{n+1}.
\end{aligned}}
\tag{3}
$$

\(F_n\) 是本步进入加速度更新的完整原生合力，包含已启用的弹性力、接触力、力形式的原生阻尼及已知外力；\(r_n\) 是另加的学习修正与反馈力。本次插入顺序为原生结构力、GPTS 组合力、CORRECT 外加力、ACCELE、VELOCITY、DEPLA。

若某项阻尼在这个力采样点之后更新，须按第 1.2 节纳入总更新或完整单步算子，不能重复加入或遗漏。

**首步 \(a_0=b_0/2\)；后续相邻两步均为 \(h\) 时才有 \(a_n=b_n=h\)。** 变步长时始终保留二者的区别。以记录的步长构造的矩阵，是在该时间步序列条件下的扰动模型；若实际扰动改变自适应步长，完整雅可比还需包含这种依赖。

上述时间层也与官方[中心差分算法](https://2024.help.altair.com/2024/hwsolvers/rad/topics/solvers/rad/theory_dynamic_analysis_central_diff_algorithm_r.htm)及[启动程序](https://2024.help.altair.com/2024/hwsolvers/rad/topics/solvers/rad/theory_dynamic_analysis_numerical_starting_procedure_r.htm)一致；第 9 节提供本地实现位置。

### 2.1 投影与相容速度

固定粗细映射 \(R\)。采用细网格位移投影，例如

$$
q_n^\star=q_{H,0}+R\bigl(q_h(t_n)-q_{h,0}\bigr).
\tag{4}
$$

初速度 \(w_0^\star\) 按同一初始条件确定；后续目标速度由目标位移和实际粗步长定义：

$$
\boxed{
w_{n+1}^\star=\frac{q_{n+1}^\star-q_n^\star}{b_n}.}
\tag{5}
$$

不能将独立投影的整步细速度直接当成这里的旧半步速度。

### 2.2 沿目标历史测量原生力

离线按相容的 \((q^\star,w^\star)\) 历史驱动原生粗探针，保留其单元和接触状态 \(z^\star\)，在外加修正力之前采集 \(F_n^\star\)。定义

$$
\boxed{
r_n^\star=M\frac{w_{n+1}^\star-w_n^\star}{a_n}-F_n^\star.}
\tag{6}
$$

式 (5)、(6) 使目标满足式 (3) 的离散平衡。应用前用精确标签自由回放核对时层、初态、节点映射和接口。

连续残差 \(r_c^\star=M\ddot q^\star-F_c^\star\) 是另一种定义；本文标签与传播均采用式 (6)，不混用连续加速度残差。若目标不满足式 (5)，必须额外保留位移更新缺陷，不能仅靠修正力标签消除。

## 3. 离线时变刚度与速度响应测量

当局部原生力能够约化为 \(F_n(q,w)\) 时，定义

$$
K_n=-\left.\frac{\partial F_n}{\partial q}\right|_\star,\qquad
C_n=-\left.\frac{\partial F_n}{\partial w}\right|_\star.
\tag{7}
$$

两条离线路线均保留：已知且经原生核对的解析切线；沿目标历史执行微扰、直接测量完整原生响应。后者可测量作用于方向 \(p\) 的结果，无须一开始构造完整矩阵：

$$
\begin{aligned}
K_np&\approx-\frac{F_n(q_n^\star+\epsilon p,w_n^\star)
                         -F_n(q_n^\star-\epsilon p,w_n^\star)}{2\epsilon},\\
C_np&\approx-\frac{F_n(q_n^\star,w_n^\star+\eta p)
                         -F_n(q_n^\star,w_n^\star-\eta p)}{2\eta}.
\end{aligned}
\tag{8}
$$

正负分支须从同一完整状态和同一时钟恢复；明确力采样位置以及内部状态是冻结还是按一致规则重新推进。相容扰动历史得到的增量切线，应注明该历史约定，不能自动等同于冻结历史的偏导或完整单步雅可比。使用两档扰动幅值、零扰动恢复、刚体方向及组合方向检查；记录接触切换和非对称部分。微扰跨越切换时，光滑导数可能不存在，应采用实际分支更新/单步扰动验证。

### 3.1 当前 GPTS 的组合力

本项目生产接触核还会投影、回写已有结构力。示意记为

$$
F_{\rm native}=\mathcal P(q,F_{\rm bulk}(q,z)).
$$

在同一内部状态约定下，

$$
K_{\rm total}
=(D_f\mathcal P)K_{\rm bulk}-D_q\mathcal P.
\tag{9}
$$

因此应差分完整组合力；不能直接加上“纯接触势能的 Hessian”代替。仅在原生实现确为加性力 \(F_{\rm bulk}+F_c\) 时，才可使用对应的 \(K_{\rm bulk}+K_c\)；结构刚度恒定还要求真正的几何线性及固定边界。

当前 A000_LE10 虽为线弹性材料并设置 Ismstr=1，单元转架等仍使全局结构响应随构形变化。既有实验已据此采用实测 \(K_{\rm bulk}(t)\)，再测量接触组合切线。

### 3.2 刚度谱的用途

当 \(M\succ0\)、\(K_n\) 对称时，可求 \(K_n\phi_i=\lambda_iM\phi_i\)。在冻结系数且阻尼可模态解耦的条件下：正刚度提供恢复作用；零刚度可能积累位移漂移；负刚度的标量模态即使有正阻尼仍有增长根。

这些是局部诊断，不直接决定是否使用 PD。瞬时正谱不保证时变传播稳定；瞬时负谱也不意味着有限任务必然超差。当前实测组合切线可非对称，须保留完整矩阵分析传播；对称部的负特征值表示刚度二次型 \(p^T(K_n+K_n^T)p/2\) 存在负方向，不能称为完整动力学的不稳定特征模态。没有保守性或势能依据时，也不能称为真实势能 Hessian 的负曲率。

## 4. 与当前 OpenRadioss 对齐的离散转移矩阵

定义误差和名义力误差

$$
x_n=\begin{bmatrix}e_{q,n}\\e_{w,n}\end{bmatrix}
=\begin{bmatrix}q_n-q_n^\star\\w_n-w_n^\star\end{bmatrix},
\qquad
\varepsilon_{r,n}=\hat r_n-r_n^\star.
\tag{10}
$$

在约化力模型内，将非线性剩余量明确写为

$$
\rho_n=F_n(q_n,w_n)-F_n^\star+K_ne_{q,n}+C_ne_{w,n}.
\tag{11}
$$

由式 (3) 与目标更新相减，得到

$$
\boxed{x_{n+1}=J_nx_n+B_n(\varepsilon_{r,n}+\rho_n),}
\tag{12}
$$

$$
\boxed{
J_n=
\begin{bmatrix}
I-a_nb_nM^{-1}K_n & b_n(I-a_nM^{-1}C_n)\\
-a_nM^{-1}K_n & I-a_nM^{-1}C_n
\end{bmatrix},
\qquad
B_n=
\begin{bmatrix}
a_nb_nM^{-1}\\
a_nM^{-1}
\end{bmatrix}.}
\tag{13}
$$

式 (12) 保留实际剩余量时，是上述约化模型的精确误差恒等式；取 \(\rho_n=0\) 后是局部线性传播模型。对采用精确切线的仿射力模型，剩余量为零；线弹性材料配合非线性接触时，不能假定剩余量为零。若使用测量/插值切线，其误差还贡献 \((\hat K_n-K_n)e_{q,n}+(\hat C_n-C_n)e_{w,n}\)，可能含一阶项。只有真实导数对应的 Taylor 部分，在同一光滑分支及相应光滑性条件下才具有通常的二阶估计。

后续恒步长时令 \(a_n=b_n=h\)，式 (13) 退化为原文式 (7)。启动首步则为

$$
J_0=
\begin{bmatrix}
I-\frac{h^2}{2}M^{-1}K_0 & h(I-\frac h2M^{-1}C_0)\\
-\frac h2M^{-1}K_0 & I-\frac h2M^{-1}C_0
\end{bmatrix},
\qquad
B_0=\begin{bmatrix}\frac{h^2}{2}M^{-1}\\\frac h2M^{-1}\end{bmatrix}.
\tag{14}
$$

这里的 \(J_n\) 是对原生一步更新建立的分析对象，不要求 OpenRadioss 在运行中组装此矩阵。本次局部模型忽略近零原生速度项时，在式 (13) 中取 \(C_n\approx0\)；有 PD 时仍保留反馈速度项。

### 4.1 完整状态与当前公式的边界

若无法约化，令真实单步更新为 \(s_{n+1}=\Phi_n(s_n,r_n)\)，则应使用

$$
\delta s_{n+1}=A_n\delta s_n+G_n\delta r_n+\mathcal R_n,\qquad
A_n=D_s\Phi_n|_\star,\quad G_n=D_r\Phi_n|_\star.
\tag{15}
$$

此时 \(A_n,G_n\) 不必具有式 (13) 的尺寸和块结构。阻尼若使用不同速度层、隐式/中心处理或内部滤波器，也应据真实更新重新求导。当前约化 \(J_n\) 与完整 \(\Phi_n\) 雅可比的一致性尚未认证。

本文默认 GP 由工况与时间 \((\mu,t_n)\) 查询，误差作为给定输入；若 GP 还依赖当前粗状态，需将其导数纳入闭环雅可比，或对沿实际状态的输入误差另行给界。

### 4.2 全程传播

$$
T(n,j)=J_{n-1}\cdots J_j,\qquad T(n,n)=I,
$$

$$
\boxed{
x_n=T(n,0)x_0+
\sum_{j=0}^{n-1}T(n,j+1)B_j(\varepsilon_{r,j}+\rho_j).}
\tag{16}
$$

变步长时输入矩阵是 \(B_j\)，不是固定 \(B\)。乘积顺序不可交换；大模型可逐步施加矩阵—向量乘积，不必存储完整 \(T\)。

## 5. 无 PD 与有 PD 的同口径比较

无 PD：\(r_n=\hat r_n\)。有 PD 时，参考预测必须使用相同整步位置与旧半步速度：

$$
r_n=\hat r_n-M\{k_p(q_n-\hat q_n^\star)
+k_d(w_n-\hat w_n^\star)\}.
\tag{17}
$$

定义 \(\varepsilon_{q,n}=\hat q_n^\star-q_n^\star\)、\(\varepsilon_{w,n}=\hat w_n^\star-w_n^\star\)。则

$$
K_n^{\rm PD}=K_n+k_pM,\qquad
C_n^{\rm PD}=C_n+k_dM,
$$

$$
\boxed{
d_n^{\rm PD}=\varepsilon_{r,n}
+k_pM\varepsilon_{q,n}+k_dM\varepsilon_{w,n}.}
\tag{18}
$$

将 \(K_n,C_n\) 替换为上式即可得到 \(J_n^{\rm PD}\)；对应传播输入为 \(d_n^{\rm PD}+\rho_n\)。\(k_p\) 单位为 \({\rm s}^{-2}\)，\(k_d\) 为 \({\rm s}^{-1}\)。若参考由位移表重建，速度须按同一原生差分定义构造。

两方案的剩余量 \(\rho_n^{(0)}\)、\(\rho_n^{(1)}\) 分别在各自实际状态上评价，通常不同。线性 PD 本身不增加 Taylor 余项，但不能直接复用无 PD 轨迹的剩余量序列或未经覆盖性验证的界。

PD 同时改变传播和误差输入：更大增益可能放大参考误差，并改变显式离散稳定性。原生阻尼并不等于跟踪反馈；D 项相对预测参考速度，原生阻尼则按其自身模型作用。候选增益须用实际步长的传播/回放检查，不能只检验连续有效刚度是否正定。

式 (17) 假设逐个原生步读取当前状态并更新 PD。若反馈跨步保持、存在延迟或使用其他速度层，应将保持/延迟状态纳入式 (15)，不能沿用同一 \(J_n^{\rm PD}\)。

## 6. 误差量、确定性界与统计校准

先固定工况范围 \(\Omega\)、任务时域、容差和指标。当前实验对 \(N_{\rm node}=98\) 个节点采用

$$
\|x_n\|_{\rm task}
=\max\left\{
\frac{\|e_{q,n}\|_2}{\sqrt{N_{\rm node}}\,q_{\rm tol}},
\frac{\|e_{w,n}\|_2}{\sqrt{N_{\rm node}}\,v_{\rm tol}}
\right\},\qquad E=\max_n\|x_n\|_{\rm task},
\tag{19}
$$

其中 \(q_{\rm tol}=20\,\mu{\rm m}\)、\(v_{\rm tol}=0.1\,{\rm m/s}\)。这是节点向量 RMS，分母不是 \(\sqrt{196}\)；全程指全部原生离散状态，包括首末态，不自动覆盖步间连续插值的峰值。其他任务可另选指标，但两方案、传播界与回放须一致。

### 6.1 有条件的确定性上界

取可逆力尺度矩阵 \(W_r\)。令 \(d_j^{(0)}=\varepsilon_{r,j}\)，\(d_j^{(1)}=d_j^{\rm PD}\)。若已获得覆盖所需误差邻域的输入与剩余量界

$$
\|W_rd_j^{(\ell)}\|_2\le\bar d_j^{(\ell)},\quad
\|W_r\rho_j^{(\ell)}\|_2\le\bar\rho_j^{(\ell)},\quad
\|x_0\|_{\rm task}\le\bar x_0,
$$

则由一致的诱导算子范数得到

$$
\boxed{
E_\ell^{\rm bound}=
\max_n\left[
\|T_\ell(n,0)\|_{{\rm task}\to{\rm task}}\bar x_0+
\sum_{j<n}
\|T_\ell(n,j+1)B_jW_r^{-1}\|_{2\to{\rm task}}
\bigl(\bar d_j^{(\ell)}+\bar\rho_j^{(\ell)}\bigr)
\right].}
\tag{20}
$$

其中 \(\ell=0,1\) 表示无/有 PD。加权力分数必须配套 \(W_r^{-1}\)，不能直接充当未加权力界。严格原生认证还要求模型闭合、测量/插值误差受控、接触切换与时间步假设成立，并证明轨迹留在这些界有效的邻域；缺少这些条件时，只能报告局部模型预测或条件性上界。

逐步取范数会丢失方向和时间相关性，可能很保守。上界超过 1 仅表示无法通过该认证，不说明实际误差必然超限。用有符号误差序列作式 (16) 的传播，可获得更贴近回放的局部预测，但不得将其改称最坏情况上界。

### 6.2 轨迹级统计校准

按完整工况划分训练、验证、独立校准与最终测试；同一轨迹的时间步不是独立工况。可用完整原生回放的 \(S_i=E_i\) 校准最终运动误差，也可校准输入误差后结合有效的传播界。PD 的名义力和参考误差须按配对轨迹联合处理；三角不等式给联合上界不要求独立，利用抵消关系时则需保留真实相关性。

在训练/验证阶段已固定预测器与部署策略后，要求 \(m\) 条校准轨迹与未来轨迹共同可交换。将校准分数排序，取

$$
k=\lceil(m+1)(1-\alpha)\rceil,\qquad Q=S_{(k)}.
\tag{21}
$$

若 \(k=m+1\)，取 \(Q=+\infty\)，不能截为最大观测值并继续宣称同样覆盖。此规则给出 \(\Pr(S_{\rm new}\le Q)\ge1-\alpha\)，概率针对校准集与新轨迹的联合随机性；它不是每个 \(\mu\) 的条件覆盖，也不是整个 \(\Omega\) 的确定性最坏情况保证。

**必须控制选择效应。** 若依据校准结果同时选择有/无 PD 或某组增益，应对全部候选建立同时覆盖，例如预先分配 \(\sum_\ell\alpha_\ell\le\alpha\) 并用联合界；候选增益也算入候选集合。候选集合、分数定义与概率分配须在查看校准结果前固定。另一种方法是在独立验证集上先固定选择策略和增益，再用独立数据校准这个最终策略。分别校准后再择优，不能自动沿用每个方案原来的覆盖水平。固定策略的通过/不通过检查，也不能解释为对“通过条件下”的额外条件覆盖保证。

## 7. 从离线测量到在线部署的完整流程

1. **固定任务。** 核对线弹性材料、单元、约束、质量、原生阻尼、接触与时间步；固定工况范围、时域及误差容差。
2. **构造目标与标签。** 运行细参考，固定映射，用式 (5) 构造粗半步速度，沿目标历史作原生粗探针，得到式 (6) 的修正力；通过精确标签回放。
3. **离线测量。** 沿目标测量完整组合力的 \(K_n\) 与必要的速度响应；记录历史恢复、接触分支、扰动收敛和时间插值误差。无法约化时测量完整单步算子。
4. **建立候选传播。** 用实际 \(a_n,b_n\) 构造无 PD 与候选 PD 的 \(J_n,B_n\)，检查首步、变步长及稳定性；刚度谱辅助解释，传播乘积决定有限时间放大。
5. **估计学习误差。** 在独立工况上取得力与参考预测误差；进行有符号传播、必要的界估计和同输入原生配对回放。训练误差不能代替部署误差。
6. **选择并验证。** 区分确定性界、统计覆盖和局部经验预测。模型/增益选择、校准与最终测试遵守第 6 节；用于检验局部预测准确性的回放，须在预测及判定冻结之后执行。
7. **冻结部署。** 保存适用范围、选择规则、增益、参考速度定义、施力间隔与时间步条件；在线执行既定方案。新工况超出已验证范围时，原有结论不能直接外推。

在同一证据口径下，将两方案的全程误差评估记为 \(\mathcal E_0,\mathcal E_1\)，阈值按式 (19) 归一化为 1：

| 离线结果 | 部署选择 |
|---|---|
| \(\mathcal E_0\le1\) | 优先无 PD |
| \(\mathcal E_0>1\)，且 \(\mathcal E_1\le1\) | 采用已检验的 PD |
| 两者均不能通过 | 当前证据不足以认证任一方案；改进预测、模型或反馈后重新评估 |

若评估量来自局部预测，该表只给候选判断；若来自有效严格界或经过选择控制的校准结果，才可按其明确条件陈述保证。**是否使用 PD 以及增益在离线阶段确定；每一步反馈力仍需在线读取粗状态计算。**

当前理论评价运动跟踪；接触力、穿透、能量、质量及推理成本需单独验收，运动误差小不自动表示这些量都正确。

## 8. 首轮原生实验核验：A000_LE10（2026-12-06，仍待进一步确认）

已完成原A000的小幅派生算例A000_LE10的离线测量、传播预测及四条原生配对回放。本章整体状态继续为**待确认**；这次是单算例、同轨迹压缩力表的条件性局部模型验证。

- 线弹性材料，粗98节点/196个XY自由度，细28,800个Q4；相对初速度10 m/s，Ismstr=1、dn=1e-20。比较时域0–1.899 ms、粗步长0.1 μs；空间RMS容差为20 μm与0.1 m/s。
- 实测结构刚度随构形变化，初始常刚度近似不足；最终9个结构矩阵节点加381个接触组合切线采样，整体刚度相对初值最大变化约13.17%。自适应离线校准后的采样方向误差最大3.73e-4。0.90 ms真实历史前缀与预加载切线差约1.17e-6；完整原生内部状态Jacobian尚未认证。
- R0（6 μs名义力平均）：离线选择“不用 PD”，原生无PD位移峰值0.048218 μm、速度峰值0.00651528 m/s。
- R1（再加固定50 m/s²等效漂移偏差）：离线选择“使用 PD”；无PD实际位移峰值48.934303 μm，有PD为0.503555 μm。反馈候选选定k_p=1e8 s⁻²、k_d=2e4 s⁻¹。
- 两组局部传播预测的PD选择均与原生自由回放一致。预测和增益先冻结再启动配对回放，指纹和实际施力另行审计。判定依据是有符号局部传播预测，代表性短窗保守上界仍有超限，只能标为尚无法认证；严格全时域误差上界、GP新工况泛化及在线开销仍待确认。

详见 [首轮实验报告](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/linear_elastic_pd_pilot_20261206/RESULTS.md) 与 [流程及公式](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/linear_elastic_pd_pilot_20261206/README.md)。新数据统一在 F:/Coarse-to-Fine/linear_elastic_pd_pilot_20261206_r01；既有A000基线保留。

## 9. 本次修订的实现与证据入口

- 原生步长平均、外加力与推进顺序：[resol_otto_projected.F](D:/2026Spring/Coarse-to-Fine/FEM/research_archive/contact_enhancement_v01/runs/otto-nurbs-mass-projection-v04/build/resol_otto_projected.F:6518)；CORRECT、ACCELE、VELOCITY、DEPLA 分别位于 6932、6961、8996、9091 行。
- 速度与位移更新：[velocity.F](D:/2026Spring/Coarse-to-Fine/FEM/Fortran/OpenRadioss/engine/source/assembly/velocity.F:59)、[displacement.F](D:/2026Spring/Coarse-to-Fine/FEM/Fortran/OpenRadioss/engine/source/assembly/displacement.F:93)。
- 加速度后的原生阻尼阶段：[调用分支](D:/2026Spring/Coarse-to-Fine/FEM/research_archive/contact_enhancement_v01/runs/otto-nurbs-mass-projection-v04/build/resol_otto_projected.F:7520)；[DAMPING 的速度和前步状态项](D:/2026Spring/Coarse-to-Fine/FEM/Fortran/OpenRadioss/engine/source/assembly/damping.F:953)。这些是启用阻尼时需重新核对单步模型的依据。
- 本次实际阻尼解析：[粗回放 Starter 输出](F:/Coarse-to-Fine/linear_elastic_pd_pilot_20261206_r01/replay_aggregate6us_no_pd/COARSE_0000.out:145)、[细参考 Starter 输出](F:/Coarse-to-Fine/linear_elastic_pd_pilot_20261206_r01/fine_n120_v2/CONTACT_0000.out:145)；两者第 245–246、268–269 行均记录 dm=0、dn=1e-20。
- GPTS 接触速度参数未使用：[nurbs_gpts_bridge.cpp](D:/2026Spring/Coarse-to-Fine/FEM/research_archive/contact_enhancement_v01/runs/otto-nurbs-mass-projection-v04/build/nurbs_gpts_bridge.cpp:420)。
- 近零速度响应诊断及其限制：[测量收据](F:/Coarse-to-Fine/linear_elastic_pd_pilot_20261206_r01/bulk_calibration/field_width_r02/receipt.json:38)、[drive/plateau 诊断实现](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/linear_elastic_pd_pilot_20261206/bulk_probe.py:238)；C_rate 数组保存在同目录 bulk_stiffness.npz。
- 已用的局部传播与外加反馈：[offline_propagation.py](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/linear_elastic_pd_pilot_20261206/offline_propagation.py:140)、[pd_wrapper.cpp](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/linear_elastic_pd_pilot_20261206/pd_wrapper.cpp:85)。
- 原生时层和精确离散残差核验：[oracle_audit.json](F:/Coarse-to-Fine/linear_elastic_pd_pilot_20261206_r01/oracle_exact_residual/oracle_audit.json)。它核验更新与标签接口，不能代替完整切线或全状态误差认证。

本次修订只更新理论说明与交接，不新增数值实验，不改变已冻结的输入、求解器或回放结果。完整状态雅可比、全时域严格界、GP 未见工况覆盖和部署成本继续标记为待确认。
