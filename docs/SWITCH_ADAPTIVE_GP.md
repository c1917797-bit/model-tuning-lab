# 小概率候选的联合选点

本文保留 `88950f4d7` 的算法与对照结果。后续版本保持单步和固定配对的积分方法，更新了[多后继积分和最后一次计费决策](SWITCH_CONTINUATION.md)。复现本文多后继表格、路径数和耗时时请使用上述提交。

适用于换模后的离线配置筛选。先按[原始 query_rewrite 协议](../benchmarks/query_rewrite/README.md)核对 357 行、固定 Batch 1、5、8、16 以及两个配对阶段。即使筛选时所有候选的过线概率都很小，终验也须保留完整测试预算。

遇到零命中，或两个首选的过线概率接近时，可以在创建**新策略**时指定 `--adaptive-gp`，或在策略文件中写入 `"adaptive_gp": true`。以原策略生成的旧回执不能转给新策略。默认使用[原选点器](SWITCH_ACQUISITION.md)。文件明确禁用时与命令行启用冲突，会拒绝运行。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --adaptive-gp --out ../adaptive-demo
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --adaptive-gp --replay ../adaptive-demo
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_adaptive*py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_budget_cases.py' -k adaptive
~~~

`demo` 检查开关、报告与回放。它从空历史开始，尚无高斯过程评分。专项测试使用两条及以上合成回执触发预测，包括校准审计、计费与不可支付的后继。正式使用时在 `joint plan` 的原有参数中增加该开关，仍需冻结模型、负载、策略和报价册。报告保留积分模块指纹，下一轮重新 Profiling 后继承开关，重新积累观测。旧联合运行包按原提交回放，避免跨版本混用脚本指纹。

## 为什么会换一个首选

[上轮的 100 组对照](SWITCH_PROBABILITY_AUDIT.md)中，余量尺度为 0.15、两点位置为 −0.25 和 0.65 时，128 条路径没有一次同时通过三项门槛。两个单步估计和并集都为零。新算法得到 0.00360350 和 0.00465281，优先试第二项。并集为 0.00820958。没有把这两项从搜索空间删除，也没有放宽门槛。

| 固定两候选的合成对照 | 默认抽样 | 自适应积分 |
|---|---:|---:|
| 100 组独立任务，并集平均绝对误差 | 0.00435171 | 2.14 × 10⁻¹¹ |
| 同组最大绝对误差 | 0.01009074 | 1.54 × 10⁻¹⁰ |
| 首轮选中参考概率较低者的组数 | 22 | 0 |
| 16 组相关任务，并集平均绝对误差 | 0.01042942 | 0.00000543 |
| 相关任务最大绝对误差 | 0.01927796 | 0.00003798 |

这里的误差是相对于同一后验的独立积分参考值。没有校验实际负载是否服从该后验，不能从中推断服务达标率、模型精度、吞吐收益或节省卡时。相关任务最差的一组为向量 (0.7, 0.4, 0.5)、距离 0.4。参考值 0.45477222，新算法 0.45473424。首选差距在这个量级时，应报告不确定性。该差值也不能当作其他工况的误差上限。

## 计算过程

1. [新模块](../scripts/switch_adaptive_gp.py)沿用三项带符号的余量、任务协方差、核和观测噪声。对同一训练矩阵做一次 Cholesky 分解，每个候选单独求解，避免换批时浮点归约次序的差异。只有两条可用观测后才进入预测。没有可支付后继时直接使用单步概率。
2. 单步事件要求三个余量同时非负。两个候选都过线是六维事件。按非零协方差分成独立块，由最难通过的标准化门槛开始。用条件正态分布逐维积分，直接反演生存概率，避免用 1 减去接近 1 的数。
3. 一维块用正态分布函数。二维、三维块用每轴 12、24、48、96 点的 Gauss–Legendre 积分，在两端加密。相邻结果达到相对容差 10⁻⁷ 或绝对容差 10⁻¹² 时停。四至六维块用两组固定扰动的 Sobol 序列，各按 128、512、2048、8192 点递增。比较相邻估计和两组估计的差异，两者均不超过 10⁻⁵ 和当前估计的 0.05% 中的较小值即可停。达到上限后保留近似值。收敛检查只用于分配 CPU 计算。
4. 单步概率记为 p 和 q，两个都过线的概率记为 b。固定配对通过概率为 U = p + q − b，限制在 [max(p, q), min(1, p + q)]。同一对的两个方向共享 U，能否继续仍逐方向核对。若 p 小于 1，首轮失败后第二项的条件均值应为 (U − p) / (1 − p)。
5. 有多个合法后继或需要计算预期费用时，继续复用原有的分层路径。对失败路径的条件概率做保序校正，匹配上述均值。若未观察到失败，用该均值保守估算。再逐路径选择后继，费用目标允许停止。失败路径权重合计为 1 − p，胜者的完整终验费用只计一次。不同方向的费用和继续概率仍可不同。多后继的自适应收益仍受有限路径影响。
6. 校准只用已核验的历史残差。原始及校准预测分别积分。只开启校准审计时仍以原始预测选点。校准导致非有限协方差会拒绝评分。极端浮点尾部仍可能下溢。

## 对固定批量验收的约束

[端到端用例](../tests/switch_extras/switch_rewrite_budget_cases.py)读取原始数据，以本地微型权重、字节词表和合成时钟创建四个可选配置。前两次筛选失败，第三次按两步概率选点。用胜者的计划摘要重新报价，核对每档 320 行主测、37 行补测，分别补 0、3、3、11 行。两阶段、每阶段两臂、一次预热和三轮计时，共排程 23,120 次请求，其中补位 272 次。这个计数描述完整协议的计划量。测试不会启动服务，不能生成实际验收结论。

已设置验收预算时，排除没有对应报价的候选。将基线误列为优化配置时，报价册会因其不属于候选集合而被拒绝。预算不足时不允许通过减少批次或丢掉尾部来放行。业务样本没有标签，质量仍须用独立的标注集合验证。

## 复核误差

100 组对照复用[原脚本](SWITCH_PROBABILITY_AUDIT.md)。保留默认的 `from switch_planner import search`，另导入 `from switch_adaptive_gp import search as refined`。循环中的两次预测分别改成 `scores = refined(x,y,q)` 和 `old = search(x,y,q)`。参考积分和其余统计保持不变。

以下脚本在仓库根目录运行。取与训练点足够远的两个候选，使余量均值为零，候选之间仍有关联。用 Plackett 公式将相关矩阵沿单位阵到目标矩阵的路径积分，每次对一对变量求导后降两维，直至二元零均值的反正弦闭式。40 与 64 点参考值的最大差约 1.54 × 10⁻¹⁰。另有[独立数值测试](../tests/switch_extras/switch_adaptive_numeric_cases.py)用 Owen T 函数复核两个候选同坐标的情形。

~~~python
import sys

sys.path.insert(0, "scripts")
import numpy as np
from itertools import combinations, product
from switch_planner import search as base
from switch_adaptive_gp import search
from math import asin, pi


def corr(a):
    s = np.sqrt(a.diagonal(axis1=-2, axis2=-1))
    return a / (s[..., None] * s[..., None, :])


def zero(c, n):
    t, w = np.polynomial.legendre.leggauss(n)
    t, w = (1 + t) / 2, w / 2

    def integrate(c):
        k = c.shape[-1]
        if k == 2:
            return 0.25 + np.arcsin(c[..., 0, 1]) / (2 * pi)
        eye = np.eye(k)
        matrices = eye + t[:, None, None] * (c[..., None, :, :] - eye)
        total = 2.0**-k
        for i, j in combinations(range(k), 2):
            ij = [i, j]
            idx = [l for l in range(k) if l not in ij]
            cross = matrices[..., idx, :][..., ij]
            block = matrices[..., ij, :][..., ij]
            residual = matrices[..., idx, :][..., idx] - cross @ np.linalg.solve(
                block, cross.swapaxes(-1, -2)
            )
            density = 1 / (2 * pi * np.sqrt(1 - matrices[..., i, j] ** 2))
            total += c[..., i, j] * np.sum(w * density * integrate(corr(residual)), axis=-1)
        return total

    return integrate(c)


x = [[-1.0], [1.0]]
samples = []
for v, d in product(
    ([0.2, 0.1, 0.15], [0.25, 0.25, -0.11], [0.3, -0.17, 0.09], [0.7, 0.4, 0.5]),
    (0.05, 0.4, 1.0, 1.8),
):
    q = [[50.0], [50.0 + d]]
    y = [v, [-a for a in v]]
    task = 0.05 * np.eye(3) + 2 * np.outer(v, v)
    r = np.exp(-0.5 * d * d)
    c = corr(np.kron([[1, r], [r, 1]], task) + 0.01 * np.eye(6))
    p = 0.125 + sum(asin(c[i, j]) for i, j in combinations(range(3), 2)) / (4 * pi)
    a, b = zero(c, 40), zero(c, 64)
    ref = 2 * p - b
    old, new = [f(x, y, q)[0]["two"] for f in (base, search)]
    samples.append([abs(old - ref), abs(new - ref), abs(b - a)])
    print(v[0], d, *[round(float(z), 9) for z in (ref, old, new, abs(new - ref), abs(a - b))])
print("max", np.max(samples, axis=0), "mae", np.mean(samples, axis=0))
~~~

## 多个后继仍有反例

使用三个候选。保留三个任务，第二和第三项的两个训练余量均取 4，使这两项在测试点几乎必过。核对各点这两项的失败概率均低于 10⁻¹⁴ 后，参考计算只保留第一项。设首选为 i，失败时按实际观测在剩下的 j 和 k 之间选。给定第一项标准化噪声 z，两个后继的通过概率分别为 Φ(aⱼz + bⱼ) 和 Φ(aₖz + bₖ)。在两条直线相交的位置把失败区间分开，对较大者作独立一维积分。

| 合成的 64 组三候选 | 默认抽样 | 自适应积分 | 自适应积分，首轮路径改为 1024 | 自适应积分，首轮路径改为 4096 |
|---|---:|---:|---:|---:|
| 对三个起点等权的平均绝对误差 | 0.00384921 | 0.00012396 | 0.00008993 | 0.00009036 |
| 所选起点与最佳起点的参考概率之差超过 10⁻⁹ 的组数 | 4 | 5 | 2 | 5 |
| 最大损失 | 0.00003194 | 0.00003194 | 0.00003194 | 0.00000971 |

余量为 (0.22, 0)，位置为 (−0.7, −0.4, 1.2) 时，参考前两项为 0.97766427 和 0.97769621。新方法用 128 条路径均估为 0.97766245，平局先试第一项。另有一组余量 (0, 0.24)、中间位置 1.05，三个起点平均绝对误差从 0.00025823 增至 0.00069328。单纯增大路径数也不能保证排序改善。后续需单独复核条件分支的积分误差及停止费用。

复现时从仓库根目录运行以下代码。要比较路径数，将循环中的函数改为分别调用 `search` 并传入 `draws=1024` 或 `draws=4096`，条件抽样仍用 128。

~~~python
import sys

sys.path.insert(0, "scripts")
from itertools import product
from math import sqrt, pi, exp, inf
from statistics import mean
from scipy.special import ndtr
from scipy.integrate import quad
from switch_planner import search as base
from switch_adaptive_gp import search
import numpy as np

x = np.array([[-0.5], [0.7]])


def ref(y, q):
    def k(a, b):
        return (0.05 + np.var(y, ddof=1)) * np.exp(
            -0.5 * ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
        )

    w = np.linalg.solve(k(x, x) + 0.01 * np.eye(len(x)), k(x, q)).T
    mean = w @ y
    cov = k(q, q) + 0.01 * np.eye(3) - w @ k(x, q)
    ref = []
    for i in range(3):
        others = [j for j in range(3) if j != i]
        s = sqrt(cov[i, i])
        cut = -mean[i] / s
        b = cov[i, others] / s
        std = np.sqrt(cov.diagonal()[others] - b * b)
        alpha = b / std
        beta = mean[others] / std
        switch = (beta[1] - beta[0]) / (alpha[0] - alpha[1]) if alpha[0] != alpha[1] else inf

        def fn(z):
            return exp(-z * z / 2) * ndtr(max(beta + alpha * z)) / sqrt(2 * pi)

        limits = [-12] + ([switch] if -12 < switch < cut else []) + [cut]
        ref.append(
            ndtr(-cut) + sum(quad(fn, l, r, epsabs=1e-12)[0] for l, r in zip(limits, limits[1:]))
        )
    return np.array(ref)


cases = []
for y0, y1, b in product(
    (-0.6, -0.15, 0.0, 0.22), (-0.25, -0.11, 0.0, 0.24), (-0.4, 0.15, 0.65, 1.05)
):
    y = np.array([y0, y1])
    q = np.array([[-0.7], [b], [1.2]])
    exact = ref(y, q)
    scores = []
    for f in (base, search):
        rows = f(x, np.column_stack([y, [4.0, 4.0], [4.0, 4.0]]), q, calibration=dict(active=False))
        assert all(min(r["task_pass_probability"][1:]) > 1 - 1e-14 for r in rows)
        approx = np.array([r["two"] for r in sorted(rows, key=lambda r: r["index"])])
        scores.append(
            (
                np.mean(abs(approx - exact)),
                max(exact) - exact[rows[0]["index"]],
                rows[0]["index"],
                approx,
            )
        )
    cases.append((scores, exact, y, q))
for j in range(2):
    vals = [r[j][0] for r, *_ in cases]
    regret = [r[j][1] for r, *_ in cases]
    print(
        j,
        len(vals),
        mean(vals),
        max(vals),
        mean(regret),
        max(regret),
        sum(g > 1e-9 for g in regret),
    )
print("worse", sum(r[1][0] > r[0][0] + 1e-12 for r, *_ in cases))
print(max(cases, key=lambda c: c[0][1][1]))
print(max(cases, key=lambda c: c[0][1][0] - c[0][0][0]))
~~~

## 本地计算开销

只测选点函数。Windows 本地 CPU 在其余离线测试运行期间，用 `time.process_time()` 记录进程 CPU 时间。启动 Python 前把 `OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 和 `OMP_NUM_THREADS` 都设为 1，预热一次后取七组中位数。训练点为 0、0.2 和 1.1，三个余量向量依次为 (0.1, −0.02, 0.06)、(0.04, 0.01, −0.2)、(−0.08, 0.1, 0.09)。候选取 `np.linspace(-0.2, 1.4, 12)[:n, None]`，允许所有不同候选之间转移，不计费、不开校准。

| 候选数 | 每组调用次数 | 默认每次 | 自适应每次 |
|---|---:|---:|---:|
| 2 | 128 | 约 2.7 ms | 约 4.6 ms |
| 12 | 4 | 约 113 ms | 约 195 ms |

在这 12 个候选的 66 个配对里，56 对每组用到 512 点，10 对用到 2048 点。每对使用两个固定扰动的序列。CPU 开销受数学库、线程和负载影响。表内没有模型推理时间。
