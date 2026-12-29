# 首轮失败后，是否再试一个配置

适用范围是显式启用 `--adaptive-gp` 的离线联合选择。未启用时沿用[默认选点](SWITCH_ACQUISITION.md)。复核的是模型内的过线概率和预计卡秒。所有例子都用合成余量或合成时钟，真实服务的精度、吞吐和卡时仍待单独授权与测量。

## 一个会改变行动的例子

使用仓内通信示例，保持 TP、DP、PP 等配置不变。原生预填充分块为 1024，候选为 128、192、640、4096。总预算 2,000 卡秒，最多 4 次，每次合成报价 344.576 卡秒。128 和 192 两次未过线，第三次选 4096。下表从相同前缀出发，只换第三次的实测字段。表中时间是测试输入，单位为毫秒。

| 第三次首 token、末 token、结束时间 | 640 的条件通过概率 | 继续的净值 | 第四次决策 |
|---|---:|---:|---|
| 2.059396652、3.560867441、4.079936351 | 0.09820535 | −0.01511317 | 停止 |
| 2.01、3.2、4.0 | 0.15379393 | +0.04047541 | 允许继续筛选 |
| 上一行不变，但预热超支 | 相同的业务余量 | 预算不足，跳过评分 | 复核预算 |

旧路径在第一行读到第三次失败时，重新拟合了任务协方差。得到 0.12838863，高于前一步的费用门槛，因而决定继续。前瞻中对同一观测只做了条件更新。两处用的模型不同，增加积分点无法修复这一偏差。

[联合选择器](../scripts/switch_joint_rank.py)现在只在单位卡秒目标、上一轮给出两步效率阈值、当前最多能再试一次且已开启自适应积分时，恢复首次报价时的任务协方差和校准状态。用经过验证的新观测对联合后验做条件更新。报告的 `conditional_on_step` 为本次使用的观测步号，从 0 开始。仍有两步时滚动重估，纯通过概率目标也照常重估。仅审计校准不会改变请求。

- 设上一轮观测为 y，原有两点预测为 μᵢ、μⱼ，协方差分块为 Σ。解线性方程 Σᵢᵢ B = Σᵢⱼ，条件均值为 μⱼ + Bᵀ(y − μᵢ)，条件协方差为 Σⱼⱼ − Σⱼᵢ B。观测噪声已包含在联合协方差中。校准开启时先对整个联合分布校准，再分别计算原始和校准后的条件分布。
- 以 ε 表示已冻结的每卡秒效率，p 表示更新后的通过概率，c 表示当前筛选成本，v 表示候选获胜才需要的完整终验成本。只在 p − ε(c + pv) 为正且能支付 c + v 时继续。平局停止。费用、硬件约束、失败否决和[原始 357 行两阶段验收](../benchmarks/query_rewrite/README.md)的预留仍按最新证据复核。没有给任何未执行方案记入节省的卡秒。
- 上一轮只能前瞻有限候选。最后一轮仍扫描所有合法单步方案，可能纳入上轮未入围项。费用变化、剩余预算和可行候选变化也会影响行动。条件积分的一致性不代表两步预测总能覆盖后续情况。

## 修正有限抽样造成的平局

[旧版对照](SWITCH_ADAPTIVE_GP.md)保留了首轮失败后在两个后继之间选择的 64 组合成输入。每组三项任务中两项几乎必过，使独立一维积分能复核第三项的分支边界。比较的两个版本都显式开启自适应积分。

| 同一网格的结果 | 88950f4d7 | 本轮 |
|---|---:|---:|
| 三个起点等权的平均绝对误差 | 0.000123959 | 1.90 × 10⁻⁹ |
| 最差一组三个起点的平均绝对误差 | 0.001219 | 1.95 × 10⁻⁸ |
| 所选起点与参考最优起点的概率差超过 10⁻⁹ | 5 组 | 0 组 |

在观测余量 (0.22, 0) 和候选位置 (−0.7, −0.4, 1.2) 上，两个起点曾被估成 0.97766245。现在能区分 0.97766427 和 0.97769621，选择第二项。

[积分实现](../scripts/switch_adaptive_gp.py)保留单步和固定配对的算法。需要选择多个后继或计费时，执行以下步骤。

1. 先按标准化余量从小到大排序。首轮失败分成互斥事件，分别表示第一项失败、第一项过线且第二项失败、前两项过线且第三项失败。这里的次序只用于积分。每个分支按条件正态分布直接生成路径，已经过线的部分截断到通过侧，第一项未过线的约束截断到失败侧，后面不再截断。
2. 每个非空分支沿用同一组扰动 Sobol 分位点，默认每组 8 × 128 个。对最难过线的坐标用平滑变换在两端加密，乘上对应导数和各条件事件的概率。把所有分支权重归一化，再乘首轮失败的总概率。极小失败概率仍可能受浮点精度限制。
3. 后继噪声独立时直接计算正态分布函数乘积。有相关性时通过条件正态积分计算，按最大相关系数绝对值是否超过 0.6，每轴用 5 或 10 个点。复用固定配对并集，保序校正路径均值。无计费时每条路径选条件概率最高的合法后继。
4. 单位卡秒目标用 Dinkelbach 迭代求解。若一格概率恰好跨过停止门槛，按局部加权分位数插值，估算值得继续的部分。每一格只延展到与相邻格相接的位置，保留原均值，端点和重复值不展宽。筛选成本按继续的概率质量计，终验成本按继续且获胜的概率质量计。多个候选的动作边界相交时仍有离散误差。

## 为什么四项费用指标要分开看

[数值测试](../tests/switch_extras/switch_adaptive_continuation_cases.py)反推筛选报价，让目标效率为 0.2，三项终验价为 2.5、1.5、0.6 卡秒。标准化噪声低于 −1.24 或高于 −0.38 且首轮失败时选择不同的后继，中间区间停止。

| 来源 | 通过概率 | 继续概率 | 预计新增卡秒 | 每卡秒通过概率 |
|---|---:|---:|---:|---:|
| 独立积分 | 0.624774196 | 0.255514989 | 3.123870978 | 0.200000000 |
| 88950f4d7 | 0.575662911 | 0.156250000 | 2.878328256 | 0.199999048 |
| 本轮 | 0.624774510 | 0.255515607 | 3.123872499 | 0.200000003 |

旧算法低估了通过概率和费用，导致比值看起来很准。两种动作的切换点都在 −0.24 时，新方法仍将继续概率 0.5 估为 0.499956718，预计卡秒偏低约 0.00010。不能把合成网格上的零误选推广为普遍保证。

## 三项余量都存在不确定性的对照

为避免只验证能简化为一维的情形，另选四组有正负相关的余量向量，每组有三个起点。下方参考算法用独立的联合核矩阵求解，直接在完整正态空间抽样，保留首轮未过线的样本。后继条件概率用 Plackett 公式从单位相关矩阵沿直线积分至目标矩阵，每次用 12 点 Gauss–Legendre 积分。参考值取两组各 65,536 点 Sobol 序列的平均。表中差异是三个起点中最大的绝对差。两组参考计算的差异只用于识别不稳定的近似平局。

| 观测组 | 两组参考值之间 | 88950f4d7 与参考均值 | 本轮与参考均值 |
|---|---:|---:|---:|
| 1 | 0.00000080 | 0.00051614 | 0.00005025 |
| 2 | 0.00000617 | 0.00000551 | 0.00000551 |
| 3 | 0.00000035 | 0.00003817 | 0.00001716 |
| 4 | 0.00000424 | 0.00021201 | 0.00000681 |

第 2、4 组的前两名之差小于两组参考积分之间的最大差异。保留为近似平局，不统计谁选对。第一组仍有 0.00005025 的差异。更多任务间相关、真实负载、完整的配对服务回执尚待验证。

### CPU 开销

用 `cProfile.Profile(timer=time.process_time)` 复核 12 个候选、全方向、无价格的一轮选择。2.86 秒中有 2.61 秒用于 132 次后继条件积分，占约 91%。这些耗时包含被调用函数，不能重复累加。下轮优先检查二维求积网格的第一维分位点能否复用，验收需逐元素对比。

按[旧版的本地输入](SWITCH_ADAPTIVE_GP.md)同场测量两个版本，保留单线程数学库设置。每版先预热一次，取七组进程 CPU 时间中位数。两个候选时每组 64 次调用，平均每次约从 6.8 ms 变为 8.5 ms。12 个候选且有全部 132 个方向时每组一次调用，从 0.31 秒变为 2.64 秒。同期有其他离线测试，结果仅作开销提示。无并行回归测试的一次单独复核中，12 个候选本轮中位数为 1.25 秒。计算代价上升，开关仍默认关闭。下一步优先减少重复条件积分，并复核排序、费用和可重放性。

### 复用重复分位点

`11ae4ba85` 采用展开的二维求积网格。三个任务的条件概率需要两组积分点。当每轴有 n 个点时，第一维逆正态变换和下一项的条件概率均只依赖第一组坐标。将两轴分开，先在 n 个点上计算这两项，直到下一次逆变换才扩展至 n² 个组合。每轴仍用 5 或 10 个点，权重、最后求和顺序、候选集合和费用阈值都不变。单任务、双任务和独立残差保留原路径。

用上节的相同输入在一轮新的本地 CPU 对照中交替运行两个版本，各预热一次。按七组成对测试的中位数，两个候选均为 2.69 ms。12 个候选从 1.125 秒降至 0.703 秒，选点函数的 CPU 时间减少 37.5%。同轮没有并行启动其他仓库测试。不同轮次的主机负载有差异，不能把这个比例套用到模型推理或 NPU。相对更早的 `88950f4d7`，增加的积分工作仍有开销。

在固定种子 42 下分别生成 1、2、3 维输入，各用 1、2、512、1024、1057、3072 条路径，每档 8 组。144 组输出数组逐元素相等。另取 8 组三任务余量，分别运行无价格目标和带校准、终验价格的效率目标，16 份完整排序及费用字段全部一致。[专项测试](../tests/switch_extras/switch_adaptive_numeric_cases.py)保留跨块、剩余 33 条路径、相关系数在 0.6 两侧和正好等于 0.6 的对照。

~~~sh
python -B -X utf8 tests/switch_extras/switch_adaptive_numeric_cases.py -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k adaptive
~~~

## 复现

在仓库根目录执行下列命令。第一组检查分支积分和卡秒，第二组通过[回执测试](../tests/switch_extras/switch_adaptive_replay_cases.py)核对停止、继续、超支、伪造字段、校准和审计。第三组检查指定负载的两阶段预算。64 组网格可直接复用[旧版文末的三候选脚本](SWITCH_ADAPTIVE_GP.md)，读取自适应积分列。在两个提交上分别运行下方脚本可核对三项余量相关时的结果。

~~~sh
python -B -X utf8 tests/switch_extras/switch_adaptive_continuation_cases.py -v
python -B -X utf8 tests/switch_extras/switch_adaptive_replay_cases.py -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_budget_cases.py' -k adaptive
~~~

~~~python
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from math import pi
import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import qmc
import sys

sys.path.insert(0, "scripts")
from switch_adaptive_gp import search


def cdf3(m, cov):
    # Plackett's reduction formula, along a line from I to the target correlation.
    sd = np.sqrt(cov.diagonal())
    a, b, c = (np.asarray(m) / sd).T
    r = cov / np.outer(sd, sd)
    value = ndtr(a) * ndtr(b) * ndtr(c)
    nodes, weights = roots_legendre(12)
    for i, j, z, h, l in [(0, 1, a, b, c), (1, 2, b, c, a), (2, 0, c, a, b)]:
        k = 3 - i - j
        for t, w in zip((1 + nodes) / 2, weights / 2):
            s = t * r[i, j]
            v = 1 - s * s
            g = t * (r[k, i] - r[k, j] * s) / v
            f = t * (r[k, j] - r[k, i] * s) / v
            conditional = (l - g * z - f * h) / np.sqrt(1 - t * (r[k, i] * g + r[k, j] * f))
            density = np.exp(-(z * z - 2 * s * z * h + h * h) / (2 * v)) / (2 * pi * np.sqrt(v))
            value += w * r[i, j] * density * ndtr(conditional)
    return value


def oracle(x, y, q):
    tasks = np.cov(y.T) + 0.05 * np.eye(3)

    def gram(u, v):
        return np.kron(np.exp(-0.5 * ((u - v.T) ** 2)), tasks)

    bridge = gram(x, q)
    w = np.linalg.solve(gram(x, x) + 0.01 * np.eye(9), bridge).T
    mean = w @ y.ravel()
    cov = gram(q, q) + 0.01 * np.eye(9) - w @ bridge
    out = []
    for seed in (87, 469):
        z = ndtri(qmc.Sobol(3, seed=seed).random_base2(16))
        row = []
        for i in range(3):
            a = slice(3 * i, 3 * i + 3)
            block = cov[a, a]
            p = cdf3(mean[a], block)
            delta = z @ np.linalg.cholesky(block).T
            miss = delta[(delta + mean[a] < 0).any(axis=1)]
            values = []
            for j in range(3):
                if i == j:
                    continue
                b = slice(3 * j, 3 * j + 3)
                beta = np.linalg.solve(block, cov[a, b])
                values.append(cdf3(mean[b] + miss @ beta, cov[b, b] - cov[b, a] @ beta))
            row.append(p + (1 - p) * np.maximum(*values).mean())
        out.append(row)
    return np.array(out)


x = np.array([[-1.0], [0.2], [1.0]])
q = np.array([[-0.5], [0.55], [1.2]])
for y in (
    [[0.1, -0.02, 0.06], [0.04, 0.01, -0.2], [-0.08, 0.1, 0.09]],
    [[-0.3, -0.25, -0.2], [-0.05, -0.08, -0.13], [0.05, 0.08, 0.04]],
    [[-0.3, 0.2, 0.1], [0.1, -0.2, 0.25], [0.12, 0.15, -0.21]],
    [[-0.52, 0.4, -0.23], [0.5, -0.4, 0.4], [-0.31, 0.2, -0.12]],
):
    y = np.array(y)
    vals = oracle(x, y, q)
    print("reference and spread", vals.mean(axis=0), np.max(abs(vals[1] - vals[0])))
    result = sorted(search(x, y, q), key=lambda a: a["index"])
    two = np.array([row["two"] for row in result])
    print("estimated", two, "max error", max(abs(two - vals.mean(axis=0))))
~~~
