# 用独立积分复核两步选点

该对照保留了默认抽样的零命中反例。[后续复核](SWITCH_ADAPTIVE_GP.md)用同一组输入比较可选的自适应积分，并单独检查任务间相关的情形。

[两步选点](SWITCH_ACQUISITION.md)用高斯过程估计多个指标同时过线的机会。这里检查固定两个候选、首轮失败后可执行另一个候选的情形。使用合成的标准化特征和观测，未读取设备日志。下表不能推断任何模型的真实过线率。

## 100 组对照

固定两个观测点，两个观测的余量向量相同。枚举 4 种余量、5 个 A 位置和 5 个 B 位置。此时任务协方差为对角阵，每个指标用独立的标量高斯过程计算。两个候选在同一指标上仍有关联，联合通过概率用二元正态积分计算。对三个指标的结果取积可得两者都通过的概率。两个单步概率之和减去该值即为独立参考值。

| 统计项 | 旧方向估计 | 共享并集估计 | 共享并集，首轮 1024 个样本 |
|---|---:|---:|---:|
| 联合概率平均绝对误差 | 0.00457821 | 0.00435171 | 0.00214318 |
| 最差一组的平均绝对误差 | 0.01132202 | 0.01009074 | 0.00850557 |
| 首轮选中参考概率较低者的组数 | 62 | 22 | 7 |
| 首轮平均损失的概率 | 0.01568042 | 0.00036326 | 0.00000386 |

每组误差对两个方向等权，首轮损失等于较高参考概率减去所选项的参考概率。排序先比较联合概率，再比较首轮概率，平手时保留输入顺序。只比较选点器的概率，不涉及费用排序。

默认仍为首轮 128 个样本、条件积分 128 个样本。修正后 25 组误差缩小、26 组增大、49 组持平。以余量尺度 0.15、两点位置 −0.25 和 0.65 为例，参考值约为 0.00821，有限首轮抽样把两项都估成零，并集也被限制为零。不能把抽样中没过线直接解释为配置不可行。

把首轮样本数单独提高到 1024 时，相对修正后的默认值，72 组改善、22 组变差、6 组持平。此对照只说明该网格上存在减少积分误差的空间。当前没有证据支持所有候选一律加大抽样。实际任务间相关、噪声误设及误差校准还需要其他证据。

## 本地复现

在仓库根目录执行下列 Python 代码。为重建旧算法，读取保留方向区分的费用目标下的 `two`，再按旧默认目标重新排序，不使用其费用率。独立积分不调用高斯过程的抽样函数。

~~~python
import sys
sys.path.insert(0, 'scripts')
from itertools import product
from math import exp, inf, pi, prod, sqrt
from statistics import mean
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from switch_planner import search

def kernel(x, y):
    return 0.05 * np.exp(-0.5 * ((x[:, None] - y) ** 2).sum(axis=-1))

def oracle(x, y, q):
    cross = kernel(q, x)
    w = np.linalg.solve(kernel(x, x) + 0.01 * np.eye(2), cross.T).T
    cov = kernel(q, q) + 0.01 * np.eye(2) - w @ cross.T
    sigma = np.sqrt(np.diag(cov))
    za, zb = (w @ y) / sigma[:, None]
    rho = cov[0, 1] / prod(sigma)
    def both(a, b):
        def fn(t):
            return exp(-t*t/2) * ndtr((b-rho*t)/sqrt(1-rho*rho)) / sqrt(2*pi)
        return quad(fn, -inf, a, epsabs=1e-12)[0]
    pa, pb = prod(ndtr(za)), prod(ndtr(zb))
    return pa, pb, pa + pb - prod(both(a,b) for a,b in zip(za,zb))

x = np.array([[-0.5], [0.7]])
err, first_loss, better = [[], []], [[], []], [0,0,0]
maxerr = (0,)
for scale, a, b in product((0.02,0.07,0.15,0.25),(-2,-0.75,-0.25,0,0.5), (0.25,0.65,1,1.5,2.5)):
    y = np.array([[-scale, -scale, 1/(1+scale)-1]]*2)
    q = np.array([[a], [b]])
    pa,pb,ref = oracle(x,y,q)
    scores = search(x,y,q)
    old = search(x,y,q,successors=[[False,True],[True,False]],card_seconds=[1,1])
    old.sort(key=lambda t:(t['two'],t['one']),reverse=True)
    assert scores[0]['two']==scores[1]['two']
    v=[]
    for i, rows in enumerate((old,scores)):
        v.append(mean(abs(t['two']-ref) for t in rows))
        err[i].append(v[-1])
        first_loss[i].append(max(pa,pb)-(pa,pb)[rows[0]['index']])
    better[0 if v[1]+1e-12<v[0] else 1 if v[0]+1e-12<v[1] else 2]+=1
    if v[1] > v[0] + 1e-12:
        print('regression', scale, a, b, float(ref), *map(float, v))
    maxerr=max(maxerr,(v[1],scale,a,b,ref,scores[0]['two']))
print(len(err[0]),better,'mae',list(map(mean,err)),'max',list(map(max,err)))
print('mean first regret',list(map(mean,first_loss)),'regrets',[sum(v>1e-12 for v in group) for group in first_loss])
print('max error',maxerr)
~~~

复核第三列时，把循环中生成 `scores` 和 `old` 的两行换成以下代码。条件抽样规模保持 128，首轮抽样数量变化会影响同一随机数流中后续样本的排列。

~~~python
    scores = search(x, y, q, draws=1024)
    old = search(x, y, q)
~~~

输出中 `regression` 行依次列出余量尺度、两候选特征、参考并集概率和前后两种估计的绝对误差。比较容差为 1e-12。该实验不取代[固定批量验收](../benchmarks/query_rewrite/README.md)或新服务的精度验收。
