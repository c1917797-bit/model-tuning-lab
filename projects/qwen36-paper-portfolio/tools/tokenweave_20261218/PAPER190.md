# MMLU 第 026 组的两道明确退化均发生在第二步排批改变后

[原机回执](../../../../.agents/experiments/exp-20261224-tokenweave-mmlu-026-second-step.yaml) · [逐批独立复核](cohort189.py) · [投影启用条件](../../plugin/q38_weave/src/q38_weave/tw_live.py#L353-L365) · [GDN 直写](../../plugin/q38_weave/src/q38_weave/vtc22.py#L236-L267)

2026-12-24 UTC。yyp 四张 910B4，物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。A 使用安装版，B 增加 q38_weave 0.2.0，measure。MMLU 原题每包 32 条，关闭思考，贪心，正常 EOS，最多输出 2,048 个 token。32K 和 64K 为服务配置。本组两档原生 384 题的输出 ID、文本和停止原因全部一致。

## 第 026 组的同档配对

| 项目 | 32K A / B | 64K A / B |
|---|---:|---:|
| 全序列 ID 相同 | 368/384 | 356/384 |
| 生成 token | 134,386 / 134,307 | 134,386 / 133,269 |
| 截断题数 | 6 / 6 | 6 / 6 |
| 冻结首行可解析 | 21 / 21 | 21 / 21 |
| 冻结正确 | 8 / 8 | 8 / 8 |
| 末行诊断正确 | 325 / 323 | 325 / 322 |
| 末行诊断损失百分点 / 相对损失 | 0.521 / 0.615% | 0.781 / 0.923% |
| 四秩直写次数 | 5,184 | 0 |

冻结首行两档损失均为 0 个百分点，原对变错均为 0。每侧有 363 题未解析。单独复核正常停止的独立末行选项，按全目录从零编号，首次分歧位置从 1 起算。

* 32K 的 3260 从第 12 个 token 开始分歧，原生 130 个 token 正常结束且答对，B 在 90 个 token 正常结束且答错。
* 64K 的 3206 从第 54 个 token 开始分歧，原生 1,449 个 token 正常结束且答对，B 在 477 个 token 正常结束且答错。
* 两档的 3245 均从第 21 个 token 开始分歧，原生 122 个 token 答对，两个 B 的 91 个 token 逐个相同且末行未解析。64K 另有 3193、3210 从正确变为未解析，3197 从未解析变为正确。收益不能抵消损失。

## 为什么下次要核对第二步

两个异常包首步均只接收一条请求。按同一输入摘要从迭代日志独立还原各步，总行数为混合步中预填充行数与解码行数之和。直写次数由四个 worker 的逐步记录核对。

| 包起始序号 | 路径 | 三步预填充请求数 | 后两步总行数 | 直写次数 | 对同档原生的 ID 变化 |
|---|---|---|---|---:|---:|
| 3179 | 两档 A | 1、26、5 | 7,953、1,605 | 0 | — |
| 3179 | 32K B | 1、26、5 | 7,953、1,605 | 384 | 0 |
| 3179 | 64K B | 1、9、22 | 2,726、6,798 | 0 | 19 |
| 3243 | 两档 A | 1、25、6 | 7,748、1,900 | 0 | — |
| 3243 | 32K B | 1、9、22 | 2,845、6,771 | 384 | 16 |
| 3243 | 64K B | 1、15、16 | 4,665、4,963 | 0 | 9 |

出现差异的三个 B 包中，混合步均低于投影重叠所需的 7,168 行。64K 两包还没有 GDN 直写。第 4 包中 3245、3249、3261、3263、3272、3274 在两个 B 中相对原生发生完全相同的变化。直写无法单独解释这些现象。64K 还使用常驻权重布局，measure 未记录逐层张量，不能排除其他路径、先前执行或排批时序的影响。逐段相加与顺序分配相容，实际 worker 行序未被观测。

统一版 020、023、026 共 72 对请求包，67 对预填充聚合形状相同，覆盖的 2,144 次同档对照均逐 token 全等。其余 5 对共 160 次对照有 96 条变化。两档有重复题，不能当作独立样本。统一版分别全等 1,136/1,152 和 1,072/1,152。冻结首行累计各侧均为 22 题正确，仅 42 题可解析。累计末行诊断 32K 为 959→957，64K 为 957→956。单列旧版 896 题。保留之前 2504 的截断风险，未通过无损。

下一项有判别力的对照为相同请求、相同缓存条件的原生计算，分别重现异常包完整预填充步骤，核对 3206、3260 和 3245，不能只固定首步。不得用受控结果替换自由排批。现有控制器继续 029，无重跑。第 026 组首次等卡 37 分 26 秒，后续三个阶段共等 2 秒，19:26:31 UTC 双档完成，19:26:35 UTC 下一组 32K A 准入。旧版吞吐单轮 +10.55% 和 +15.60%，统一版正式轮数均为 0/3。

## 原机只读复核

在本文件所在目录执行。按回执的 recovery.root 和 recovery.quality 拼接绝对路径 H。先验证两份封存清单、输入、响应、评分及四秩事件，再输出行数、首次分歧和跨档相同变化的序号。原题与模型回答留在原机。

```sh
set -eu
H="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK/tw180-release.PXYluumt"
/usr/bin/python3.11 -B - "$H" 4321718ca08c6e7035f261fe0ce79f2a4aa5aef939685f970396ced253cdb0bd 2516cd4c1d22d1834df5c5d962d90c4a7232ad6c565bbadf5d1a8e24609d1e7d <<'PY'
import sys
from pathlib import Path
from pair186 import audit
from wave183 import geometry, check, read
from drift172 import difference
job=Path(sys.argv[1])
ref={}
plugin={}
for k,pin in zip((32,64),sys.argv[2:],strict=True):
    summary=audit(job,k,26,pin)
    part=job/str(k)/'part-026'
    print(k,summary['diagnostic_ordinals'])
    native,scores0={},{}
    for arm,sub in (('A','native'),('B','candidate')):
        v=read(part/f'{arm}.score.json')
        root=job.parent/v['owner']/sub
        packets=geometry(root,v)
        for start in (3179,3243):
            packet,=[p for p in packets if p['first']==start]
            path=root/f'batch-{start:05d}'
            lengths=list(map(len,read(path/'REQUEST.json')['prompt']))
            pos=0
            for n,c,d,g in packet['prefill']:
                check(sum(lengths[pos:pos+n])==c,'not compatible with successive whole prompts')
                pos+=n
            check(pos==len(lengths)==32 and packet['gap']==0,'coverage')
            print(k,arm,packet['prefill'],packet['steps'],packet['direct'])
            rows=read(path/'RESPONSE.json')['choices']
            offset=start-3147
            scores=v['scored'][offset:offset+32]
            check([s['ordinal'] for s in scores]==list(range(start,start+32)),'position')
            ref.setdefault(start,(packet['request'],rows))
            check(packet['request']==ref[start][0],'input')
            print('same as 32A',sum(x['token_ids']==y['token_ids'] for x,y in zip(rows,ref[start][1],strict=True)))
            if arm=='A':
                native[start]=rows
                scores0[start]=scores
                continue
            print('changed, first differing position',[(start+i,difference(a['token_ids'],b['token_ids']))
                  for i,(a,b) in enumerate(zip(native[start],rows,strict=True)) if a['token_ids']!=b['token_ids']])
            for i,(l,h) in enumerate(zip(scores0[start],scores,strict=True)):
                if l['last']!=h['last']:
                    print(i+start,[(s['last'],s['length'],s['finish']) for s in (l,h)])
            print('mixed rows', [c+g for n,c,d,g in packet['prefill'] if d])
            plugin[k,start]=[c['token_ids'] for c in rows]
for start in (3179,3243):
    left,right=plugin[32,start],plugin[64,start]
    print('B/B equal', start, sum(a==b for a,b in zip(left,right,strict=True)))
    print('changed identically vs 32A', [start+i for i,(l,r,orig) in
          enumerate(zip(left,right,ref[start][1],strict=True)) if l==r and l!=orig['token_ids']])
PY
```
