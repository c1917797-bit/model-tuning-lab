# HYPIC 在 Qwen3.8-27B 上的精度复核

在此负载下，**吞吐复现通过，长回答逐 token 无损未通过**。固定 1024 token 的 dev2 吞吐增幅 36.27%，与参考 +35.9% 相差 0.37 个百分点。127 题重建集上 dev1 的平均相对损失为 −4.85%，但这些请求都走原生路径。实际触发恢复后，dev2 的 22 道短回答与原生逐 token 一致，8 道长回答没有一条完整序列一致。此结果不足以宣称通用无损或完整复现参考方绝对精度。

## 评测对象

用户在吞吐增幅与参考相差 2 个百分点以内后允许进入精度阶段。见[性能报告](HYPIC_SHARED_PREFIX_030.md)。[参考方报告](https://gitee.com/xj_zhang2024/hypic_vllm_ascend/blob/0a6fa34242870346e90e6064a99698cdc2a7d928/docs/HYPIC_DEPLOYMENT_SUMMARY.md)列出 AIS Bench、LongBench v2 127 题、三轮均值 55.38% → 56.69%，提高 1.31 个百分点。没有找到其逐题名单、完整请求参数、原始应答及精度任务的四秩命中记录。不能判断对方测精度时有多少请求复用了前缀。

本次沿用用户指定的 Qwen3.8-27B BF16、vLLM 0.30.0+empty、vLLM-Ascend 0.30.0 和 yyp 物理 2–5 卡，TP4，FP32 递推状态。A 是已安装的原生服务，B 单独加载自主实现的 hypic_prefix。两臂关闭原生自动前缀缓存及 MTP，异步调度、分块预填充、FULL_DECODE_ONLY、最大长度及批 token 预算 40960。使用独立 HTTP 客户端，复用[本项目已有的 AIS 风格模板和 first_option 判断器](../historical_protocol/hypic_quality_eval.py)。没有安装参考项目的实现。

## 三项测试回答不同问题

1. **127 题按原题评测**。dev1 与原生各做 2 题试跑，随后同进程各 3 轮。试跑不入均值。并发上限 16，正常 EOS，最多 1024 token，temperature 0，seed 0，关闭 thinking。沿用本项目历史题型、精度上限及非思考设置。对方未公开完整的客户端配置。模板本身仍要求分步解答。每轮统计 127 题，截断和无法提取答案的题保留，后者计错。每题重复三次不代表 381 道独立题。
2. **8 题长回答诊断**。取重建集里最短的 8 题，保留完整聊天模板，在聊天 token 前加与性能清单相同的填充材料至 32768 token。先用一条合成请求建立前缀，再并发 8 请求。保持原判分规则，专门核验恢复路径。这里的公共前缀是填充内容，答案来自后面的题目材料。
3. **22 题只答选项诊断**。第 2 项的原生臂 8 题均达到上限，判分器均提取为 A。为避免把相同的提取结果误当作等价，另起原生服务与两版独立插件服务配对，仅将题目末尾的解答指令改为只答 A、B、C、D 之一。以改写后完整聊天内容能放入 16384 token 为条件，在原 127 题中选取所有符合条件的题，共 22 题。长度 10337–16012。仍用相同填充方式与 1024 上限，并发上限 8。只接受正常停止且去除首尾空白后恰为单个大写字母的响应，其他均计错。两版 B 复用这组同条件 A。

第 2 和 3 项均单独核对 dev1 和 dev2。dev2 只改物理 KV 写回，原题未对 dev2 重跑。两项改造输入均不参与 127 题分数。三项都没有改变原来的数值验收标准。

## 题目与证据来源

[名单重建脚本](../validation/prefix_longbench.py)从已留存的 503 题数据出发，结合本项目 36 个题目编号、57 个长度约束、43 道 easy 和 84 道 hard、最小值 10352、中位数 22924、最大值 39642，得到 12 份候选。再核对[历史记录](https://github.com/c1917797-bit/model-tuning-lab/blob/550d0e8a79d14121ebdade639363385bd89eb1ee/.agents/workstreams/hypic-independent-20261013/R41_CRITICAL_PATH_DIAGNOSTIC_PLAN_20261026.json)每轮 2967281 个输入 token，仅 1 份匹配。使用本次分词器和实际服务回执再次核对。历史原文件的字节摘要未恢复，项目记录也不能替代参考方的样本证明。

| 资料 | SHA-256 |
|---|---|
| 503 题数据 | `15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2` |
| 127 题有序编号 | `1771c888a20e46ab471fb39d7fdf306de7b7032bc32ad232a24bb83eeb0b6a90` |
| 127 题清单文件 | `f597741353de1f4964b1245a4e5b1276ed84fae1da535d79cf03303947134230` |
| 题目模板 | `f83e3a6a0b6dadd20aa0b1098ae6b2e17a97ad85332c11f93f0b9baa9da97be1` |
| 判分器 | `9c8cf4204964220acd31adc8a3f73332374f123e1b8681a522b33eff33504cc0` |
| 8 题诊断输入 | `22e701f019a144c625000737c47bf3200c391bbd87667828aab24c891572ac90` |
| 22 题诊断输入 | `91bdafb06654dbb8e38a55f843804d32450d655cbfdf762efc9470d748121183` |

## 重建 127 题的实测结果

三轮每组 381 次正式请求，单独统计两题试跑。原生服务与插件服务每轮的提示 token 总数都是 2967281。共 762 次正式请求，0 个 HTTP 或解析流程错误。判分器无法找到选项的响应依旧在分母中。

| 轮次 | 原生 A | dev1 B | B − A，百分点 | 相对损失 (A − B) / A | 答对变答错 | 答错变答对 | A / B 截断 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 57/127，44.88% | 55/127，43.31% | −1.57 | +3.51% | 4 | 2 | 68 / 65 |
| 2 | 54/127，42.52% | 59/127，46.46% | +3.94 | −9.26% | 1 | 6 | 69 / 62 |
| 3 | 54/127，42.52% | 59/127，46.46% | +3.94 | −9.26% | 1 | 6 | 68 / 65 |
| 三轮汇总 | 165/381，43.31% | 173/381，45.41% | **+2.10** | **−4.85%** | 6 | 14 | 205 / 192 |

三轮均值按相对损失 ≤1% 通过，百分点损失为 −2.10，B/A 为 1.0485。第一轮单独计算超过门槛。对照参考报告，A 和 B 的绝对分数分别低 12.07、11.28 个百分点。两臂之差比参考多 0.79 个百分点，不能用于判断跨模型的绝对精度。

| 分组 | A 答对数，按轮 | B 答对数，按轮 | A 正确率 | B 正确率 | 损失百分点 | 相对损失 |
|---|---|---|---:|---:|---:|---:|
| easy，43 题 | 22、21、20 | 21、23、22 | 48.84% | 51.16% | −2.33 | −4.76% |
| hard，84 题 | 35、33、34 | 34、36、37 | 40.48% | 42.46% | −1.98 | −4.90% |

**插件在这 127 题上没有复用前缀。** 所有题的输入长度都不等于 32768。2 条试跑和 381 条正式请求均单独匹配到 native 调度记录，计算起点为 0。四个 worker 在此阶段仅初始化。两臂同轮选项不同的题数依次为 13、11、12。同一原生组跨轮也有 11、14、14 题不同。三轮数据只说明挂载插件后按原生路径运行的总体分数没有下降。

### 截断对分数的影响

| 分组 | A 答对 | B 答对 | A 无法提取 | B 无法提取 |
|---|---:|---:|---:|---:|
| 正常结束 | 122 / 176 | 130 / 189 | 0 | 0 |
| 用尽 1024 token | 43 / 205 | 43 / 192 | 7 | 6 |

A 截断 53.81%，B 截断 50.39%。原生组所有截断回复均未出现模板要求的 `correct answer is`，B 只有一条出现。first_option 可以从尚未写完的解释中提取选项。净多出的 8 个正确答案全部来自正常结束组的计数差，正常结束的题目集合也发生了变化。不能把这项分组当成重新定义的准确率。绝对精度与参考之间的差距需要更多信息才能归因。

## 确认实际命中后的结果

每组独立启动服务，先用同一条 32K 合成输入返回 1 token 建立缓存。只统计后续题目。检查每个 HTTP 响应 ID 对应唯一调度条目、16384 个已计算位置和专属票据。四个 rank 各自读回 128 份状态，每题均恢复 16 层注意力 KV、48 层递推状态及 48 层卷积历史。一次恢复的读回校验不能证明后续生成与另一调度下的原生逐 token 一致。

### 8 题延用原回答方式

| 版本 | 四秩命中 | 判对 | 触及上限 | 选项与 A 相同 | 完整 token 序列与 A 相同 |
|---|---:|---:|---:|---:|---:|
| A | 无插件 | 1/8 | 8/8 | — | — |
| dev1 | 8/8 | 1/8 | 6/8 | 7/8 | 0/8 |
| dev2 | 8/8 | 1/8 | 7/8 | 8/8 | 0/8 |

按重建集从 0 开始编号，题目依次为 55、118、107、30、83、13、88、101。对照 A，dev1 首次不同的生成位置依次为 300、433、192、202、204、21、134、98。dev2 为 300、321、192、3、237、21、139、98，位置从 1 起算。原生组 8 条全部被提取为 A，dev2 也全部是 A。仅靠两组相同的低分无法证明长回答没有受影响。

### 22 题只答选项

| 版本 | 四秩命中 | 有效回答 | 正确率 | 选项与 A 相同 | 完整 token 序列与 A 相同 |
|---|---:|---:|---:|---:|---:|
| A | 无插件 | 22/22 | 11/22，50% | — | — |
| dev1 | 22/22 | 22/22 | 11/22，50% | 22/22 | 22/22 |
| dev2 | 22/22 | 22/22 | 11/22，50% | 22/22 | 22/22 |

三组各生成 44 个 token，选项分布均为 A 5 次、B 4 次、C 9 次、D 4 次。准确率损失为 0 个百分点，相对损失 0%。短回答通过仅覆盖这组样本。22 道题仍不足以在总体上排除 1% 的退化，填充材料也未承载作答所需的信息。下一项有区分力的检查是固定第 30 号题的真实执行顺序和前两个输出，比较第 3 个生成位置的原生及恢复后 logits。再加入作答信息位于复用前缀内的请求。

## 运行证据

下列文件均在 yyp 本次运行目录下。每份 .evidence 包含该组的完整文件摘要。首次原生尝试和首次 dev1 尝试在服务启动前因设备占用被 MAIN 拒绝，均保留现场。后续只在空闲时以新标签启动，没有终止其他作业。

| 相对路径 | SHA-256 |
|---|---|
| `quality38/prefixqa-A-02.sn0zORjP.evidence` | `fa59f9d3887ed280286ca84b854aa43eb0fce44be224b2bc4ac18d6c8641b61a` |
| `quality38/prefixqa-B-03.D8BEmAz9.evidence` | `955f17a7de4a9ec6f75c3d7fb8be61840230d849871c3977429b006c2a49bfaf` |
| `quality38/prefixqa-B-longhot-03-1.rK641hKk.evidence` | `17df678613c0902d38f3cae0f55895efd834b9a75d3d44c97edacc5e0ff6c607` |
| `answer38/prefixqa-A-choice-03-1.1CiAFrvW.evidence` | `502ae1f4fca2466faf73685ae7fed79fe70405bb13061ca455820f925fbd6622` |
| `answer38/prefixqa-B-choice1-03-1.ywkhotuq.evidence` | `a575239ece9d04bac495d01544bd7413d29d2a8b3499e33a349fa253c9fbd5cb` |
| `answer38/prefixqa-B-choice2-03-1.J6zDk1Rr.evidence` | `fea191198febab82104821dc17489dc3ccabc1fed51f5dd906e5529ceb5a8432` |
| `quality38/audit-proxy-03.json` | `499a2ee8618b91b9d4bd5b9db0fd3e90d14366f7738ba44b6180a82634f375d1` |
| `quality38/audit-hot-03.json` | `94e19a497758b91ce00d626c46fcef1742c010d872f7d45218eab7ea284fd5e8` |
| `answer38/audit-choice1-03.json` | `ddfe2363d370ebc9fc9f3eed770df7d167fd8fc9db2131a78bbcc7e323db1f12` |
| `answer38/audit-choice2-03.json` | `50108391ba158f4e2ed5a0b80017550b38533cb433bf2f6181464028e657a18f` |

## 在原机复核

先检出本报告所在提交，使用已授权的原机账户。以下命令只读取既有证据，不需要启动模型。较早的审计脚本曾假设没有命中就不会产生调度行。实际每条原生请求都产生 native 行。当前脚本要求全部原生行与响应 ID 一一对应、没有前缀摘要、起始位置为 0，并验证四个 worker 在该阶段只有初始化事件。只统计有调度票据且四个 rank 均确认的真实恢复。

```bash
set -euo pipefail
p=/home/chicaihong/ascend/qwen36-resume.61jWrLqC
r=$p/execution-20261202T131927Z/continuation-7d-20261217T090302Z
d=$r/hypic-c16-v030.ij5eJbRr
v=$p/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation
y=$d/prefix38
q=$d/quality38
c=$d/answer38
A=$r/prefixqa-A-02.sn0zORjP
B=$r/prefixqa-B-03.D8BEmAz9
for m in "$q"/*.evidence "$c"/*.evidence; do
  name=$(basename "$m" .evidence)
  (cd "$r/$name" && sha256sum --quiet -c "$m")
done
python3 -B "$v/prefix_quality.py" score "$A/quality" "$B/quality"
python3 -B "$v/audit_prefix_quality.py" "$A" "$B" "$y"/p02/wheels/*.whl "$q"
python3 -B "$v/audit_prefix_quality.py" "$A" "$r"/prefixqa-B-longhot-03-1.rK641hKk "$y"/p03/wheels/*.whl "$q" hot-only
cd "$c"
for i in 1 2; do
  t=1
  PYTHONPATH="$v" python3 -B prefix_answer_only.py audit "$r"/prefixqa-A-choice-03-1.1CiAFrvW \
    "$r"/prefixqa-B-choice"$i"-03-"$t".* "$y/p0$((i+1))"/wheels/*.whl "$i"
done
```

## 从头重跑

使用上方变量。需要 GNU/Linux、Python 3.10+、tokenizers、已安装的 0.30 服务、保留的两版独立插件和冻结输入。只在新的授权窗口和空闲卡上重跑，更新 MAIN 所在目录、脚本中的截止时间与主机绑定。保留超时、锁、前后资源检查和真实物理卡校验。以新的空目录、未使用过的运行标识执行。下例使用原机目录结构，原窗口过期后会拒绝执行。

```bash
umask 077
h=$(mktemp -d "$d/quality-replay.XXXXXXXX")
k=$(mktemp -d "$d/answer-replay.XXXXXXXX")
tag=${h##*.}
for dir in "$h" "$k"; do
  cp "$v"/{prefix_quality_service.py,prefix_quality.py,prefix_active_check.py,prefix_longbench.py,derive_prefix_hot.py,audit_prefix_quality.py,run_qa.sh} "$dir/"
  cp "$v"/../historical_protocol/hypic_quality_eval.py "$dir/"
  for f in model data.json manifest.json; do ln -s "$q/$f" "$dir/$f"; done
done
cp "$v"/continue_qa.sh "$h/"
cp "$v"/{continue_prefix_answers.sh,prefix_answer_only.py} "$k/"
cd "$h"
py=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TOKENIZERS_PARALLELISM=false
"$py" -B prefix_longbench.py data.json --tokenizer "$d/prefix35/model" --proxy 127.json > reconstruct.json || test $? = 2
echo 'f597741353de1f4964b1245a4e5b1276ed84fae1da535d79cf03303947134230  127.json' | sha256sum -c -
ln -s "$h/127.json" "$k/127.json"
"$py" -B prefix_active_check.py build
python3 -B derive_prefix_hot.py
"$py" -B "$k/prefix_answer_only.py" build
bash run_qa.sh A "prefixqa-A-$tag"
a=("$r/prefixqa-A-$tag".*)
bash continue_qa.sh "$y/p02/site" "${a[0]}" "$tag"
b=("$r/prefixqa-B-$tag".*)
bash "$k/continue_prefix_answers.sh" "$h" "${a[0]}" "${b[0]}" "$y" "$v" "$tag"
```

重建工具返回 2 表示未找回历史原文件，必须同时核对唯一候选及文件摘要。也可直接复用冻结的 `127.json`。恢复历史题单仅需保留的 tokenizer，模型推理只使用 Qwen3.8-27B。原始问题、响应、模型及状态未提交 Git。若 MAIN 在服务启动前因占用退出，保留原目录，待空闲后使用新标签，只重试失败的一臂。
