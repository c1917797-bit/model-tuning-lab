# C16 混合帧 FA 提交合并

目标 40请求/C16/1024 的三轮吞吐变化为 −6.0471%、+7.7639%、+11.2838%，平均+4.3335%，按两臂总墙钟汇合为+3.7327%；首轮回退，尚未形成稳定目标收益。作业退出0，240条SSE均完整输出1024token且APC3072两臂一致，四秩累计480条真实命中票均通过独立复核。保留全部结果，完整精度继续后置。

运行源码1fea7fde的实际 rank0 命中票显示，两轮各40个热预填充帧伴随420个 native decode 行。源码的 FA hook 遍历每个 stage，分别调用 hybrid_attention_prefill；该函数每次提交一次缓存写入与一次 FIA。此处存在可合并的提交开销。它是源码及实际混排计数给出的优化机会，尚未通过硬件时间线证明是当前回退的根因。

新准备目录：`/home/chicaihong/ascend/hypic-paper-worker-fused-mixed-fa-v1-20261210.1p7t2eql`，核心 SHA-256 `707bff10dd05145507c5125d60c17638ae3497cab97f77332d45922826dd29d3`。显式开关为 `--fuse-mixed-fa`，默认关闭，运行配置与资格证明绑定该开关。当前已测1fea源码没有被修改。

合并方案把同一真实 frame 的 query spans 拼为一个 TND 调用，各 span 保留原来的逻辑 KV 终点。每段 query 仍对应从 KV终点−query长度 开始的连续位置，因此 prefix/seam/query 的因果边界保持原值。每个 span 使用所属请求的真实 page row；短 page row 只在实际KV长度以外重复最后一个有效页，不改变可见KV。批次输出保持原始 packed row 顺序。

K/V 写入先排列所有实际计算行，再排列各热片段的公共缓存行，槽映射使用同一顺序。正文 K 仍按原位置差重旋转，V 保持原值。准备阶段拒绝跨请求写槽重叠；逐层检查 frame 计划、控制张量身份与版本、正文摘要、rank及层、shape/dtype/device。原有 GDN 提交前设备槽检查、全64层读回及原生续算资格路径保留。

本机11项CPU控制均通过。新增控制包含原生 decode、prompt tail、热片段三种 stage，使用独立 FP32 因果注意力参考：合并与逐请求输出及完整缓存字节相同，缓存写入和注意力调用各从3次降为1次；重叠槽、元数据突变、错误rank正文被拒绝。这不是实际原生 FIA、整模精度或 E2E NPU 结果。

接下来先在现有 MAIN 的空档做同输入原生 NPU FIA 对照，覆盖15条decode加一条32K热prefill及不同KV长度。通过后，再以新源码验证64层TP4状态写回、全请求真实命中与短任务，之后测C16长输出。原生 decode 图作为另一个独立变量验证，不把未测的两个变量叠加后直接宣称收益。

`probe_fused_mixed_fia.py` 已准备两种同输入帧：15条 decode + 32K热prefill，以及14条decode + 32行prompt尾块 + 32K热prefill。各请求使用不重叠、随机物理顺序的128-token页，不同逻辑KV长度；检查完整缓存字节、未写哨兵页、逐stage输出及前缀/seam/query边界的FP32因果参考。微计时仅覆盖单个FA层，不能当作整模收益。

该探针及带显式开关的队列入口已暂存 `/home/chicaihong/ascend/hypic-paper-native-probes-fused-v1-20261210.trmtbwr0`，探针SHA-256为`c7bcccbbb35da7562c678a88ece193c7e8d772cbf581fe12bcbb8c0efbec3d46`。延后观察器操作`exec-000000000000007a`先等原三组性能退出0，随后运行固定镜像11项CPU控制，全部通过才申请现有MAIN的物理2单卡420秒短测。未修改当前性能worker，未启动完整质量评估。

2026-12-10观察期间，AWMCP主入口及ru入口短暂返回HTTP404，恢复后从原操作句柄确认完整三组正常退出，四个原worker均已退出；没有按连接故障重启性能作业。

延后探针首版在CPU控制阶段因检查脚本不在worker目录而失败，未提交NPU。第二版改为从冻结candidate或canonical根选择原检查文件，并把candidate路径固定在Python导入路径首位、逐项校验707bff核心身份。11项固定镜像CPU控制全部通过，当前通过既有MAIN等待物理2单卡420秒短测；其他TP4作业运行时不抢占。新探针尚无实际NPU结果。历史manifest准备器仅做语法与CLI检查，未生成或运行完整任务。
