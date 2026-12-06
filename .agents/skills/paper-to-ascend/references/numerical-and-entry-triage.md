# 论文迁移停在真机验证时，下一步查什么

从最后一个有原始回执的阶段开始。选择能区分当前两个可能原因的最小检查。只有改动会影响已验证的路径时，才重跑该路径。

| 现场现象 | 维护者动作 | 何时推进 |
| --- | --- | --- |
| 低精度输出刚好超过 FP64 阈值 | 固定首个失败帧、返回 dtype、参考和原指标。用相邻可表示值直接与 FP64 比较，避免中间 dtype 的重复舍入影响下界。再用原归约与分母计算可达误差下界，把输出与内部状态分别归因。 | 下界超过阈值就保留原失败，停止相同契约下的重跑。若产品允许改变返回类型或参考舍入方式，将新契约单独验收。 |
| 文件在宿主存在，生产容器却打开失败 | 从真实调用追踪渲染、逆校验及递归重读的文件，把漏项登记到实际只读挂载。在同镜像、相同签名入口与实际挂载视图中重放出错段，验证移除必要依赖时能捕获错误。 | 入口自带软件检查时只执行一次。设备侧数值结论由随后的真实请求给出。 |
| 容器内有 root，但无法建立挂载命名空间 | 核对运行时接口、容器能力上限和实际挂载权限。同镜像文件系统的 chroot 与 root 所有的只读目录可用于定位入口和路径问题。记录该路径的权限、文件身份及证据范围。 | 先用就绪的运行栈跑真机诊断；要求实际只读挂载的资格，以宿主机运行时生成的挂载视图和重放回执为准。 |
| 项目锁已取得，创建设备容器前又出现计算进程 | 在创建边界重新核对物理卡、计算 PID、进程启动标识与完整容器 ID。仅在确认外部占用、且尚未创建设备容器时，按原授权等待并复核。身份未知或运行中出现冲突时，保留现场、停止推进并归因。核查释放使用本轮创建回执和精确身份。 | 首次候卡前记录单调时钟起点，候卡、验证和清理共用预算，总截止取本次时限与冻结窗口截止中较早者，预留清理时间。恢复观察沿用原任务与截止。 |
| 部分请求通过，下一请求超时 | 按请求关联 HTTP 结束标志、输出 token、各 rank 退出记录及独立数值报告。单列采证与推理时间。优化读证时用同一留存完整帧比较前后数值和状态。 | 报告已完成的请求与首个缺失结果。完整短程判定通过后，再进入同配置整模型配对测量。 |
| 整模型运行栈仍在下载，但有能区分原因的单卡实验 | 并行完成制品迁移、软件检查与单卡入口准备。确认实际逻辑卡到物理卡的映射，在共用调度锁和截止时间内先跑就绪的小实验。固定输入、候选、独立参考，并保留能够分辨误差来源的对照。 | 用单卡回执定位具体算子、计算边界或精度转换。短程资格仍由真实模型采集和独立判定给出，单卡阶段完成后释放设备给 TP4。 |
| 迁移后中间量过线，提交后的状态失败 | 固定构建、输入、节点选择和写入槽。用实际中间量独立重建末态，按 head、tile 和槽定位首个分歧。选择仅保留旧状态衰减、仅保留新值写入等对照，把终止分支、状态布局与更新计算分开检查。 | 保留完整失败回执和原阈值。修复已定位的边界后，用同一输入复测，再用真实帧验证跨请求状态。 |
| 服务完成请求，但插件没有真帧回执 | 分开记录插件发现、每个 worker 的安装和实际调用。若运行栈在初始化时把函数复制到模型类，核对加载模型后的实际类和方法身份；仅改定义该方法的模块可能碰不到模型。记录形状和分支条件，便于区分未安装、入口错误和条件未命中。 | 用真请求证明候选实际参与计算，并按需用同输入比较候选、原生与独立参考。旁路调用需要同时记录真正返回给模型的输出来源。 |

| 同版自定义调度器通过 CPU 测试，真实服务却拒绝源码指纹 | 从真实加载类沿 MRO 核对运行方法、发布插件包装和直接基类。保持原生委托，并以真实配置确认包装器启用的分支。 | 目标镜像的源码绑定和遮蔽设备对照通过后，实机检查最终调用和下游草稿接续。 |

| 四个实际 rank 回执一致，独立读取却报告 AST 指纹不同 | 先核对源文件字节和实际 worker 解释器。AST dump 随解释器版本变化。以目标镜像同版解释器重算，保留原读取器验证过的父进程环境。读取器若自行启动目标镜像解释器，按原命令从宿主调用。按原协议再读所有权、采样、状态和原始 HTTP。 | 所有既有判据通过后保存新签名的独立结果，并保留最初失败回执。 |


## 并行调度和恢复

- 由 MAIN 调度设备，把源码绑定、下载、编译、数据和独立判定的 CPU 工作并行拆开。四卡任务优先占用全组锁。可区分误差原因的短单卡任务走同组共享锁与物理卡独占锁，启动前确认实际逻辑映射、任务归属和剩余时间。
- 同一设备运行保留唯一证据目录、原连接执行号、启动时间和进程组。连接变化时先验证 boot ID，再核对 owner、进程组、卡占用和退出回执。发现活跃原进程时继续跟踪该运行。
- 若目标镜像通过插件替换调度器或页表类，用实际加载的类型及方法来源记录页尺寸、逻辑页到设备小页的转换，以及卷积与递推视图的 shape、stride、dtype 和字节区间。保留相同分配中不重叠视图的正向对照、错页和重叠的反向对照。只读观测器遇到诊断错误时保留原生 HTTP，独立验收再判诊断是否通过。

- 包装原生调度与执行器的交接时，覆盖真实的零 token 批次。空批次可带已完成请求的 ID，worker 仍需收到同一个原生对象以释放缓存。设备屏蔽回放连续验证普通批次、原生空批次与下一次非空批次，确认空批次没有候选附加数据且后续调度序号正确。保留真实服务跨过该边界的证据。

- 计算缓存归属时同时从实际页表构造器核对物理分配粒度和内核逻辑子页。yyp 的 Qwen3.8 27B 在 vLLM-Ascend 0.30.0 使用 896 token 物理页，普通 FA 以七个 128 token 逻辑子页表示。调度器的 128 token 余数保护规则独立于物理页。用实际构造器验证正确布局、错误物理页以及槽位跨页控制。逐次关联 host 提议、每 rank 实际投票和 proposer 返回草稿，确认缩窄是回退，并据此计算真实接管范围。

- 解析原生排空回执时，用发布版方法核对状态变化。已确认的回执可能仍保留在 worker 字段中。yyp 的旧 BOLE worker 在原生 K2 同步后将 `completed` 置为真，实际 RPC 确认并写入回执后将它置回假，同时保留 `drain` 内容。逐 rank 核对原始确认回执，再区分待确认的状态和已归档的回执。

- 跟踪原生排空之后第一步真实普通解码的采样 token 和当前 GDN 槽位。yyp 的一轮在两步原数值与状态局部门通过、34 条流结束后，仍在宽度缩窄处连续产生 10,967 个 token ID 0。原版页表对照中，前一步的本地接受数为 3 而当前只打包两个槽时，B32 有 31 行索引下一请求，末行越过打包边界。同一实机协议保留首个原生 K2 宽度后恢复了首步 96 个非零 token。下一次真实缩窄仍需核对同页归一化的前态、写回和后继输出。单个合法 token ID 0 可正常通过，整批突然全零需由原始采样和 SSE 的相同偏移独立复核。

- 实际生成与独立数值见证分别计时。东莞同父树首帧按 rank 串行校验，每 rank 约 26 秒。应用日志中的吞吐包含这个等待，用作诊断。正式计时仍按冻结的同栈、同输入和无旁路 profiling 协议。

- 将压测端并发、引擎运行队列和实际一步批量分开。vLLM v0.30.0 的原生迭代日志在纯解码步给出当步生成请求及 token 数。缓存准入同时记录实际模型 KV 块对齐和试探请求的命中 token 数。两组正式计时关闭额外逐步诊断并保留一致的通用优化。

- 版本迁移时从原生生产者与消费者同时核对缓存槽。Qwen3.8 v0.30.0 的 prefill 卷积收到二维请求块表，SSM 收到首列，卷积再经原生规范化选择首块。为实际多列和一维入口加正向控制，保留错槽、超量及物理越界的反向控制。

- 同一算子源码和编译器版本仍可能产出不同的设备对象。先用原源码、已通过的二进制和相同输入做重编对照。东莞 F65 的错误前端生成不同的设备段和 launch stub，恢复正确前端与目标架构后，V3 对象字节完全一致。候选仍需实卡核对输出、写回和错槽控制。

- 同时带原生对照和独立数学参考。若 B1 一致但批量候选与独立参考均通过而原生对照偏离，先查原生调用的 ragged 元数据。东莞 A2 FLA 底层的长度表先放起始偏移，再放每行长度。单请求时它与累加边界表相同，B16/mixed 才暴露包装错误。用原生生产者与逐请求原生回放区分。

- 用已安装的原生元数据构造器核对逐行长度和累加偏移。东莞 GDN 的 `actual_seq_lengths` 使用前导 0 加各行长度，`query_start_loc` 才使用累加偏移。提交接口的物理槽和选中节点列表均须覆盖整个实际批量。为 B2、B8、B32 保留错长度与错祖先对照。原生链回放和原 FP64 判据通过后，在同一设备上用相同节点预算计时树验证和选中状态提交。

- 用 CANNBot 的 `kernel-target-driven-rsi` 优化已有算子时，从通过真机数值验收的源码和同一设备事件计时生成基线。保留完整用例、候选源码哈希和每例测量，在原判据通过后才依据性能门槛选择候选。将算子计时、运行时调度和整模配对分别记录。[需求 #329](https://gitcode.com/cann/cannbot/issues/329) · [实现 PR #543](https://gitcode.com/cann/cannbot/pull/543)

- 缓存物理所有权以待访问页的实际字节区间为准，核对 stride、offset、分配边界和选中目的地址。v0.30.0 的真模型 K/V 可以共用同一分配并保持页视图完全不重叠。选中非主候选时还要核验下一次原生 proposer 实际收到的 token、hidden 行和位置。

- 旧栈与候选可能用不同解码步消化同一 token。排查选中次候选后出现的首个后继分歧时，以 token ID 与绝对位置关联两个路径的缓存、hidden 和原始评分。整段输出判据和实际续接判据各自保留。

- 缓存上限、运行分配和首次真 prefill 的临时工作空间分别留证。东莞 v0.30.0 的原生 MTP 在 0.90 容纳实际 30 并发，0.95 扩容后 dummy 通过，真 16K prefill 仍触发原生 FIA/FLA OOM。缩短单次 prefill 调度允许保留完整 32K 负载，正式配对须重新绑定共同的缓存和 chunk 参数。

- 网关恢复后若旧操作索引缺失，先以目标机 boot ID、原运行目录、实际退出码、清理回执和设备占用复原原作业终态。把原始 HTTP 流与四 rank 状态、写回和原生退休证据重新关联，完成独立复核再调度下一项。 长任务将标准输出和标准错误直接写到 owner 目录，避免连接重置截断经控制端转发的管道。独立读取器可以在作业闭合后单独恢复。

## 启动预算和跨目录证据

- 以实际 owner 提供的绝对截止时间核对预算。记录 wrapper 扣除的清理、启动和预热时间，再与客户端实际入场时钟相减。若流在首个诊断帧前超时，检查该帧有无真实下发，并保存负回执。对同一实现复跑时，按实测的模型启动、预热、请求和清理耗时确定阶段额度。
- 跨环境加载同一角色时，先在各自目录解析并验证引用，再按契约比较内容标识。需要同一份共享证据时，继续核对完整引用。要求两个场景的实现同字节时，分别核对受约束的路径，再比较 SHA-256 和字节数。用真实前置证明重放已安装运行时入口，保存结果后再上卡。

- 按实际调用角色核对状态布局。模型缓存、原生运算的私有临时区和设备图持有区可以有相同形状和不同步长。用真实分配方法的约束分别构造 CPU 正反例，再验证同帧读取的字节和区域。出现 layout 拒绝时保留原状态与退出回执。

- 组合原生图与私有图时，在实际后端的捕获入口、图体和重放核对 inference mode 与缓冲区生命周期。启动屏蔽测试应调用同一 Python 图上下文，覆盖真实 inference tensor 的更新和退出时的上下文恢复。启动前的拒绝保留堆栈、owner 清理和设备释放回执。

## 用真机结果校准判断

- MTP1 的真实并发 32 可在一个纯解码步调度 64 个 token。独立读取原生迭代，分别核对请求数和 token 数，保留只接受一请求一 token 的 AR 检查回执。
- 批量的原数值检查失配时，先保留首个真实失败坐标，再按请求逐项应用相同门槛。所有 rank 一致通过的请求才能发布。若原生接口支持缩批，先用同一前态独立对照整批原生和缩批原生的输出、选中槽写回、未选槽保护。覆盖不同现任前驱、分散的请求索引和不同剩余批量。真实运行将采样 token 对齐到 HTTP 输出偏移，并核对候选和回退的请求集合、状态写回与故障回滚。
- 衡量候选在现有 MTP 上的增量时，正式对照沿用同一版本的原生 MTP、相同输入和 SSE 计时边界。冻结协议若另要求原生 AR，单列该对照的配置与结论。用真实接管的层、步骤和请求数限定增量结论。
- 增量归因用新鲜的同配置配对交替测试顺序。用配对轮次作为重复单位，报告每轮差值、汇总和波动。 端点波动大时同时给出配对差的中位数与获益轮次。各臂中位数独立排序后相除可能改变方向。用原始 SSE 的提交至结束时间计算单请求 E2E，另记整批完成时间。核对接管步和普通步，分辨接入开销与整体波动。
- 对投机解码，先用原生的实际草稿、接受深度和采样 token 回放候选可触达的机会。按真实引擎调度分别统计纯解码、混合预填充和尾批。用相同冻结输入的原始 SSE 墙钟与可触达步耗时计算固定轨迹下的理想收益边界。替换单层或单个批宽时，将结论限定在该入口。改变实际接受深度或调度属于新的测量轨迹。
- 移植 BOLE（论文修订版名 Twig）时，在真实候选路径分别验证树形递推、采样前因子驻留、采样后已接受路径状态提交、实际硬件的全模型验证预算。用兄弟分支和错父节点对照区分树形与链式。若要声称显存收益，统计真正分配和保留的全尺寸分支状态，区分资格复核所用临时张量。对 ACL Graph 使用实际二进制，验证重放时改变父拓扑、节点索引和槽位仍与 eager 逐位对应，再核对采样事件和原生对齐拷贝的先后顺序。HYPIC 的入口绑定、独立验收及回滚经验可复用。各论文的状态表示、算子与调度依据来自当前模型和目标设备。
- 引用 BOLE/Twig 在 SGLang 上的结果时，把原生 AR、原生树推测及作者移植的 AdaServe 分开。28 组 MBPP 配置的离线解码吞吐几何平均分别是 AR 的 2.74 倍和最强推测对照的 1.26 倍。Qwen3.5-27B 单卡、批 4 的跨任务结果相对更快的推测对照为 A100 的 1.15–1.20 倍和 GB10 的 1.38–1.45 倍。多轮 Agent 的 TTFT 还受前缀缓存命中与排队影响。记录论文的实际基线、模型、设备、批量与计时边界，在昇腾用冻结的生产原生 MTP 配对测量。[BOLE 初版](https://arxiv.org/abs/2608.01651v1) · [Twig 修订版实验](https://arxiv.org/html/2608.01651v2#S6)
- 加快准入计算后，记录真实帧每 rank 的稀疏复算坐标数与复制量。按卡观察中位数、尾部和最慢 rank，确认更宽的误差上界带来的回退成本。实测须包括设备搬运、精确回退及投票，独立保留每项数值判据。
- 当重排公式通过独立 FP64 而实际 BF16 分数或原生终态逐位不一致，验证原生减法、乘加、归约与舍入顺序。对短主链可以保留这些运算顺序及紧凑更新因子，采样后沿实际路径重放。用冻结真帧分别比较逐节点输出、已选终态和图回放，保留侧枝及整模的独立验收。
- 缓存缩减以实际调度取得的物理页衡量。使用原地提交时，同时证明发布目的页与候选实际借用的前态一致。如果原生上次接受长度选择了另一页，记录每 rank 的合法规范化写入及后继所有权。验证图回放改变选中节点仍读取正确前态，并用错归属、重复页和保留槽拒绝控制证明无写回。
- 同卡的组件配对保留相同真实前态、共有输入行和独立参考。有额外节点、合成补行、私有写回或隔离计时时，逐项记录所覆盖的成本。组件受益要再经真实整模、正式配对和完整质量验证。

- 对递推替换，按实际核入口记录候选与原生各自计算的层、步骤和请求。发布候选的请求在本次递推中应有候选计算，且原生入口收到的请求集合应排除这些请求。同一步有回退时，以缩批后的实际参数证明互斥。用正向原生回退验证计数器确实覆盖原生入口。
- 保留各项原数值门槛。稀疏复算与原生逐位一致，只能校验被复算的坐标。若准入依赖对全行原生数值的预测，先用实际原生运行独立核对每项逐请求判定，尤其是真正触发失败的正向反例。不能证明的请求回退原生。正式计时只移除旁路记录与正确性观测，保留实际参与准入和写回的检查。

- **DeltaLog** 在一个 decode 帧的 1,536 个位置都达到了 BF16 最近可表示值。最优误差比仍为 0.00307437，高于冻结上限 0.00303。这解释了该帧的输出失败。FP32 末态仍需单独定位。[数值下界与原判据](../../../workstreams/qwen36-damp-ascend-20261006/delta_resume_20261130T143218Z/HANDOFF_DELTA_BF16_OUTPUT_FLOOR_AND_BOLE_TP4_03_START_20261201.md)
- **BOLE** 在 32K 输入的四卡运行中完成首请求 8 个 token，第二请求仅收到 3 个。21 份逐帧报告通过，双请求整体验证未完成。留存首帧的校验从 97.568 秒降至 80.012 秒，64 层结果和 128 项状态摘要一致。这次测量只覆盖证据读取与校验。[请求、超时与同帧对照](../../../workstreams/qwen36-damp-ascend-20261006/delta_resume_20261130T143218Z/HANDOFF_BOLE_TP4_FIRST_REQUEST_AND_SHARED_CLOCK_20261201.md)
- **BOLE 后继入口** 补齐 16 个漏挂文件后，原生产软件检查 25/25 通过。外部计算进程在取得项目锁后进入物理 0 卡，该轮在创建设备容器前退出，新增输出为 0 个 token。下一次应复核设备占用，保留已通过的软件检查证据。[挂载修复](../../../workstreams/qwen36-damp-ascend-20261006/delta_resume_20261130T143218Z/HANDOFF_BOLE_10800_GUEST_READSET_REPAIR_20261201.md) · [设备竞争与释放](../../../workstreams/qwen36-damp-ascend-20261006/delta_resume_20261130T143218Z/HANDOFF_BOLE_SHORT8_PRECREATE_COMPETITION_20261201.md)
- **迁移机 2026-12-02 单卡诊断**在同一组合成 GDN 状态更新中，FP32 残差对独立 FP64 的误差为 7.12×10⁻⁸，先把残差舍入为 BF16 时为 1.86×10⁻³。与按同样方式舍入残差的独立 FP64 对照时，后者回到 7.13×10⁻⁸。这三个结果把这组输入上的误差定位到残差舍入，原模型 N16 判定仍保留失败。
- **DeltaLog 真模型复核**在四个 rank 的 64-token prefill 上，FP32 候选末态均达标。两个 rank 的 BF16 输出误差下界为 0.00369600、0.00319191，均超过 0.00303；候选已达到这两个输出下界。较快的 FP32 分块实现通过合成用例，却在两个真实 rank 的末态超差。用同一请求及操作数哈希复核这两个失败，继续保留原验收口径。
- **迁移机 BOLE F65**用目标 CANN 重新编译同一算子源码。合成三节点运行中，输出、累计衰减和值更新均通过独立 FP64 核对，但末态有 62,768 项超差。下一步用同一输入拆开状态衰减和写回，沿已提交节点及存储槽复核。该轮结论限于此次构建的算子诊断。
- **BOLE F65 后继**用设备产出的衰减和值更新重建末态，仍复现同一批超差，状态衰减与写回的拆分对照也都失败。仅补齐设备端向量与搬运之间的同步后，同输入复跑两次均无超差，末态最大绝对误差为 1.55×10⁻⁹。另用已注册的 Torch 算子和独立随机输入验证 verify 与 commit 均通过。历史整模型入口的 commit 使用原生 PyTorch，融合 commit 作为独立候选接入；算子结果只支持此次修复的边界。
- **BOLE 实际接管**第一版短程 HTTP 通过，但每个 rank 的 288 次拦截都因槽索引 dtype 回退原生。第二版沿用实时 `int32` 索引做绑定，只在写入边界构造同设备的 `int64` 索引。TP4 四个 rank 在两次请求中各接管 144 次，在冻结阈值下通过首帧独立对照与三个状态槽的逐位写回检查，token ID 与同配置原生 MTP2 一致。该范围为三位置链式 GDN。

## 接续练习

从一次算子失败回执找出首个超差边界，写下下一条实际命令、两种可能结果分别支持什么归因、需要保存的证据和何时释放设备。复盘时检查下一次接手的人能否找到同一输入、实现和判定器，以及能否据此重跑或决定跳过重复实验。

When both the native output and the bitwise-identical candidate fail an existing
independent BF16 gate on the same captured frame, store the signed native and
candidate verdicts, the terminal-state verdict, and the rank/layer scope. Record
the first failing element and its closest representable BF16 values when the
capture permits it. Use the already-qualified scope for any replacement, keep
native handling for the failing scope, and verify the actual accepted-state
handoff before a long-run comparison. Keep a cohort-wide restore or veto
receipt when an all-rank transaction declined publication. A successful restore
verifies the fallback and leaves the candidate qualification pending.

For a speculative recurrent-state optimization, measure width, selected-depth
frequency, and resident workspace separately. Compare the same-width kernels
using the same operands, randomized selection and balanced orders. Keep all
simultaneously live terminal images in the capacity budget until the sampler
returns. If a shallower native replay is used to estimate whether a deeper
draft would match its bonus token, label the result as a shallower-path proxy.
Measure the actual deeper target, accepted IDs, and state retirement before
using the result in a whole-model comparison.

If an ordinary module-import preflight and the real service disagree on which
released scheduler executes, reopen the exact serving child entry and apply
the platform import order in a device-masked spawned process. Pin each active
wrapper and verify it delegates at the intended scheduler boundary. A reader
for persisted JSON may normalize language-specific array representations before
comparing the complete values. Preserve the original reader failure and reopen
the exact same raw files when no new device evidence is needed.

For a batched speculative state owner, report the actual forward width,
separately qualify each request with the unchanged all-rank numerical gate,
and join the admitted request IDs to the real sampler acceptance and selected
physical states. Reopen the subsequent native drain and the full raw responses,
including requests that used the protected original path. Preserve the observed
candidate coverage and exact service scope before any paired timing.

At a tail-only token divergence, reopen actual target query width, draft count,
drafter fit and target logits at the first differing output. Keep requested
tokens fixed when testing a serving context-cap change. Compare a same-serving
native control at each cap, record which sampled block emitted the tail, and
preserve the original fixed-cap verdict separately. A same-cap successful
candidate uses the original numerical gates for its declared execution scope.

### 连续接管、图启动与单流重放

- 连续接管的多套序号分别从原执行记录取证。用请求集合、逐请求真实采样和原生排空回执关联调度器时钟与候选时钟。第四步在 rank 准备前被拦截时，用第三步真实接受深度和当前 FA 逻辑页内偏移还原拒绝条件，另核对物理页所有权和原生排空。已经完成的前三步仍逐项通过原独立 FP64、四 rank 状态及逐 token 传输判据。
- 图捕获启动后继续核对真实候选准入、实际调用与提交。记录触发 HBM 保留门槛的 rank、尝试和取消次数，以及独立候选数值覆盖。候选接管为零时，完整 SSE 和吞吐只记录原生路径诊断。冻结协议要求的正式同配置配对吞吐提升达到 15% 后，再运行任务准确率。按实际批次逐阶段计算可优化时间预算。
- 验证物化、原生回退和重入的整图时，捕获返回对象保活，复用同一显式流及固定缓冲区。对每次回放比较选中及未选状态、各阶段输入输出和缓冲区身份，并逐位比对 EAGER。用独立 FP64 继续判断 FP32 状态。BF16 的 EAGER 一致性和对独立 FP64 的原输出门槛各自判定。
- 同一当前位置的宽二、宽四原生前向分歧时，先匹配各 rank 的当前输入、投影、卷积后操作数和门值，再记录递归实际读取的 FP32 种子、逻辑行与物理槽位。现时操作数相同且读入种子已分歧时，沿原生接受前缀回查上一终态和首个不同操作数。对 β 分歧逐项比较 L19 输出、L20 输入和残差、RMSNorm、B/A 投影入口、实际 B、门控输入与门控输出。记录打包矩阵形状和逻辑行，在同一实际输入下逐一控制形状和位置后再归因。
- 原始 JSON 与独立 SSE 解析值的容器类型不同时，只在读取边界统一表示。原比较按相同顺序复核全部摘要，并用单个修改摘要的反例校验拒绝路径，保留首轮失败回执。
- 快读回保留完整独立 FP64 和逐 rank 原生状态门槛。用全 rank 的精确操作数摘要匹配可配对的实际帧，分别报告诊断耗时和配对样本数。终态别名需要验证设备端原生结果有限且逐位一致、缓冲区生命周期有效，以及独立读取仍覆盖原行，按实际消除的重复字节记账。
- 用每次实际重新接管的驱动空闲、仍持有且无别名的私有 Work、原生排空和原生 K2 回执验证余量。分别记录保留态下限和完整新分配门槛。原生 K2 通过后继续关联至同一真实请求代的下一次候选准入。若租约先结束，保留原分配门槛、原生回退及当前未闭合回执。不同 KV 容量下继续核对真实 KV 峰值、完整流和抢占。
- 窄批次接管同时要求当前真实的全批草稿、剩余输出和逻辑页门槛、原有物理所有权。按上一步原生采样与当前请求代关联实际位置。为原调度前和原前沿推进前分别保留类型化拒绝回执。只有档案几何和新一轮原生完整流时，继续等待同运行四 rank 数值与候选发布。
- 原生投影的首个差异同时改变矩阵行数和打包行时，固定实际 BF16 输入行、实际已加载权重和输出通道。先在同一行比较两个矩阵形状，再在同一矩阵中比较两个固定行。保留完整实际采样输出，随后用同值邻行和不同分配偏移检验分块与存储对齐。
- 草稿 token ID 0 可能来自正常采样，也可能来自原生跳过提议时的零填充。通过当前 released 提议与跳过分支、同一实际回读张量、四 rank 当前帧和请求世代确定来源。继续执行原输出预算、页内位置和原生清退判定。
- 首处投影分歧做因果对照时，在独立可识别的实际请求和位置只替换该处值。保留干预前相同状态、实际 rank 分数、采样及完整流，并用来源已验证的原生对照核对干预后状态。记录其适用坐标和可回证的分数范围。
- 同一批请求可以在不同原生排空中返回相同 token 映射。用已签名的调度序号、实际逐请求输出偏移、相邻原生交接收据和原所有权证明区分事件，保留原始判定及恢复结果。
- 混合与纯解码切换时单列整批 drafter 的上下文临界值。固定客户请求的输入和输出长度，核对实际目标最大位置、发布栈添加的候选宽度以及缓存物理和逻辑分组。若对照共用的上下文上限调整，重新留存两组实际配置、输入、资源和配对。
- 采样分段用原选中帧和四 rank 最慢端合并，分别记录已有主机同步区间、原 FP64 比较与真正写回，并区分由设备队列带入的耗时。新计时的附加成本也留证。
- 混合解码宽度先核对已安装的元数据和物理槽扁平逻辑。按请求保留原槽和接受计数，在完成独立分组证明后再按物理位置回拼。对跨请求槽和部分提交增加反例。
- 分别核对真实启动配置的最大草稿宽度、每组物理预留和每次实际目标与提议宽度。启动日志先和本次实际配置匹配，同一模型任务的运行时限宽独立逐 rank 验证。
- 重入准备用同一排空、世代和实际提议签名，在四 rank 通过原所有权和余量后再临时分配。确认原生输出前沿及旧状态未改动，并将准备撤销、实际前向、提交和清退分别验收。
- 图捕获与 Work 重入需在同一实际帧关联。记录实际通过了几轮同批原生 K2、图帧与 Work 交集和独立 FP64 覆盖。单轮 K2 复用回执只适用其已观察范围，多轮 K2、单行接受形状及跨模式逐 token 继续按原判据验收。

真机回执与完整摘要见 [2026-12-04 维护交接](../../../HANDOFF.md#续跑接续点)、[后续真机回执](../../../HANDOFF.md#12-月-4-日续跑真机回执) 及 [L20、窄批与图模式回执](../../../HANDOFF.md#l20-投影窄批接管与图模式-work-的后续回执)。

## Mixed batches and timing witnesses

For mixed prefill and decode, derive candidate eligibility from the installed
scheduler's actual order, prompt frontier, and physical state tables. Bind the
unmodified prefill and nonselected decode rows through their original write
destinations and sampled outputs. Reopen the accepted candidate's following
native state read before permitting wider mixed activation. Measure time spent
in each eligible batch shape against the whole run before interpreting any
isolated kernel speedup.

When a timed path checks exact equality to original bytes on each rank, account
for native reference work, copies, synchronization, and rank reduction. If
rank-local byte equality permits a local fallback, preserve signed zero and
validate finiteness. Record local votes and independently intersect them by
request and layer across ranks for coverage. A successful timing witness does
not replace the original independently gated numerical run or normal-EOS
quality coverage.

For throughput-first work, compare delivered tokens over actual elapsed time.
When using accepted tokens per decode step for sensitivity analysis, derive
the counts from the sampler and verify their request identities on the wire.
Compare against an adjacent native step cohort and label scope and geometry.
Use phase clocks to prioritize costly recomputation and synchronization before
expanding an expensive candidate to more steps. Reuse identical runtime knobs
across a whole-model comparison, preserve unmodified correctness gates, and
report each latency measure alongside the observed throughput.


For a passive graph timing probe, reproduce the installed forwarding wrappers
in the device-hidden fixture. Bind the live replay to the original caller,
compiled partition, current entry, and actual stream. Verify intervening
wrappers by source and their forwarded callable. Compare captured input
addresses, typed arguments, and output storage lifetimes separately before
admitting an alternate graph. A dormant graph can lack a reusable typed view
while timings of the current original call remain readable.

When mixing queued Torch operations and direct ACL kernel submissions, verify
when the current stream accessor drains host submissions. A cached raw
handle can let a direct launch overtake a pending fill or timing event.
Check actual launch status and writes against finite sentinels. Report
device intervals and host time to completion for the same matched calls.

### 固定容量、读回解释器与首个前向分歧

- 同一轮共享私有工作区的多次接管，分别记录连续步、排空、真实再接管和
  原 FP64 覆盖。重入时用当前全部 rank 的请求集合、采样、缓存归属和
  排空回执连接不同序号。对于 FA 逻辑页门槛，保存实际跨页请求数及其偏移。
  两条跨页请求不能满足恰好一条的资格条件，已有正确性与完整传输证据
  仍按实际已执行的规模留存。
- 同一请求的宽度对照先固定真实 token 行、位置和前态，再逐层收集所选
  行的输出边界，按四 rank 报告首个不同层及前一层哈希。只在观测的模型
  前向范围内定位。给不同宽度补同一坐标的原生对照后，再判定递推和所有权。
- 重用原形状的图候选时，核对实际加载的张量持有区与计划的 KV 块数。
  用原生分配前的实际预算及每个 rank 的准入前可用字节解释容量否决。
  固定块数的候选和对照采用同一发布版参数。完整 SSE、零抢占、原数值门槛
  和跨模式逐 token 对照都要分别记录实际结果。
- 当父读回器使用服务镜像的 Python，而子读回器调用系统 Python 时，先
  在设备屏蔽的条件下复现原继承环境和干净环境。系统解释器缺失
  `encodings` 时，给独立纯 CPU 子进程清除镜像的
  `PYTHONHOME`、`PYTHONPATH`、`LD_LIBRARY_PATH`，以原始输出和原检查函数
  在新的独占证据路径重跑。保留旧失败。恢复解释器后还要按同一冻结输入、
  真机输出和逐 token 门槛完成跨模式对照，不能从分配器、FP64 或图选中
  态的子项通过推导整轮通过。

- 已发布 Worker 把 donor 方法复制到实际模型类时，嵌套预检须核对真实目标类的方法身份和修改时序。真实层身份从当前 forward context 的对象和层号核对，保留实际模型前缀。原生请求通过而观测为零时，复查真实调用先于资格分布结论。
- 续帧以原实际续帧准入收据和未触碰的当帧门槛取证，另核对前帧释放、种子以及暖态来源。原生 Q2 的递推逐行长度和卷积累计位置分别核验。前缀对齐可能读取比最终接受深度更浅的状态，必须证明实际读取深度都由同一真实请求的原槽位提供。
- 实际选态发布须分别统计候选比较覆盖、各 rank 本地数值许可、原共同许可和最终写回。完整 32 路比较可以和合法的局部回退同时成立。独立判定器复核每路实际发布来源、最终状态和原生回退，沿用源路径的共同许可与门槛。
- 从影子对照切换实际前向时，分别验证原见证缓冲区身份与正式调用返回的候选张量。四 rank 用当帧逐位比较和原有集体投票决定实际消费或共同回退。原独立判定器要核对真实调用端的来源，保留原数值与发布判据。待重复计算实际删除并得到配对实测后再归因性能。
- 用同容量原生整模的阶段耗时计算候选资格范围的理论上限。保持未接管阶段时钟与发出的 token 数不变，先算该范围耗时全消除时的吞吐，再对照验收目标。可按 B1–15、B16–31 和 B32 单独记账。将这个上限标为固定轨迹推导，正式收益仍来自配对实测。
- 将配置草稿深度、实际草稿深度、保留槽位和各层运行时收到的索引张量分别记录。同形状图桶仍可分流到不同的设备索引分支。只读探针应以完整模块路径辨认主模型与提议器，证据格式不合格时记录观测否决并交还原始输出。主动快路径需要独立核验本次行长、前次接受数、初始化状态、槽位所有权及图输入语义。
- 被动观测的暂存空间按真实张量元数据和同帧选中行计算，保存实际容量和首次缺失位置。先复核同臂完整原始流；读取不到的边界保留缺失。前态或输入已发生偏移时，将因果实验移到更早的同一真实请求位置。
- CPU 数值验证优化先在同一实现语义下对照原 Torch、现用组件和候选。保留完整峰值的浮点位和越界数，覆盖相对与绝对阈值、非有限值、张量布局与回退。分别报告 CPU 叶子耗时和真机服务耗时。

- 在两个接管次数不同的模型运行间，使用实际保护步和排空数对照阶段总量与单步分布。固定负载并不保证相同的候选覆盖。若同源空跑也有逐 token 差异，复查冻结请求角色、首个输入形状分叉及真实投影前沿。保留正式逐 token 否决，并将来源归因留给带真实前态和对照输入的链路。

- 在状态物化优化中，将新旧路径逐位相等、相对独立 FP64 的状态门槛、原返回 dtype 的输出下界分别验证。跨步复用只接收上一步真实完成、当前槽位和世代一致的原生状态。任何重置、换槽和紧凑路径写回要求重新物化。逐步检查全部未分配槽位。

- 在只读探针判定中，跨正负样本共同验证原生调度序号、请求摘要和原对象返回。仅正样本须满足目标路由条件。对误入相似形状的非目标阶段，以原始路由和具体拒绝条件独立闭合，保存完整负样本计数。
- 探针的设备临时分配也会占用候选工作区。若后续真机准入因显存不足否决，先核对探针临时空间，再用原生视图直接读取所选前态。在独立收据中验证原始准入条件及同臂完整原始流后使用当前观察。

- 当自然并发的原生重复运行已经出现逐 token 差异，先固定真实 HTTP 请求被 Core 接纳的顺序，保留前缀预处理和预热。用首次原生调度收据验证全部等待请求与原输入哈希，再重复两次同一实际原生路径。用该入口定位数值和状态。正式性能继续使用冻结的吞吐测量路径。

- 整模只读探针的收据落盘成功后再消耗待观测位置。设备屏蔽回归要走真实
  活动分支，并验证两个连续位置、必要字段和原对象返回。区分观测器故障、
  同臂原生输出、候选原数值与跨模式逐 token 结论。
- 复现排空后的失败时，按实际调度序号、原生接续序号、当前 cohort 和前沿
  确认触发。新运行若少接管一次并正常完成，保留原拒绝。后继运行能再走到
  同一边界并记录具体否决字段时，再根据字段改动准入条件。

- 整模配对以冻结请求角色和提示词哈希连接各轮。在每轮内部独立核对
  客户端完成 ID、原 SSE、准入角色和运行时身份。跨进程传输 ID 可以全部
  变化，稳定角色及原始输出仍可一致。保留误用 ID 的原否决和新判定。
- 首个分叉帧的递推输入逐位相同时，记录实际消费的 FP32 状态、对应物理
  槽及原始接受数。沿前一帧的真实终态、采样后写回、准备时读回、实际消费
  逐段核对位置和字节。合法槽位地址不能证明其字节或历史与另一 arm 相同。

- 判断真实建造器共享张量时，要覆盖相同完整范围的切片视图。若允许别名，
  同时核对设备、dtype、数据指针、底层存储、偏移、形状和步长。
  CPU 角色夹具应经过实际安装的建造器入口，并保留克隆或越界视图的拒绝。
- CPU 报告并行沿用原设备读取和写回顺序。每条任务只计算独立的只读行，
  单独收集原指标计数，按行连接后再合并。真机复核各 rank 的实际任务数、
  原数值门槛和同臂逐 token 对照，并分别记录局部耗时与整模耗时。

- 遇到启动故障，先在同一系统 Python 参数下运行实际外层的无设备计划，
  再在推理镜像内用真实 Worker 导入链和原启动钩子验证。叠加
  `sys.meta_path` 查找器时，测试父查找器再次访问实时列表的重入路径。
  外层标准库进程与模型 Worker 分别加载各自所需依赖，并保留旧失败回执。

- 草稿扩宽分别验证真实接受事件、续推张量生命周期和缓存分配权限。
  只读容量日志应区分非活跃页、无哈希页、允许驱逐的前缀页和实际预留页，
  并记录物理页与 FA 后端子块的映射。图回放可能绕过 Python 续推局部变量，
  在实际观测到续推状态及正向所有权前保持原始发布。

- 在 PIECEWISE 模型前向插入只读观测时，以同一真实 `_model_forward`
  的 runner、上下文、线程、rank 逻辑设备和入口当前流证明归属。随后验证
  当地原生 capture 查询为 false，核对张量设备后再取数。保存每个不符谓词。
  `global_stream()` 仍用于原采样与状态更新的原有判据。
- 只读续推回执逐 rank 记录第二步的真实张量元数据、原生发布和弱引用释放。
  弱引用释放证实 Python 对象生命周期。后续执行还需独立证明存储保活、同
  世代可写缓存权限和真实发布；将有哈希的非活跃页与已取得的私有页租约
  分别记录。

- 多层运行时补丁应用完后，定位当前实际绑定的方法和其代码、共享全局变量
  与调用入口。`__wrapped__` 指向的历史原函数可用于保留源码出处。安装
  检查还需覆盖经渲染后被上层捕获的活体函数，并用分阶段回执验证实际激活。

- 组件配对保留实际发布与校验返回的主机时间。登记结束事件、等待和取值
  若发生在原路径返回之后，各段单列。编译属性兼容性由真实 JIT 预热记录
  证明，设备屏蔽的调用夹具不足以证明实机特化参数接入。

- 首次动态接管的整模事件始终计入。定位冷开销时，将设备内核生成和主机
  启动器生成的真实文件时间与原保护事件连接。用同一推理入口的热复测重新
  记录完整负载。预载必须校验实际内核特化、启动器和本次作业所用路径。

- 论文引用的框架版本与作者集成的具体实现分别核对。实际接入按观测到的
  验证、状态重构、写回和通信事件计数。原生回放、候选计算和证据采集的
  耗时分别记录，保留原数值和端到端验收标准。

- 先按冻结测量窗口重开真实日志，比较预填充、混合、满批纯解码和缩批尾段
  的整模时间，再取下一项吞吐实验。保持其余窗口固定，将目标区间的耗时
  假设为零可估计整模最短用时。这个估算用于筛选实验，局部缩短与吞吐
  收益分别按原指标复核。

- 局部计时外推时，按真实轨迹数出实际经过该路径的调用。结合局部绝对
  耗时差和覆盖次数估计整轮收益，并在最慢 rank 的同一时间窗确认重叠
  与等待。随着批量变化，比较原生算子在已捕获图内外的真实调用位置。
  公共的原生快速路径可在原生与候选同时使用，单独记录它的收益。
- 在原生多行调用前采证时，先用实际解释器执行同源函数，核对监控事件
  的次数。需要一对一的输入和输出时，绑定解释器中实际调用指令和
  原返回事件。在真实 rank 上分开记录复制、视图和落盘结果，并核对
  原调用次数与原输出。图回放可能绕开该 Python 事件，单列观察范围。
- 同一编译图体会被一次请求中的不同前向调用。采证或准入需绑定
  实际调用者的位置、调用顺序和当前调度帧。允许原前向照常执行，
  只在确实选择的调用点检查对应的就绪、资源及数值回执。CPU 回归
  覆盖同图体先由普通调用使用，再由目标调用使用的顺序。

- 组合已捕获分区时，先在同一真实进程核对每段的输入地址、输出 ABI、
  原回调消费和图句柄生命周期。包含 TP 集合通信时，全部 rank 在
  发出该段前得到同一执行决定。任一 rank 已发出后，按失败边界停住
  并记录状态，避免部分 rank 发出原路径的另一组集合通信。

- 跨层重构先用同一真实采样帧的因子、接受深度和原生终态验证原 FP64
  包络及逐位状态。分开记录合并启动收益、原生回放的实际移除和覆盖的
  请求几何。增加层数时重新证明生产者事件覆盖全部因子，并按实际余量
  复用私有输出页。
- 缓存私有化分别追溯原生写入槽位与注意力读取范围。用当前块表和
  原生位置证明写入地址，用实际 attention 元数据和原前缀所有权证明
  读取窗口。两个字段来自不同 ABI 时保留原值和序列含义，逐范围校验
  重映射后的读写页及适用工作区预算。

- 用同一请求边界的草稿轮次、草稿 token、接受 token 与实际输出 token
  核对接管收益。调度迭代日志中的 token 统计来自已调度数量，预测每个
  接管阶段的单位成本要使用实际采样和墙钟，并计入扩宽桥接和收尾步骤。

- 修改调度预算时，先读取真实启动记录的可用 KV 以及每页字节，按日志
  显示精度核算上界与已冻结的容量余量。容量否决后保留首份启动错误，
  核对本作业的 boot ID、进程开始时钟和父子关系，再释放已失败的自有
  进程组。后继调度以 MAIN 实际退出与资源回执为准。

- 旁路数值对照同时检查原生状态张量的所有权和释放时点。比较后只保留
  必需的标量、状态码或已取得的证据，在原分组边界释放张量引用。额外
  工作区应统计真实可用显存前后差，并复核之后至少一个原生接管及排空
  周期。

- 外部设备分配的张量视图在真实设备记录原缓冲与借用视图的各项谓词。
  分别验证格式归一化、大小、步长、地址、位视图以及分配器所有权。在
  原设备同步结束后证明借用引用已销毁，再由原所有者释放设备内存。


- 性能阶段沿实际调度顺序配对形状和图模式，再用正序、反序检查持续变化。
  旁路资格需追到真实发布点的分支条件。若异常集中在从未进入新分支的形状，
  先保留阶段配对差异，另行对照进程历史、混合路径是否曾启用以及图和分配器
  生命周期，避免用未执行的旁路解释整段回退。
- 首次实际输出接管分别核对原发布点真实消费的源地址和目标地址、
  全 rank 的同帧同意、原状态所有者与完整长程独立判定。若仍运行原生
  对照和写回，只计为输出接管证据，原生前向去除及候选选态写回各有实际验收。


- 淘汰共享缓存的别名风险时，先确认实际后端布局、真实 BlockPool
  归属及被消费的元数据。在共享物理容量的布局中，用当前有效块表前缀和
  原 attention 实际读写窗口计算物理区间，核对内核子块到物理块的映射。
  分别记录总视图的合法重叠、当帧实际重叠和拒绝原因。只把候选实际拥有
  的页及其合法边界纳入状态写回后的完整性检查。


- 当共享组仍有逻辑表条目相交时，沿原 cache manager 的回收与原
  元数据构造核对作用域。最终按同一真实 `ForwardContext` 和原算子
  消费的扁平槽及接受深度判定，保留历史表和当前实际范围两份证据。
- 启动掩码验证最终执行的解释器、选项和模块来源。区分 Python
  隔离模式对脚本目录及镜像启动器注入路径的影响。修复入口时保留同一
  已签实现、判据和实际独立路径，并留下首次启动的终态。

- 真机候选分量计时关闭大张量取证，并保留原始真机正确性证据。分别计时
  实际准入、在原流提交、设备前向和选态写回、状态回读及跨 rank 决策。
  每个 rank 都带同一实际帧与原生对照，按关键路径核算。原生与候选
  共用的实验准入也单独计时，整模通过输出 token 与墙钟配对复核。
- 昂贵的布局检查先划出同进程可复用的形状、步长、存储和布局契约，
  用相同实际输入验证与旧判定等价。每步重新核对当前分配归属、访问
  边界和阶段元数据。布局变化或账本无法确定时按原准入边界回到原生。
- 连续接管的统计采用真实前向序号、原采样接受和下一步实际种子。
  达到采集上限用更窄的真实窗口继续采集。原生数值否决和真实接管
  回退按各自回执保留，禁止把隔开的合格段拼成一条连续证据。

- 合格窗口间夹有原生数值否决时，仍可验证前一候选写回到原生的
  种子接续。原生桥接完成后用真实采样深度与下一合格窗口的种子
  重新授权接管。以实际执行记载接管段长度和原生桥接状态，并复核
  完整原始请求输出。桥接窗的原始数值否决作为该窗的候选准入结论。

真机回执与正负断点见 [Twig 交接](../../../HANDOFF.md#2026-12-04-twig-exact-resume-evidence)。
