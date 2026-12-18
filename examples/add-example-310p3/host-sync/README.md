# 在 310P3 上降低 add_example 的主机同步开销

在已经装好 `aclnnAddExample` 的独立 CANN 9.2.0 环境使用。三个头文件不依赖 CannBot。它们只改变主机调用方法，没有改动算子安装包。实际测量见[实验报告](report.md)。

优化其他算子请从[新算子入口](../../aclnn-quickstart/README.md)开始。本目录保留原实验，不需要把本案例编译到你的业务中。

## 应用接入

调用方初始化 ACL、选择设备 0，并在同一个线程和设备上下文中创建输入输出张量。已验证的类型为连续 ND FP32，形状为 `[N,1,1,1]`，N 取 1024、4096、16384、65536、1048576。以下两种方案任选一个。

```cpp
#include "fast_add.hpp"
#include "poll_add.hpp"

// x1、x2、out 及它们背后的设备地址必须在整个会话中有效。
// 可在两次 run() 之间原地写入新输入。调用前须确保生产者已完成。
void repeat_add(const aclTensor* x1, const aclTensor* x2,
                const aclTensor* out, int repeats) {
    add310::FastAdd plan(x1, x2, out);
    // 关注设备常驻小张量时，可将上一行换成以下声明。
    // add310::PollingAdd plan(x1, x2, out);
    for (int i = 0; i < repeats; ++i) {
        plan.run();  // 每次都等流同步成功才返回
    }
} // 先销毁 plan，再释放张量、设备内存、上下文
```

- **FastAdd** 使用 `aclrtCreateStreamWithConfig(..., 0, ACL_STREAM_FAST_SYNC)`。使用快速同步前，请先确认目标环境支持它。无法固定输入输出地址时，可只用 `FastStream` 创建流，每次重新查询工作区和执行器。参见 `check_io.cpp` 的 `ordinary`。
- **PollingAdd** 使用普通流。提交后最多查询 32 次 `aclrtStreamQuery`，一旦完成即退出循环。最后仍调用 `aclrtSynchronizeStream` 检查完成与错误。对主机 CPU 资源紧张的业务，先在实际并发度和负载下复测。
- 两个封装通过 `aclSetAclOpExecutorRepeatable` 复用执行器，每个实例持有一个 16 MiB 工作区和一条独立流。固定形状、布局、数据类型、张量及其地址。任一变化都需重建。只能串行使用一个实例，禁止多个线程同时调用。若上下游使用其他流，需要显式建立依赖。不要在每次调用中重新构造实例。
- `run()` 失败会抛出异常。调用方需处理错误并终止该次会话。已验证单流固定地址路径，未验证并发共用、动态图、现场服务负载或模型吞吐。完整示例见 `check_poll.cpp`。

## 核对原实验或重测这个案例

[fixed_add.hpp](fixed_add.hpp)、[fast_add.hpp](fast_add.hpp)、[poll_add.hpp](poll_add.hpp)、[host_bench.cpp](host_bench.cpp)、[check_io.cpp](check_io.cpp)、[check_poll.cpp](check_poll.cpp) 与上板版本逐字节相同。构建用 Linux aarch64、G++ 11.4、C++17。后补的 [run.sh](run.sh) 和 [study.py](study.py) 整理了原命令与统计逻辑。统计脚本已在两批历史日志及两批时间线上核验，整合后的启动脚本尚未重新上板。

从本目录执行。只核对源码用第一条。有历史证据包时，第二条使用解包得到的 `experiment` 目录，不需要设备。Python 3.9 及以上，无额外依赖。

```bash
sha256sum -c SHA256SUMS
python3 -B study.py "$EVIDENCE/experiment"
```

新测时先按[原案例第 2 步](../README.md)在隔离容器完成 `reproduce.py --source "$SOURCE" --install-pair "$RUN"`。确认当前安装的是该轮 winner，设备 0 可用且允许使用 CPU 1 做绑核对照。保持这个 shell 的环境，`RUN` 是刚完成的对比目录。新输出目录必须位于仓外、父目录已存在且不含空格。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
export HOST_RUN="$WORK/host-sync"
bash "$CASE/host-sync/run.sh" "$RUN" "$HOST_RUN"
python3 -B "$CASE/host-sync/study.py" "$HOST_RUN"
```

脚本核对入选切块源码及本次构建目录 `build/libcust_opmaster_rt2.0.so` 和安装库的一致性，要求只有 `custom_transformer` 提供自定义 API。库名、目录、工作区或采集格式变化时先排查环境，不能跳过检查后沿用历史结论。它不安装算子。保留环境信息、程序哈希、所有样本及失败日志于本次目录。退出时切回普通流和每次查询的调用方式即可撤销主机改动。

| 阶段 | 原命令参数与检查 |
| --- | --- |
| 主测 | `host_bench` 的十种模式见脚本。6 个进程，种子 `5177+7919*i`，各 2 轮，顺序互逆。每块预热 3 次、计时 240 次。`batch:2` 每次提交 8 个算子，共 30 批，单列吞吐。 |
| 复测 | 3 个新进程，种子 `913+103*i`，各 2 轮，每块 400 次。仅测 `plain,plain:2,cache:2,poll`。 |
| 含传输 | `check_io` 8 轮、4 种方式，`check_poll` 6 轮、3 种方式，各尺寸每块 64 次。每次同步拷贝、逐元素验算。 |
| 独立采集 | 两次 msprof 分别对 3 种方式测 20 次、4 种方式测 32 次。按顺序对照设备、任务 ID、流 ID、形状、时长和时间线。每块去掉 3 次预热，查询时间包含在等待区间。 |

`study.py` 只接受本例的完整日志，按进程、轮次、尺寸配对，比较等样本量的均值及包含两端的 P95。`drop_pct` 为 100 × (1 − 优化均值 / 基线均值)。含传输的每个样本是上传、调用和回传三段之和。跨时段负载可能变化，请单独报告各批。新算子使用[通用工具](../../aclnn-quickstart/README.md)，无需满足本例的形状、模式或 16 MiB 校验。
