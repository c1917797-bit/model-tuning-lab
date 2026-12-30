# 从已核验镜像生成逐层审核的接口绑定

[准备器](../scripts/switch_ascend_trace_interfaces.py)在取得[状态工单](SWITCH_ASCEND_STATE.md)后、调用[逐层宿主](SWITCH_ASCEND_TRACE_HOST.md)前运行。它只读取镜像中已登记的元数据和源码，不导入模型代码，不启动服务。报价与筛选阶段使用各自冻结的工单和不同的私有新目录。

```python
import switch_ascend_trace_interfaces as interfaces

review = interfaces.prepare(
    rootfs, private_review, ticket, ticket_sha256=ticket_pin,
)
```

`ticket_pin` 来自独立留存的工单摘要。`rootfs` 指向已只读挂载或解包的官方镜像。使用 [0.30.0 的登记版本](../configs/switch_ascend_images.json)和[现有 27B 工单格式](../configs/switch_joint.json)。`private_review` 的父目录须已存在，目标目录必须全新、独立且位于仓外。不要把审核目录放进模块搜索路径。失败后如有部分文件，保留用于排查，换新目录重试。禁止将源码副本和私有工单提交到 Git。

## 根据已选适配项生成

- 原样复用的项只保留在 `active`。已审配置项逐字段保留原始基线，不更改开关。纯配置工单只生成 `bindings.json`。
- 对 `qwen3_5` 架构的 `verify-runtime`，仅接受同时覆盖 `model` 与 `graph` 的上游接口检查。准备器从 `vllm-workspace/vllm/vllm/model_executor/models` 读取下列两份文件。整文件哈希和未绑定调用形式在[接口清单](../scripts/switch_upstream.py)中固定。
- 其他接口、未审核的实现、版本冲突或源码变化均停止。使用 [AST 检查](../scripts/switch_adaptation.py)核验文件、对象、方法、装饰器准入及调用签名。每个未绑定调用的第一个位置参数均为 `self`，其余必需参数按下表绑定。只有与登记文件名、字节摘要、符号和完整调用形式一致的记录才可通过装饰器检查。

| 角色 | 源码 | 绑定方法 | 关键字参数 |
|---|---|---|---|
| model | `qwen3_5.py` | `Qwen3_5ForConditionalGeneration.forward` | `input_ids`、`positions` |
| graph | `qwen3_next.py` | `Qwen3NextDecoderLayer.forward` | `hidden_states`、`residual`、`positions` |

第二项检查解码层继承的上游前向调用，不代表图编译收益。私有副本校验通过后才创建 `bindings.json`。返回的 `binding_sha256` 与逐层宿主的绑定摘要采用相同计算方式。未观察到真实服务调用前，不能断言实际运行路径相同。独立授权后仍须逐 Rank 核实执行的方法来源、每步命中、激活及撤销、状态一致性和引擎释放。

## 离线复核

在 0.30.0 镜像取得的两个原始模型文件上，以下检查已逐字复核登记摘要并通过静态调用绑定。外层模型使用 `Qwen3_5ForConditionalGeneration.forward`。解码层继承 `Qwen3NextDecoderLayer.forward`，真实调用点传入位置、隐藏态和残差。此检查不导入框架，无法证明设备上的实际分支与逐 Rank 调用命中。

```sh
python -B -X utf8 -c "import sys,pathlib; sys.path.insert(0,'scripts'); import switch_adaptation as a, switch_upstream as u; [a._call(pathlib.Path(sys.argv[1]).resolve(), s) for s in u.ascend_specs().values()]" PRIVATE_MODEL_SOURCE_DIRECTORY
```

```sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_trace_interfaces_cases.py' -v
```

[测试](../tests/switch_extras/switch_ascend_trace_interfaces_cases.py)使用不可导入的临时源码和单独的测试摘要，覆盖装饰器、继承方法、签名漂移、配置复用、错误版本和禁止覆盖。通过这些检查不授予设备访问权。
