# SiLU 门控运行时补丁 1.0.0

`scripts/switch_patch.py` 使用 [维护者交付 Skill](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md) 的清单模板和两份静态验证器，将 [算子生成器](SWITCH_CODEGEN.md) 输出的单个门控任务打包。补丁默认关闭，默认示例只走 CPU。它没有改写模型仓、框架安装目录或镜像。CPU 组件已可独立分发，外部绑定支持显式选择待验证的 NPU 路径，状态为 `partial-component`。

## 从仓库根目录构建

运行环境需要具备可撤销 `torch.library.Library` 的 CPU PyTorch。默认示例绑定 `examples/switch_graph/modeling.py` 的完整源码和图任务。已有 P0 生成目录时可以直接从第二条命令开始。请将 `OPERATOR` 替换为已生成的 `operator-0` 路径，将 `OUT` 替换为仓库外尚不存在的输出目录。没有输入时可依照 [算子生成示例](SWITCH_CODEGEN.md) 准备 `TASK.json`。

```sh
python -B scripts/switch_codegen.py generate TASK.json --out OPERATOR
python -B scripts/switch_patch.py build OPERATOR --out OUT
python -B scripts/switch_patch.py verify OUT
python -B tests/switch_extras/switch_patch_cases.py -v
```

`build(operator_dir, out, *, binding=None)` 会调用 `verify(out, *, binding=None)`。两个入口均返回可序列化字典。输出目录包含 `mst-switch-gate-1.0.0/` 及同名 ZIP。清单记录开关、模块、调用点、任务、Torch 发行版版本、源码和各文件 SHA256。ZIP 的时间戳、权限、顺序固定。请将返回的 `archive_sha256`、`manifest_sha256` 和实测回执保存在包外可信位置，复现时使用同一仓库版本、依赖和绑定。版本号标识插件实现，具体制品用上述摘要区分。

校验器根据仓库受信模板重建每个文件和 ZIP，检查完整字节及文件集合。它不解压输入 ZIP、不导入待验目录内容，也不会把归档内的摘要声明当作可信依据。默认示例从重新生成的私有临时副本启动三个独立 CPU 进程。启用前后的请求都使用原始 `model(x)` 入口。

| 阶段 | 通过条件 |
| --- | --- |
| 默认关闭 | CPU 测试进程无补丁事件，原计算与独立参考一致 |
| 显式开启 | 同一 PID 记录激活、批量 16 热路径、尾批回退、撤销。调度器只命中 CPU 一次，输出容差 `atol=rtol=2e-6` |
| 进程内撤销 | 停止新请求后调用 `sys.modules["mst_switch_patch"].rollback()`，恢复原函数对象、撤销临时注册，再次推理结果逐位一致 |
| 卸载重启 | 移除补丁搜索路径后重启，激活标记消失，三个进程的原始参考输出摘要完全一致 |

## 在独立 CPU 环境运行已校验的包

先在受信仓库外校验分发 ZIP 与已保存的 `archive_sha256`，在干净目录解包，核对解包后的目录及 ZIP 与 `verify` 结果。仅对已验证的只读目录执行以下 POSIX 示例。示例用新 Python 进程，启动前没有其他 `sitecustomize`，未使用会禁用启动钩子或忽略 `PYTHONPATH` 的 `-S`、`-I` 或 `-E`。

```sh
cd OUT/mst-switch-gate-1.0.0
MST_GATE_PATCH_ENABLE=0 sh run_with_patch.sh python -B example/probe.py
MST_GATE_PATCH_ENABLE=1 PYTHONPATH="$PWD/example" sh run_with_patch.sh python -B example/probe.py
python -B example/probe.py
```

唯一启用值是 `MST_GATE_PATCH_ENABLE=1`。激活失败时加载器记录 `MST_GATE_FAILED` 并退出 78。仅启动钩子被 Python 发现时该保护才生效。缺少任一受测进程的激活和热路径事件，均无法证明补丁生效。运行时未支持 fork 继承、热并发卸载或与其他替换同一符号的插件叠加。关停时先停止流量，撤销后不再使用置换期间缓存的函数引用。彻底卸载时不用启动器、不继承补丁路径和开关，重启原始入口。

## 审核其他模型的门控调用点

构建和复核时均可传入独立可信的 `--binding FILE`。下面是审核方准备字典的方式。`task` 为已复核的 `generation_tasks` 中对应的一项，`source` 和 `review` 分别为真实模块文件和评审材料的 `Path`。`review_sha256` 用于追溯，校验器不替代审核或验证签名。

```python
from hashlib import sha256
binding = dict(
    reviewed=True,
    review_sha256=sha256(review.read_bytes()).hexdigest(),
    module="reviewed_model.gates",
    owner="Gate",
    entry="silu_mul",
    source_sha256=sha256(source.read_bytes()).hexdigest(),
    task=task,
)
```

`owner=None` 对应模块函数 `silu_mul(gate, up)`。类名对应普通实例方法 `silu_mul(self, gate, up)`。只接受完整语义为纯 `F.silu(gate) * up` 的入口。审核包括张量顺序、状态、别名、副作用、调用点及父包与依赖；不要将其他模型的整个 `forward` 绑定为二元门控。自定义绑定不会打包或执行第三方模型。`build` 和 `verify` 此时只复核制品，`activated` 和 `rollback` 均为 `false`。需由受控运行方单独完成原模型的禁用、启用、撤销对照。受信模块须在启动时可导入且尚未导入。加载器先校验其源文件字节，再从这些字节加载并核对签名。父包初始化与依赖仍属于调用方的信任边界。测试中的模块函数、类方法和被篡改源码均为本地创建的专用样例。

## 外部 NPU 候选与验收边界

默认样例没有镜像摘要、CANN 版本和正式实验来源。这些字段保持空值。两个正式验证器的拒绝原因保存在 `validators`。自定义绑定可额外携带 `provenance` 对象，仅接受完整真实的 `image_digest`、`cann_version`、`experiment_id`、`branch` 和 `commit`。镜像摘要使用 `sha256:` 前缀，分支遵循 `work/*`，提交是完整 40 位十六进制值。

只有外部已审二元门控绑定显式指定 `backend="npu"` 并提供完整 `provenance` 时，才进入 NPU 候选检查。构建先在私有临时目录运行 Skill 与仓库两份验证器，任一失败均不写出候选。复核会再次运行两份验证器。调用方须同时检查 `backend=="npu"` 和 `npu_candidate is True`。缺省或指定 `backend="cpu"` 时，即使补齐上述材料也不会选中 NPU。静态校验只验证格式和文件身份。来源、镜像和授权的真实性由现有外层驱动独立核对。

在经授权的环境，沿用唯一开关 `MST_GATE_PATCH_ENABLE=1`。加载时核对绑定摘要、Torch 发行版版本与原始模块，只有满足形状、精度、设备、内存布局、梯度与数值域条件的 NPU 张量才会进入生成的调度器并惰性加载校验过源码的 Triton 内核。设备不匹配时调用原始函数，内核编译或运行失败会抛错。`MST_GATE_ACTIVE` 仅证明安装成功，实际命中还需同一进程的 `MST_GATE_HOT` 与 `stats.npu`，并在外层进行设备同步、数值和性能验证。张量数值域检查会引入同步成本，尚未测量端到端收益。

构建和复核不会导入外部模型、探测设备或运行内核。组件不提供真机编译、各角色激活、性能矩阵、独立质量或生产回退证据。`device_compiled` 与 `deployment_permitted` 始终为 `false`。
