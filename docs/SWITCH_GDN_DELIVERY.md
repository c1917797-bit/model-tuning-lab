# Qwen3Next 的两个独立 CPU 补丁包

[交付入口](../scripts/switch_gdn_delivery.py)只处理本地随机权重微型模型。先由[筛选流程](../scripts/switch_gdn_screen.py)重放原生记录和诊断，确认值得比较的阶段，再为每个候选单独建包。两者共用一个开关，不能在同一模型上叠加。

| 候选 | 干预位置 | ZIP 中唯一的 kernel.py |
| --- | --- | --- |
| `conv` | Decode 的 `causal_conv1d_update` | [单列卷积](SWITCH_CONV_KERNEL.md) |
| `chunk` | Prefill 的 `chunk_gated_delta_rule` | [短序列分块递归](SWITCH_CHUNK_KERNEL.md) |

## 构建和静态复验

在仓库的 Python 脚本中调用以下接口。`kind` 取上表中的一个值。`folder` 必须是全新目录，计划和回执保存在目录之外。

```python
import switch_gdn_delivery as delivery

pins = dict(evidence_sha256=evidence_sha256, commit=commit)
report = delivery.build(kind, folder, **pins)
assert report == delivery.verify(kind, folder, **pins)
```

使用 [screen](../scripts/switch_gdn_screen.py) 时，`evidence_sha256` 来自候选名和重放后的完整诊断上下文，`commit` 是经源文件比对的 40 位 Git 提交号。直接调用交付接口仅核对这两个参数的格式和绑定关系。调用方必须从可信来源独立取得两者，核验模型权重和输入。

同一份受审代码和输入生成同名目录 `mst-switch-gdn-{kind}-1.0.0` 及其 `.zip`。目录名也是 ZIP 顶层路径。清单记录源模块、原生函数、各文件摘要和输入身份。沿用[原有交付工具](../scripts/switch_patch.py)固定 ZIP 顺序、时间和权限。复验逐字节比对工作树重建值、包目录和完整 ZIP，拒绝多余文件、符号链接和混用两种实现。此过程不会运行交付包或模型。

## 激活和回滚

可信 CPU 工作进程先按原协议加载 `Qwen3NextForCausalLM`，启用推理模式并固定单线程。分别在独立进程中设置 `MST_GDN_PATCH_ENABLE=0` 和 `MST_GDN_PATCH_ENABLE=1`。仅字符串 `1` 启用。

```python
with delivery.applied(kind, folder, model, **pins) as stats:
    output = run_frozen_request(model)
assert stats["restored"]
```

- `applied` 先复验，再将同一份已核对的 ZIP 字节解压至独立临时目录。加载器显式接收目标模型，导入或启动 `run_with_patch.sh` 本身不会修改模型。
- 核对 Transformers 4.57.6 的 Qwen3Next 源文件摘要、已加载函数代码及默认参数、Torch 2.8.0+cpu、CPU FP32、单线程、模型布局和评估模式。仅替换 `model.model.layers[0]` 和 `[2]` 内的 `linear_attn` 实例属性。其他实例、类和框架文件保持原状。
- `stats.active` 表示本次进入时的开关状态。`pid`、`hit` 和 `fallback` 分别记录进程号、命中和回退次数。启用时只记录激活、首次命中、首次回退和恢复事件，每条附进程角色、清单、补丁、内核和上游源码摘要。禁用时事件为空，计数为零。
- 正常退出或请求抛错均恢复原函数对象并清理临时副本。进程变化、借用已退出的函数、干预属性被其他代码替换都会报错。另用[原生工作进程](../scripts/switch_gdn_worker.py)移除开关和包路径后重启，复核输出、缓存、权重与原生身份。单个 `restored` 标记只能证明当前作用域内的属性恢复。

## 复核范围

```text
python -B -m unittest discover -s tests/switch_extras -p switch_gdn_delivery_cases.py -v
```

专项覆盖可复现构建、篡改拒绝、开关隔离、真实微型模型前向、回退和异常恢复。缺少固定版本的 CPU 依赖时，运行时用例会显式跳过，静态检查仍可运行。

这里没有官方镜像、CANN 或服务实验身份。清单如实保留空值，[Skill 校验](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md)和[仓库校验](../scripts/validate_monkeypatch_package.py)都因缺少 `image_digest` 保持失败。结果固定为 `partial-component`、`npu_candidate=false`、`deployment_permitted=false`。CPU 包的可重建性和局部命中无法证明性能收益、模型质量或设备可用性。
