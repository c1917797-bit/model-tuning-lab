# 给 Qwen3Next 短输入分块增加分派对照

[独立复核](SWITCH_GDN_HOLDOUT.md)保留了原生路径。为区分进入补丁本身的开销和省略填充行的影响，[诊断包](../scripts/switch_gdn_placebo.py)增加一组执行完整行循环的对照。原候选、门槛和历史结论保持不变。

| 路径 | 短输入满足条件时的行为 | 能回答的问题 |
| --- | --- | --- |
| 原生 | 直接执行 Transformers 的完整递归 | 同一请求的参考输出和耗时 |
| `placebo` | 经过资格检查、实例分派、私有函数创建和计数，执行完整递归 | 相对原生，经过分派和私有调用有什么影响 |
| [`chunk`](SWITCH_CHUNK_KERNEL.md) | 经过相同路径，只迭代至有效序列末尾 | 相对分派对照，少做填充行计算有什么影响 |

对照组命中表示经过分派。命中本身不表示省略了任何循环行。长度达到 64 时两包都应回退到原生函数。在这些请求上不能归因于少算行。比较应保留不同长度、执行顺序、首 token 和后续解码的结果。

## 单处差异和来源

使用[原交付工具](SWITCH_GDN_DELIVERY.md)重新生成 `chunk` 的四个运行文件，逐一核对预先固定的摘要。按原打包方式将源文件统一为 UTF-8 和 LF。仅替换 `kernel.py` 中 `_rows` 的一行，并复核替换后的完整内核摘要。

```diff
-    return range(start, n if (start, stop) == (1, CHUNK) else stop)
+    return range(start, stop)
```

| 归档内核 | SHA-256 |
| --- | --- |
| 原候选 | `188080695bf461256383bbb2b17bcde29a2f4fe1640ad7d87f526794c4f81ecd` |
| 分派对照 | `2798db8378a692b78209fb13b281883c2f39fcecbf572fcdf244a658cb24389f` |

复用 `switch_gdn_templates/patch.py.in` 和 `sitecustomize.py.in`，更新包身份和载荷摘要。入口仍为第 0、2 层的 `chunk_gated_delta_rule`，启动脚本保持一致。清单的 `diagnostic.source_payload` 记录原候选四个文件的摘要，`payload` 记录新包的四个文件。历史候选 ZIP 要用原实验的提交号和证据摘要单独复验。对照使用本轮提交号和独立证据摘要，不能覆盖旧目录。

## 复验和使用

从仓库脚本调用。参数 `pins` 中的 `commit` 为 40 位提交号，`evidence_sha256` 为 64 位证据摘要。调用方负责从已审核输入取得并核验二者。

```python
import switch_gdn_placebo as control

report = control.build(folder, **pins)
assert report == control.verify(folder, **pins)
with control.applied(folder, model, **pins) as stats:
    output = run_frozen_request(model)
assert stats["restored"]
```

使用新的独立目录存放 `mst-switch-gdn-placebo-1.0.0` 及同名 ZIP。静态复验只比较重新生成的清单、载荷和整个 ZIP。实际运行时使用通过复验的字节快照，在私有临时目录解压。显式传入本地微型 Qwen3Next 模型，仅 `MST_GDN_PATCH_ENABLE=1` 启用。单线程 CPU、FP32、Torch 2.8.0+cpu、Transformers 4.57.6 及原生函数身份检查与候选一致。禁止叠加，事件标识为 `kind=placebo`。退出时恢复原实例函数，禁用时不记录命中或回退。

```text
python -B -m unittest discover -s tests/switch_extras -p switch_gdn_placebo_cases.py -v
```

专项检查源文件变更、旧摘要、ZIP 篡改、异常恢复和关闭开关。固定 CPU 依赖可用时，还会对长度 5、63、64、65 逐字节比较原生、对照和候选的 logits 与两个线性注意力层的卷积、递归状态。测试不计时。缺少官方镜像，两项交付校验保留 `image_digest` 失败，`npu_candidate` 和 `deployment_permitted` 均为 `false`。这些记录只用于离线诊断。
