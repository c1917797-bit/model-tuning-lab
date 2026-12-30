# 双端 MTP 与视觉布局的独立复核

[两套 27B 权重接入](SWITCH_ASCEND_ONBOARD.md)得到 `review_inputs` 后，可以给同一份私有工单附上四份实现依据。配置推导、权重实物和实现参考来自三条路径。任何一处不一致都先查明原因，不能按总数相同放行。

## 从实现得到参数表

1. [导出程序](../scripts/switch_ascend_aux_source.py)核查 0.30.0 镜像清单和九份实现文件。只使用对应镜像中的 CPU 版 PyTorch 2.10.0、Transformers 5.14.1 和 Qwen3.5 模块。拒绝替换来源、动态模型代码、量化、专用草稿嵌入及未知布局。不同版本须先核对定义及加载器，再做独立适配。
2. 按两端各自的配置在 `meta` 上构造 `Qwen3_5VisionModel` 和完整注意力的 `Qwen3_5DecoderLayer`。文本第零层是线性注意力，不能直接拿来代替 MTP。按 vLLM 的语法树检查草稿层类型、共享嵌入加载规则、无偏置的双宽输入投影和三个归一化向量。MTP 的 11 项来自解码层，4 项按这份声明构造。投影按分片前的存储形状核对。
3. 按名称去除已验证的分支前缀后逐项对齐形状和 BF16 存储类型。[审核程序](../scripts/switch_ascend_aux_review.py)比较完整字典的规范摘要。清单还绑定对应权重身份和配置原始字节。相同布局不允许交换两端回执。

## 离线复现

使用已核实的只读解包目录和独立私有输出目录。下面从仓库根目录运行，变量指向无链接的绝对路径。`PRIVATE` 下的版本清单、策略和可选筛选路径沿用[接入说明](SWITCH_ASCEND_ONBOARD.md)。此命令读两套权重各一次。除参考表外也执行原先的分词和离线筛选。缺少评测文件时省去两个 `--screen-paths` 参数项。

~~~sh
umask 077
BASE="$ROOTFS/usr/local/python3.12.16"
export LD_LIBRARY_PATH="$BASE/lib"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES="" ASCEND_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
"$BASE/bin/python3.12" -I -S -B - "$OLD" "$NEW" --rootfs "$ROOTFS" \
  --source-listing "$PRIVATE/old.raw.json" --target-listing "$PRIVATE/new.raw.json" \
  --policy "$PRIVATE/policy.json" --screen-paths "$PRIVATE/screen-paths.json" \
  --out "$PRIVATE/unpriced-with-references.json" <<'PY'
from pathlib import Path
import ctypes, sys
root = Path(sys.argv[sys.argv.index("--rootfs") + 1]).resolve(strict=True)
base = root / "usr/local/python3.12.16"
assert Path(sys.prefix).resolve() == base
sys.modules["torch_npu"] = sys.modules["vllm"] = sys.modules["vllm_ascend"] = None
sys.path.extend([str(Path("scripts").resolve()), str(base / "lib/python3.12/site-packages")])
lib = (root / "usr/lib/aarch64-linux-gnu/libbz2.so.1.0").resolve(strict=True)
assert lib.is_relative_to(root)
bz = ctypes.CDLL(str(lib))
from switch_ascend_onboard import main
raise SystemExit(main())
PY
~~~

原镜像以外的系统可能缺少匹配的 bzip2 动态库。上例单独加载镜像内的库，避免改动宿主环境。已完成双端扫描时可在相同环境复用已固定的原工单与两份完整清单，省去再次读取权重。不能用旧缓存代替正式派发前的全量核查。

~~~python
import switch_ascend_aux_review as review
from switch_trial import digest

# draft 为原始未审工单，manifests 以 source 和 target 为键。
updated = review.attach(source, target, rootfs=root, draft=draft, manifests=manifests)
ref = updated["auxiliary_reference"]
assert digest(ref["packet"]) == ref["packet_sha256"]
assert updated["pending"] == draft["pending"] and not updated["catalog"]["reviewed"]
~~~

只需单独审核包时改用同参数的 `review.prepare`。独立复核方确认源码、完整四表及适用边界后，在可信渠道交付原始 JSON 字节及其独立固定的 SHA-256。JSON 只有四个字段。

| 字段 | 约束 |
|---|---|
| `schema` | `switch-ascend-aux-decision/v1` |
| `reviewer_sha256` | 复核方的独立身份记录摘要 |
| `packet_sha256` | 上述审核包的规范摘要 |
| `decisions` | `source`、`target` 均显式给出 `mtp` 和 `vision` 的决定，四项均为 `approve` 才能绑定 |

~~~python
catalog = review.bind(source, target, rootfs=root, draft=updated,
                      manifests=ref["manifests"], packet=ref["packet"],
                      review=original_bytes, expected_review_sha256=external_pin)
assert not catalog["reviewed"]
~~~

摘要用于识别原件。审核人的身份与授权仍须从独立渠道确认。不能由程序自行编造决定或用同一文件现算的摘要冒充外部批准。返回值仅补齐 `auxiliary_layouts`。后续仍要复核目录、目标参考、旧端对照、容量、计价、调度及运行许可。回退时舍弃附件和依赖它的审批，原始工单与原件保留。

## 固定版本的无卡结果

对接入说明中的 Qwen3.6-27B 和 Qwen3.8-27B 两份已扫描清单分别执行 `prepare` 与 `attach`，导出摘要均为 `2ebdd0137a93067ff9e9338adb7c57720c805535506e5c4164f768e7c0752087`。下表为包含类型的布局摘要，与[仅含形状的推导值](SWITCH_AUXILIARY.md)口径不同。

| 分支 | 旧端匹配 | 新端匹配 | 每端布局 SHA-256 |
|---|---:|---:|---|
| 视觉 | 333/333 | 333/333 | `c42868a5fb2b792ab4e7bc19165165537d65bb49d52e84cf9b10648c95fc21eb` |
| MTP | 15/15 | 15/15 | `e791c57674f6fe54fbfd4bc7840ca2593f68723a05d37f4cf895b5fba7f06422` |

结果仍为 `need_independent_review`。没有导入 vLLM、执行模型前向或启动设备。未验证 vLLM 实际加载、逐 Rank 数值、MTP 接受率、视觉推理、精度或吞吐。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_aux_review_cases.py' -v
~~~
