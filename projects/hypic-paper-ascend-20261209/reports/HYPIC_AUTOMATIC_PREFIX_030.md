# 自动多前缀 HYPIC 插件在 Ascend 0.30 的工程复验

[同一 wheel 的 127 题与 8 条长答复核](HYPIC_AUTOMATIC_QUALITY_030.md) 已完成。总体分数通过，命中的长回答仍有差异。

**三轮平均输出吞吐提升 38.06%，完整长序列逐 token 一致性未通过。** 本轮验证了两个不同的问题。固定的一份公共前缀支持性能计量，变长、多文档、淘汰与混合批另作功能验证。尚无任意流量提速或通用无损的证据。

[安装与服务命令](../HYPIC_AUTO_QUICKSTART.md) · [仅插件源码](../monkeypatch/hypic-prefix/) · [验收工具](../validation/) · [旧版与参考的对照](HYPIC_SHARED_PREFIX_030.md)

## 试验对象与对照

- 2026-12-18，yyp 的物理 NPU 2–5，逻辑 0–3，TP4。Qwen3.8-27B BF16，vLLM 0.30.0+empty，vLLM-Ascend 0.30.0，FP32 递推状态，FULL_DECODE_ONLY，异步与分块预填充开启。两组均关闭原生自动前缀缓存和 MTP。最大长度及每批 token 预算 40960，最大序列数 32。实际请求并发上限为 16。
- A 使用同一服务栈上当天已有的干净原生固定输出组。B 从 [426d7fca](https://github.com/c1917797-bit/model-tuning-lab/commit/426d7fca6468e2a47710f32c15a69c181c7e7863) 对应源码构建独立 wheel，通过 `vllm.general_plugins` 注册，启动时新增 `--enable-hypic`。没有重打包或改写宿主。B 的隔离安装目录、插件白名单追加项、事件目录与追踪开关用于加载和验收。以实际 argv、基础环境摘要、模型与客户端复核，端口动态分配。两次服务脚本不同。A 先于 B 测试，三轮按轮次配对，不消除服务时段漂移。
- 输入 32768 token，首 16384 token 同位置共享。每组同一服务三轮，每轮先并发预热两条，各输出 1，随后屏障放行 16、16、8。正式请求每条强制输出 1024，忽略 EOS。每臂每轮计量 40960 个输出 token，共 122880。预热、服务初始化和编图均未计入。首次建缓存也在预热阶段，适用于热文档。
- 吞吐为实收输出数除以首次正式放行至最后完成的墙钟。TTFT 用各波放行到首 token，TPOT 用首 token 至完成的时间除以 1023，E2E 从各波放行到完成。每轮为 40 个请求的平均延迟。相对变化按 B/A − 1 计算，均值行先平均每个指标再求相对变化。吞吐上升、延迟下降为改进。

## 配对实测

| 轮次 | 输出 tok/s | TTFT 秒 | TPOT 毫秒 | 请求 E2E 秒 | 批墙钟秒 |
|---|---:|---:|---:|---:|---:|
| 1 | 118.77 → 163.94 (+38.04%) | 41.224 → 22.817 (-44.65%) | 78.597 → 63.238 (-19.54%) | 121.628 → 87.510 (-28.05%) | 344.87 → 249.84 (-27.56%) |
| 2 | 118.97 → 164.08 (+37.92%) | 41.173 → 22.875 (-44.44%) | 78.426 → 63.102 (-19.54%) | 121.403 → 87.428 (-27.99%) | 344.28 → 249.63 (-27.49%) |
| 3 | 118.69 → 164.08 (+38.24%) | 41.141 → 22.886 (-44.37%) | 78.780 → 63.097 (-19.91%) | 121.732 → 87.434 (-28.18%) | 345.10 → 249.64 (-27.66%) |
| **均值** | 118.81 → 164.04 (+38.06%) | 41.179 → 22.859 (-44.49%) | 78.601 → 63.146 (-19.66%) | 121.588 → 87.457 (-28.07%) | 344.75 → 249.70 (-27.57%) |

[参考报告](https://gitee.com/xj_zhang2024/hypic_vllm_ascend/blob/0a6fa34242870346e90e6064a99698cdc2a7d928/docs/HYPIC_DEPLOYMENT_SUMMARY.md)的吞吐提升为 35.9%。本轮高 2.16 个百分点，按绝对差不超过 2 个百分点的双向口径落在上界之外。这个实现超过对方的相对涨幅，不能据此认定完全同条件复现。旧版 0.1.0.dev2 在本机同类固定输出下 +36.27%。0.23 的历史 38.04% 属于另一协议。以上数字均不能外推至原生 MTP1、APC 打开、32K/512、BS32。

## 请求和设备证据

1. **性能组**中 126 条含预热，首次一条建档，另一条走原生，余下 124 条命中。每轮正式请求命中 40/40。按 HTTP response ID、调度请求和四秩日志逐条关联。每秩首次读回检查 128 个对象，恢复 16 层注意力的 K/V 及 48 层递推和卷积历史。使用宿主 `reshape_and_cache`，启用时无须指定文档、前缀摘要或物理卡号。
2. **长输出**中 120/120 首 token 相同，完整相同分轮为 13、16、16，共 45/120。75 条不同，首差最早位于第 18 个生成 token，中位在第 352 个。A 自身的轮次组合 1–2、1–3、2–3 分别 13、15、18 条完全相同，B 为 22、19、20。17 个请求索引三次配对均有差异，但没有一个满足 A 内三次相同、B 内三次相同、A 与 B 不同。自由调度本身存在波动。无法把差异全部归因于插件，也无法由此排除插件影响。原门槛保持，优先使用同调度原生逐项对照。
3. **多前缀功能组**单独启动原生与插件。各 36 次，含 1 次预热、22 道改写只答选项、1 道 60 token 短输入、12 道必须从公共片段读取答案的检索题。35 条计分请求 ID 序列和结束原因全部一致。原生与插件均为 11/22、1/1、12/12，各组损失 0 个百分点，相对损失 0%。短题及检索是功能检查。单选经过改写，不能并入原始题集。
4. 四秩各确认 5 次建档、30 次命中、3 次替换。4 个不同公共前缀长 2048、4096、8192、16384，累计少预填充 405504 个 token。22 条选择题和 8 条检索命中，包括一批两个不同文档。另有 1 条直接走原生。设备端仅首次使用每个有效代际时读回，命中代际为 1、2、5。未读取过的代际 3、4 发生了淘汰。

## 复核方法

在 yyp 授权环境执行下列只读命令。验证工具须与仓库同版本。输入、HTTP 原始流、全部逐秩事件和失败目录均留在原机。启动脚本对该机的原生入口、时限、设备做专门的资源检查。它们不进入 wheel，迁移需新建作业清单和资源授权。

```bash
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
R=$(dirname "$D")
V=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation
W="$D/auto/u01/wheels/hypic_prefix-0.2.0.dev1-py3-none-any.whl"
A="$R/prefix38-A-fixed01.mnrstxpQ"
B="$R/hauto-B-perf02.B3VM0HdI"
(cd "$A" && sha256sum --quiet -c "$D/prefix38/$(basename "$A").evidence")
(cd "$B" && sha256sum --quiet -c "$D/auto/$(basename "$B").evidence")
python3 -B "$V/audit_hypic_auto_perf.py" "$A" "$B" "$D/auto/manifest.json" "$W"
python3 -B "$V/audit_hypic_auto_repeat.py" "$A/waves" "$B/waves" "$D/auto/manifest.json"
python3 -B "$V/audit_hypic_multi_probe.py" "$R/hauto-A-probe02.RgG1G7ev" "$R/hauto-B-probe02.iMUKOF6B" "$W"
```

要重新测试，在空环境装匹配原生版本，按[启动命令](../HYPIC_AUTO_QUICKSTART.md)先跑 A 去掉最后的开关，B 才加载 wheel。已安装且白名单受控时 A 排除插件，B 加入插件。若已有满足条件的 A，先核对清单和启动环境，复用该组。A、B 在互斥资源上先后执行，测试前先核对清单摘要、客户端与对应依赖。固定输出客户端使用标准 Python，另一个探针使用装有 tokenizers 的模型环境，每次输出目录必须新建。

```bash
URL=http://127.0.0.1:8000
python3 -B "$V/fixed_prefix_waves.py" --url "$URL" --model qwen38-27b \
  --manifest "$D/auto/manifest.json" --output "$FRESH/waves" --rounds 3
# 另起空缓存服务，FRESH 切换到空目录
python3 -B "$V/hypic_multi_probe.py" run --url "$URL" --model qwen38-27b \
  --manifest "$D/auto/manifest.json" --data "$D/auto/data.json" --ensemble "$D/auto/127.json" \
  --tokenizer "$MODEL/tokenizer.json" --output "$FRESH/probe"
```

| 证据 | SHA-256 |
|---|---|
| 安装 wheel | `8d9631017829be91d6e9f07a1c4b5301cfec56786a0bb743eab0a27e35032c93` |
| 固定输出输入文件 | `bc570005943d291dabdbe72e78026924c903130aa44bf54669c21955c7ee2f7d` |
| 固定输出客户端 | `bb93c13d641960eb70f8abee1f29e2054915c2d9cb973b3b0293a036b8f0c2c8` |
| 原生完整文件清单 | `05c1f16b523860e6e311b5ec1e40549fa0f111ac73df90b2e50b2bffa34e4df7` |
| 新版 B 完整文件清单 | `318c4eec2c9b6fc276f48bc1057ecef83814aa79dac07910aa3318e1e5cd2bfc` |
| auto/perf02.json | `136b3e2af5f9ccdaa8f1a90f8da5bb3d77a73d16449963b9926b24f5e30c6374` |
| auto/repeat02.json | `7b0306e0554c6d50999904ef5c0d6f3d30570f8e3bae1a35cfd33e4e00c3f085` |
| auto/probe-perf01.json | `ab64c71806a3c74d6e96a346d001fc373258cb057f34b0539dc9a56959ed0695` |

执行回执为 `06a7`、`06ad`、`06c6`，前缀 `exec-000000000000`。保留 `hauto-A-probe01.1KoGxNEN` 的客户端 sys 导入失败和 `hauto-B-perf01.886gK9HS` 缺失 prefix_waves.py 的失败。后者未发送请求，补齐同摘要依赖后仅重测 B。离线已通过 4 项 CLI、19 项调度、13 项 worker、10 项多前缀及 4 项原题评测审计测试。
