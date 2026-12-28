# q38_weave 0.2.0 正式交付

**运行只需 [0.2.0 wheel](plugin/wheels/q38_weave-0.2.0-py3-none-any.whl)**。在已安装 vLLM 和 vLLM-Ascend 0.30.0 的服务环境中安装这个 wheel，保留原生插件名单并追加 `q38_weave`。32K 与 64K 共用该包。请先核对下列适用条件。

[安装与回退](../../../plugin/q38_weave/INSTALL_020.md) · [冻结源码](plugin/src/q38_weave/) · [交付报告与数值证据](../../../reports/Q38_WEAVE_020_RELEASE.md) · [复现参数](../../../reports/Q38_WEAVE_VALIDATION.md#reproduce-020)

[下载完整交付包](q38_weave-0.2.0.zip) · [校验清单](SHA256SUMS)

**离线复核**　先核对 ZIP 的 SHA-256。解压至独立目录，在解压根目录执行以下命令。第一条检查每个文件，第二条复核七个模块、原包、汇总精度及数值证据，第三条列出三轮结果。无需安装推理框架。原始张量和逐请求答卷仍保留在 yyp。

```bash
sha256sum -c SHA256SUMS
python -B tools/verify370.py
python -B tools/verify348.py
```

预期 `delivery_pass=true`、`free_token_lossless=false`。32K 的旧深度检查在两边都记录了相同的 136 次换块，详见报告。ZIP SHA-256 为 `10bf094378c8b53c29388e2131e3b90e9786e5719f6b8e49210e583b52ff8687`。

**重新生成归档**　使用完整仓库和 Python 3.11 或以上，在独立的干净检出中选择[报告提交](https://github.com/c1917797-bit/model-tuning-lab/commit/2e2273d15a94d2887b2842166aafd7327376b544)，从仓库根执行 `python -B projects/qwen36-paper-portfolio/tools/tokenweave_20261218/package341.py /path/to/new.zip`。输出路径必须未被占用。该命令保留实测 wheel，并使用 Git 中的原始模块做交叉核对。

## 适用条件及结果

基于 Qwen3.8-27B BF16，原生 MTP1、APC、FULL_DECODE_ONLY，四张 910B4，TP4。插件检查逻辑秩 0–3 对应物理卡 2–5。BS32 为同时放行 32 条 HTTP 主测请求，每条固定生成 512 个 token。两档独立冷启动。

| 输入 | `--max-model-len` | 三轮配对吞吐增益中位数 | 三项任务中最大相对精度损失 | 同序原生重算全等 | 自由调度全等 |
|---|---:|---:|---:|---:|---:|
| 32,768 | 33,280 | +11.57% | 0.26339% | 49,152 / 49,152 tokens | 71 / 96 请求 |
| 65,536 | 66,048 | +15.50% | 0% | 49,152 / 49,152 tokens | 14 / 96 请求 |

同序独立重算与四秩状态检查分别验证。观测范围内未发现额外数值误差，仍有自由调度及逐题差异。MMLU 原首行判分覆盖约 9.2%，另附覆盖约 94.9% 的扩展复核，原判保留。换环境、卡映射或前缀共享率后需单独评估。

## 版本身份

- 标签 `q38-weave-v0.2.0`。本目录的 [plugin](plugin/) 只含冻结的 [构建元数据](plugin/pyproject.toml)、七个 Python 模块及一份原始 wheel。
- [历史源码](https://github.com/c1917797-bit/model-tuning-lab/tree/c4a9f52102facc1d0fc91fe451677f281dfe23d6/projects/qwen36-paper-portfolio/plugin/q38_weave/src/q38_weave)与这里的 `plugin/src/q38_weave` 和实测包中七个模块逐字节相同。需要自行构建时在 `plugin` 下执行 `python -m pip wheel --no-deps .`。重建文件的摘要可能改变，正式结果绑定于下面的原包。
- wheel SHA-256 为 `044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f`。
