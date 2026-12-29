# 模型切换的可选 CPU 验证

在仓库根目录先运行 `python -B scripts/verify_main.py`。默认套件仅需
PyYAML 及仓库原有工具，覆盖模型配置解析、设备映射、路由和服务协议等检查。
改动模型切换决策或投影逻辑时，另在有 SciPy 和 CPU PyTorch 的环境中运行下列套件。

```sh
python -m pip install -e ".[switch,host-test]"
python -B -m unittest discover -s tests/switch_extras -p 'switch_*.py' -v
```

仅运行一组时，将模式改为 `switch_decisions.py`（精确覆盖、调优、回放、反馈）
或 `switch_projection_cpu.py`（权重切片、交替测量、BF16 位一致性）。
缺少依赖会报错。目录不设 `__init__.py`，文件不使用默认的 `test_*.py` 名称，
使轻量套件与可选套件分开执行。所有测试均在 CPU 上运行，不能用作真机验收证据。
