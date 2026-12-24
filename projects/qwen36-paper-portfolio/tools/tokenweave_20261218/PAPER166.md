# q38_weave 交付包复核

[插件源码与两个 wheel](../../plugin/q38_weave/) · [验收进度](PAPER164.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-plugin-distribution.yaml)

2026-12-24，基于 Git 提交 `a0e3c8c54f2cfd0e7cc44a23305beae39471fd4b` 的已有源码独立重建两个部署。将字节摘要与 yyp 实际安装包比对。原机的每组五个 Python 文件均逐一匹配该档历史计时和近期精度任务的安装副本。没有迁出任何原机私有输入、张量、权重或服务日志。

| 构建 | 对应原机计时 | 大小 | wheel SHA-256 |
| --- | --- | ---: | --- |
| 32K | [S26](PAPER26.md) | 63,269 B | `116e451275a13d428d432ca9e2c525fcfaf3251c969cc64efb4655f58d0c89e1` |
| 64K | [S53](PAPER53.md) | 81,713 B | `6cd56206429ec025efa5e0bdcf72b7a0f867e283ed11c15d8e6a015ac1874cd9` |

两组共享 tw_lean.py、tw_stream.py 和 tw_capture.py。tw_live.py 与 vtc22.py 有差异。64K 版保留打包在入口中的常驻权重逻辑。原生组无需安装插件。两个版本均通过隔离目录离线安装与入口元数据检查，未通过此次归档重新启动推理服务。旧单轮不能充作三轮正式计时。

## 从已归档的插件源码验证 wheel

在仓库的 `projects/qwen36-paper-portfolio/tools/tokenweave_20261218/` 中执行。只使用标准库和 pip。在两个独立临时目录内安装，不需要访问模型或网络。

```bash
python -B - <<'PY'
from pathlib import Path
import tempfile,hashlib,zipfile,sys,subprocess,importlib.metadata
import wheel150 as w
root=Path('../../plugin/q38_weave')
for k,h in [(32,'116e451275a13d428d432ca9e2c525fcfaf3251c969cc64efb4655f58d0c89e1'),(64,'6cd56206429ec025efa5e0bdcf72b7a0f867e283ed11c15d8e6a015ac1874cd9')]:
 wheel=root/'wheels'/f'q38_weave-0.1-{k}-py3-none-any.whl'
 site=root/f'site{k}'
 files={p.relative_to(site).as_posix():p.read_bytes() for p in site.rglob('*') if p.is_file()}
 assert hashlib.sha256(wheel.read_bytes()).hexdigest()==h and wheel.read_bytes()==w.wheel(files,k)
 with tempfile.TemporaryDirectory() as out:
  subprocess.run([sys.executable,'-B','-m','pip','--disable-pip-version-check','--no-cache-dir','install','--no-index','--no-deps','--no-compile','--target',out,str(wheel)],check=True)
  for n,b in files.items():
   assert (Path(out)/n).read_bytes()==b
  for d in (str(site),out):
   pkg,=importlib.metadata.distributions(path=[d])
   ep,=pkg.entry_points
   assert (ep.group,ep.name,ep.value)==('vllm.general_plugins','q38_weave','tw_live:register')
  print(k,h,len(files),'installed entry matched')
PY
```

## 从归档前的生成器重建并验证

在同一目录使用装有 CPU 版 torch 的开发环境。原仓库测试辅助类在临时目录里生成部署源码，下面只读取正式源码文件，不使用模拟的测试结果。若没有 torch，原生成器导入阶段会失败。

```bash
python -B - <<'PY'
import test_port58 as a,test_long26 as b,oracle38 as m,wheel150 as w,hashlib
c=a.TestPort58
x=b.Deployment()
try:
 c.setUpClass()
 x.setUp()
 for k,files in [(32,{n:(c.parent/n).read_bytes() for n in w.MODULES}),(64,m.render(x.target))]:
  p={n:files[n] for n in w.MODULES}
  p.update({w.INFO+'METADATA':w.META,w.INFO+'entry_points.txt':w.HOOK})
  blob=w.wheel(p,k)
  assert blob==(w.Path('../../plugin/q38_weave/wheels')/f'q38_weave-0.1-{k}-py3-none-any.whl').read_bytes()
  print(k,hashlib.sha256(blob).hexdigest())
finally:
 x.doCleanups()
 c.doClassCleanups()
PY
```
