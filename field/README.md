# A5 部署与验证工具

直接启动服务时，请在本地浏览器打开[速查页](../docs/DeepInfer-A5-Quickstart.html)。页面会按单机、P 端或 D 端生成 Docker 命令。需要自动检查设备、管理进程或收集验收记录时，可选用本目录的工具。下列文档中的相对路径均从 `field/` 开始。

- [单机管理](CTL.md) · [双机 1P1D 部署](PAIR.md) · [单机 P/D 传输预检](README-test-pd.md) · [双机验收记录](COLLECT.md)
- [性能与精度复现](REPRODUCE.md) · [GSM8K 与 GPQA](a5bench/README.md) · [双机测试套件](a5bench/SUITE.md)
- [镜像归档和校验值](../docs/a5-image.md) · [可选 JIT 增量包说明](JIT.md)

源码不含 JIT 增量包、模型、题库或运行记录。配置文件含共享密钥，请保存在受控目录。

从仓库根目录运行客户端单元测试，无需 NPU 或真实数据集。

```bash
python -m unittest discover -s field/a5bench -p 'test_*.py' -q
```
