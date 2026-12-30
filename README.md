# DeepInfer Online · Ascend A5

基于 [DeepSeek DeepInfer](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e) 的社区在线推理版本，面向 Atlas 850E、昇腾 950DT 和 DeepSeek-V4.1-Flash-1017。保留离线引擎，增加 HTTP / SSE 服务、请求调度、前缀缓存和 P/D 分离。推理使用 DeepInfer 原生引擎。

**[部署和压测速查页](docs/DeepInfer-A5-Quickstart.html)** · [接口文档](docs/online-api.md) · [架构与特性](field/FEATURES.md) · [GSM8K / GPQA 测试](field/a5bench/README.md)

| 场景 | 入口 | 验证范围 |
| --- | --- | --- |
| 单机 8 卡混部、纯预填充 | [A5 源码构建](docs/a5-9572.zh-CN.md) · [性能复现](field/REPRODUCE.md) | 已做单机 9572 验证 |
| 双机 1P1D，每端 8 卡 | [P/D 部署](field/PAIR.md) · [验收](field/COLLECT.md) · [压测](field/a5bench/SUITE.md) | 已做单机链路和角色检查，跨机 HCCL 与端到端性能待实机验证 |

## 获取源码

```bash
gh repo clone colinWu999/deepinfer-online-a5 DeepInfer
cd DeepInfer
```

有镜像时，直接用浏览器打开本地的 `docs/DeepInfer-A5-Quickstart.html`，按页面给出的 Docker 命令创建容器并启动模型。双机共用一份私密配置。权重、题库、编译缓存和镜像文件需另备。[已有镜像的下载与还原说明](docs/a5-image.md)仍适用于原有 Release。

从源码编译原生引擎时，按[构建指南](docs/online-deploy.md)准备依赖。仓库固定了 6 个上游子模块版本。需要全部依赖时，在根目录执行 `git submodule update --init --recursive`。直接下载 GitHub 的 ZIP 时，可用 [fetch_vendor.py](deploy/online/fetch_vendor.py) 获取对应版本。

## 在普通电脑上验证接口

在 Python 3.12 或 3.13 虚拟环境中执行以下命令。测试后端只返回预设文本，可验证 HTTP、流式响应和队列，无需权重或 NPU。

```bash
python -m pip install -r serving/requirements.txt
python -m serving.doctor --backend fixture --dp 1 --ep 1
python -m serving --backend fixture --dp 1 --ep 1
```

另开终端，在同一环境和目录下运行 `python -m serving.verify --allow-fixture`。更多用法见[在线服务指南](ONLINE.zh-CN.md)。

## 源码入口

- [serving](serving) 包含服务、网关、调度、KV 传输和 [P/D 启动入口](serving/pair.py)。
- [deepinfer](deepinfer) 和 [csrc](csrc) 包含模型执行、Host Engram、异步调度及 C++ 扩展。
- [deploy/a5](deploy/a5) 和 [deploy/online](deploy/online) 包含构建、预检及启动代码。[release](deploy/a5/release) 保存本版的容器入口与打包源码。
- [field](field) 提供独立压测客户端、双机验收工具和可选的宿主机管理脚本。

[原始项目说明](README.deepinfer.md) · [Apache-2.0](LICENSE) · [分词器及模板来源与许可](serving/vendor/README.md)
