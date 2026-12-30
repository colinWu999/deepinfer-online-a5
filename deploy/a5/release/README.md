# A5 v0.2.0 容器入口源码

`entry.sh`、`cores.py` 和 `build32.sh` 对应已发布镜像内的 `/opt/di-release/`。它们依赖容器内的 `/di` 运行环境。部署已有镜像时请使用[速查页](../../../docs/DeepInfer-A5-Quickstart.html)。

`build.py` 与 `assemble.py` 保留了本版打包流程。打包需要既有的基础层、基础配置、原始源码归档、A5 上编译的扩展和 JIT 缓存。脚本会校验固定输入的摘要，无法只用 GitHub 自动生成的 ZIP 复原历史镜像。

原始构建输入 `DeepInfer-A5-source.zip` 的 SHA-256 为 `009e2dd5c826df3e9ef963b48ac97a440a08fd3ef270e320882e1efc7e1cc825`。其 552 个文件保存在[源码导入提交](https://github.com/colinWu999/deepinfer-online-a5/tree/525dbe5f57245e2ff3ea69738be1ed14052c07db)，其中 6 个外部依赖的 Git 引用由上游清单另行恢复。
