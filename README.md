# DeepInfer Online 0.2.0 · 昇腾 A5 850E

[下载离线镜像 v0.2.0-a5](https://github.com/colinWu999/deepinfer-online-a5/releases/tag/v0.2.0-a5) · [查看合并工具](./restore.py)

本仓库用于保管 850E 八卡现场版 Docker 镜像。镜像由 26 个分片组成，存放在 Release 附件中。下载源码 ZIP 只能取得本说明和还原工具。镜像不含模型权重，现场部署时需另行挂载权重。

| 项目 | 内容 |
| --- | --- |
| 目标环境 | Linux arm64，昇腾 950DT，850E 单机 8 卡 |
| 导入后的标签 | `deepinfer-online:0.2.0-a5` |
| 完整文件 | `deepinfer-online-0.2.0-a5-linux-arm64.tar` |
| 文件大小 | 6,797,967,360 字节，保存分片和完整包建议预留 15 GB 空间，Docker 存储另计 |
| SHA-256 | `96f5bf96999b5b4b86960ff5fa02e507a1f2a89af5fb23b2ae8617b93b476050` |

## 在联网电脑下载

使用有权访问私有仓库的 GitHub 账号，准备 GitHub CLI 和 Python 3.8 或更高版本。已登录时可跳过第一行。Windows 可将 `python3` 换成 `python`。

```bash
gh auth login
gh repo clone colinWu999/deepinfer-online-a5
cd deepinfer-online-a5
python3 restore.py --download --dir images
```

工具会核对分片清单、逐片验证 SHA-256、合并后验证整包，并生成同名的 `.tar.sha256` 文件。中断后再次执行最后一行即可复用已通过校验的分片。网络不稳定时可以增加参数 `--jobs 1`。如果目标目录已有不同内容的同名 tar，工具会停止，请另选目录保存。

## 已通过浏览器下载分片

将 Release 的 `SHA256SUMS.parts` 和从 `.part001` 到 `.part026` 的全部文件放在 `images` 目录。下载仓库中的 `restore.py` 放在该目录外，运行以下命令。这种方式不需要联网或安装 GitHub CLI。

```bash
python3 restore.py --dir images
```

## 在现场导入

只需将生成的 `.tar` 和 `.tar.sha256` 一起带到现场。文件系统需能保存超过 4 GiB 的单个文件。请先确认同名镜像标签可以更新，再在目标主机的文件所在目录执行以下命令。

```bash
set -e
sha256sum -c deepinfer-online-0.2.0-a5-linux-arm64.tar.sha256
docker load -i deepinfer-online-0.2.0-a5-linux-arm64.tar
docker image inspect deepinfer-online:0.2.0-a5 --format '{{.Os}}/{{.Architecture}} {{.Id}}'
```

应看到 `linux/arm64` 和镜像 ID。此步骤只导入并检查镜像，不启动推理服务。双机部署请使用配套交付资料中的 `field/PAIR.md`。本次已在单机验证，跨机 1P1D 仍需现场验收。
