# 软件包安装与验收

## 发布状态

| 渠道 | 版本 | 状态 |
|---|---|---|
| [Bioconda](https://anaconda.org/bioconda/kaksturbo) | 1.1.0 | 已发布于官方 `linux-64` 主频道；频道元数据列出 Python 3.11、3.12、3.13 构建。本页完整数值验收使用 Python 3.11。 |
| [PyPI](https://pypi.org/project/kaksturbo/1.1.0rc10/) | 1.1.0rc10 | 已发布 Linux/Windows wheel 和源码包 |
| [GitHub 便携包](https://github.com/707728642li/KaKsTurbo/releases/tag/v1.1.0rc10) | Windows rc10 / Linux rc9-tutorial1 | 继续保留原发布候选包和校验文件 |

Bioconda 的 1.1.0 是 Linux x86-64 稳定版 Conda 包；PyPI 和便携包继续使用原有发布候选版本，不重标或覆盖。

## Bioconda 安装（Linux）

通过官方 conda-forge、Bioconda 频道及严格频道优先级创建独立环境。加入 MAFFT、PAL2NAL 和 GNU parallel 可在同一环境运行可选的原始序列教程：

```bash
conda create -n kaks-turbo --strict-channel-priority --override-channels \
  -c conda-forge -c bioconda \
  python=3.11 kaksturbo=1.1.0 mafft pal2nal parallel
conda activate kaks-turbo
kaksturbo --version
kaksturbo doctor --backend cpu
```

从包含教程脚本与示例文件的仓库检出目录运行完整演示时：

```bash
export KAKSTURBO_BIN="$(command -v kaksturbo)"
bash scripts/run_raw_cds_demo_linux.sh \
  --env "$CONDA_PREFIX" \
  --parallel "$CONDA_PREFIX/bin/parallel" \
  --output "$PWD/tutorial_demo_bioconda"
```

比对工具不包含在 KaKsTurbo 包本身；上述命令会从指定 Conda 频道在同一环境安装它们。CPU 计算不需要 CUDA。GPU 使用需要受支持的 NVIDIA 硬件和驱动；具体要求见[设备指南](DEVICES.md)。

## 官方频道验收

在 bioserver 的新 prefix 中安装了官方 `bioconda/linux-64` 主频道包 `kaksturbo 1.1.0`，build `py311hb7cf345_0`，SHA256 `529d4f3855dac3ceab7a835fe7b64369c70ef512f3469b910cc03b9698bef8ee`。下载归档的哈希与频道 repodata 一致。完整验收平台为 Linux x86-64、glibc 2.35、Python 3.11；Python 3.12/3.13 仅确认包在频道元数据中可用，未在本轮运行完整回归。

安装后的版本、CPU doctor、输入验证、三对计算（2 个有限值 + 1 个 NA）、resume、兼容导出及原始 CDS/PEP → MAFFT/PAL2NAL → 输入准备 → CPU 计算教程均通过。教程工具与 KaKsTurbo CLI 使用同一新 prefix，四个有向请求得到 3 个有限值和 1 个 NA。服务器无 GPU；显式 GPU doctor/run 请求均以诊断退出码 4 结束，未回退到 CPU。

1000 对回归得到 986 个有限值、14 个 NA、14000 个模型槽；49 对回归得到 49 个有限值、0 个 NA、686 个模型槽。两组的 9 种科学文件和质量计数都与已验收 Linux CPU 参考逐字节一致。该结果说明回归一致性，不代表所有模型都收敛或达到全局最优；既有投影梯度例外仍保留。

精简机器可读记录见 [`bioconda-public-qualification.json`](../packaging/bioconda-public-qualification.json)；英文版本和分发状态见[英文安装页](PACKAGE_INDEX.md)与[发布状态](RELEASE_STATUS_ZH.md)。大型结果、完整日志和输入哈希保存在服务器；本软件仓库不包含研究输入或原始计算结果。
