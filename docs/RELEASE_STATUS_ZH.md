# 发布状态

[GitHub 预发布](https://github.com/707728642li/KaKsTurbo/releases/tag/v1.1.0rc10)继续提供 Windows 1.1.0rc10、Linux 1.1.0rc9-tutorial1、对应源码、Windows 解压助手和原有校验和。[PyPI 1.1.0rc10](https://pypi.org/project/kaksturbo/1.1.0rc10/)继续提供已验收的 Linux/Windows wheel 和源码包。Bioconda PR #70404 已获批准并于 2026-12-12 合并；稳定版 1.1.0 已发布在官方 `linux-64` 主频道。便携包与 PyPI 的原版本未被覆盖。

## Bioconda 验收

在 bioserver 新建的 Python 3.11 环境中，从官方频道安装了 `kaksturbo 1.1.0`，并在同一 prefix 安装 MAFFT、PAL2NAL 与 GNU parallel。CPU doctor、验证、三对示例、恢复、兼容导出、完整原始 CDS/PEP 教程、1000+49 对回归均通过。回归文件和质量计数与已验收 Linux CPU 参考逐字节一致。Python 3.12/3.13 构建可在频道元数据中见到，但本轮完整回归只覆盖 Python 3.11。bioserver 没有 GPU；显式 GPU 请求显示不可用诊断，不会静默改用 CPU。

回归一致不表示全局收敛；4 个既有难例的投影梯度限制继续记录。安装命令、平台边界和 SHA256 见[软件包安装与验收](PACKAGE_INDEX_ZH.md)。

## 原有发布保留

既有 GitHub/PyPI 文件、release tag、科学引擎和论文均保持不变。本次同步只更新软件安装与发布文档及精简的机器可读验收摘要；不上传研究输入或原始结果。
