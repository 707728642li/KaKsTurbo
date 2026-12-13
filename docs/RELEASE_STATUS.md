# Release status

The public [GitHub pre-release](https://github.com/707728642li/KaKsTurbo/releases/tag/v1.1.0rc10) provides **Windows 1.1.0rc10** and **Linux 1.1.0rc9-tutorial1**, their corresponding source archives, a Windows extraction helper and SHA256SUMS. [PyPI 1.1.0rc10](https://pypi.org/project/kaksturbo/1.1.0rc10/) provides qualified Linux/Windows wheels and a source archive. [Bioconda PR #70404](https://github.com/bioconda/bioconda-recipes/pull/70404) was approved and merged on 2026-12-12; stable **1.1.0** is now present in the official `linux-64` main channel. Its Python 3.11 build passed a fresh public-channel install, tutorial and 1,000 + 49 pair CPU regression on bioserver. The portable downloads and PyPI wheels retain their original release-candidate versions.

## Bioconda public-channel qualification

A fresh Python 3.11 prefix on bioserver (Linux x86-64, glibc 2.35) installed the official `bioconda/linux-64` build `py311hb7cf345_0` (SHA256 `529d4f3855dac3ceab7a835fe7b64369c70ef512f3469b910cc03b9698bef8ee`). CLI/version, CPU doctor, validation, three-pair run, resume, compatible export, the full raw-CDS tutorial and explicit no-GPU diagnostics passed. The 1,000 + 49 request sets retained 14 + 0 NA; all nine scientific files and quality counts were byte-identical to the qualified Linux CPU references. Python 3.12/3.13 packages are listed in official repodata but were not included in this full regression. This confirms consistency, not global convergence; the four previously recorded hard-panel projected-gradient cases remain limitations. [Full qualification scope](PACKAGE_INDEX.md) · [Compact machine-readable summary](../packaging/bioconda-public-qualification.json).

## Qualification retained

Windows rc10 covers spaces/Chinese characters, 389-character input paths, 374-character output directories, 519-character result files, direct EXE launch from a 199-character installation and PowerShell 5.1 launch from a 334-character installation. LongPathsEnabled remained zero. CPU/GPU/reproduction, metadata, gzip, compatible export and actual interrupted recovery were checked; 58 interface tests passed. Nine standard scientific files were byte-identical to the corresponding rc9 backend/mode.

Linux retains its glibc 2.17 ABI target, native Ubuntu 22.04 CPU and Ubuntu 22.04 GPU-container qualification, including 1,000-pair and 49-pair backend-specific regressions. Four hard-panel model fits remain above the strict projected-gradient threshold. The raw-CDS tutorial passed the full alignment-to-fitting workflow on four synthetic requests: three finite estimates and one NA. [Platform details](LINUX_COMPATIBILITY.md) · [Tutorial qualification](RAW_CDS_VALIDATION.md)

These checks qualify installation and compatibility; they are not new performance measurements or global-convergence claims.

## Public documentation update

The repository homepage now includes the explicitly authorized workflow and performance figures, traceable aggregate timing tables, methods documentation, mode selection and a real synthetic-result preview. Original figure bytes, historical measurements and scientific source are preserved. Current `docs2` portable archives include the updated documentation, figures, aggregate data and synthetic preview. Their executables, runtime code, helper scripts and scientific settings are byte-identical to the original portable archives. All previously published assets, including the original and docs1 portable archives, and the release tag are preserved. The versioned source archives remain their original snapshots; current documentation also lives on `main`.

Use `SHA256SUMS-docs2.txt` for the new archives, and retain the original `SHA256SUMS.txt` for the original downloads. The docs1 archives retain their own checksum and qualification files. Each new archive includes `DOCUMENTATION_UPDATE.json` and a complete `FILES.sha256.json`; historical qualification records remain unchanged. New extraction, local-link and actual small CPU workflow checks are reported separately in `KaKsTurbo-docs2-QUALIFICATION.json` on the Release. These checks rerun no performance benchmark or GPU fit.

The repository includes no private research sequences, manuscript documents or large benchmark intermediates. Only the two requested scientific figures and their aggregate performance evidence have been added to the public software presentation.
