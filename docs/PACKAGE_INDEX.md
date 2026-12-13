# Package-index installation

## Availability

| Channel | Version | Status |
|---|---|---|
| [Bioconda](https://anaconda.org/bioconda/kaksturbo) | 1.1.0 | Published on the official `linux-64` main channel; Python 3.11, 3.12 and 3.13 builds are listed. Python 3.11 was fully qualified below. |
| [PyPI](https://pypi.org/project/kaksturbo/1.1.0rc10/) | 1.1.0rc10 | Published: Linux/Windows wheels and source archive |
| [GitHub portable downloads](https://github.com/707728642li/KaKsTurbo/releases/tag/v1.1.0rc10) | Windows rc10 / Linux rc9-tutorial1 | Existing release candidates; all original and docs2 assets retained |

The Bioconda 1.1.0 recipe is a stable-version Conda package for Linux x86-64. The PyPI and portable downloads remain release candidates and keep their existing version identities. Do not mix checkpoints or binaries from different distribution routes.

## Bioconda installation (Linux)

Use the official conda-forge and Bioconda channels with strict priority. This creates one environment containing the KaKsTurbo CLI and the optional raw-sequence tutorial tools:

```bash
conda create -n kaks-turbo --strict-channel-priority --override-channels \
  -c conda-forge -c bioconda \
  python=3.11 kaksturbo=1.1.0 mafft pal2nal parallel
conda activate kaks-turbo
kaksturbo --version
kaksturbo doctor --backend cpu
```

For the repository's raw-CDS/PEP demo, from a checkout with the tutorial scripts and fixtures:

```bash
export KAKSTURBO_BIN="$(command -v kaksturbo)"
bash scripts/run_raw_cds_demo_linux.sh \
  --env "$CONDA_PREFIX" \
  --parallel "$CONDA_PREFIX/bin/parallel" \
  --output "$PWD/tutorial_demo_bioconda"
```

This uses MAFFT, PAL2NAL, Python and GNU parallel from the same environment as the installed CLI. The package itself does not bundle the aligners. GPU use requires supported NVIDIA hardware and drivers; CPU use does not require CUDA.

## PyPI installation

Requires Python ≥3.11 and Linux x86-64/glibc ≥2.17 or Windows x86-64.

```bash
python -m pip install --only-binary=:all: kaksturbo==1.1.0rc10
kaksturbo --version
kaksturbo doctor --backend cpu
```

## Public-channel qualification

The package was read from the official Bioconda `linux-64` main-channel repodata and installed into a new prefix on bioserver (Linux x86-64, glibc 2.35, Python 3.11). The `py311hb7cf345_0` archive SHA256 is `529d4f3855dac3ceab7a835fe7b64369c70ef512f3469b910cc03b9698bef8ee`; the downloaded archive matched the main-channel repodata hash. Available Python 3.12 and 3.13 builds were observed in the same repodata, but this full numerical qualification was run only with Python 3.11.

The public installation passed version, CPU doctor, validation, the three-pair example (2 finite + 1 NA), resume, compatibility export, and the full four-request raw-CDS/PEP → MAFFT/PAL2NAL → prepare → CPU-fit tutorial (3 finite + 1 NA). The tutorial tools and CLI all came from the new prefix. On this GPU-less host, explicit GPU doctor and run requests returned diagnostic exit code 4 and did not fall back to CPU.

The 1,000-request regression produced 986 finite + 14 NA results and 14,000 model slots; the 49-request regression produced 49 finite + 0 NA and 686 slots. For both sets, all nine scientific files and quality counts matched the qualified Linux CPU references byte-for-byte. This confirms regression consistency, not global optimizer convergence. The established projected-gradient exceptions remain; finite output and byte identity do not establish a global optimum.

The detailed compact qualification summary is [here](../packaging/bioconda-public-qualification.json). The full logs, input hashes and large outputs remain on bioserver; no research inputs or raw results are published in this repository. [Linux compatibility and platform limits](LINUX_COMPATIBILITY.md) · [Release status](RELEASE_STATUS.md).

## Existing PyPI source and license records

The first source upload was rejected because `PKG-INFO` used wheel-relative license paths. The corrected source uses actual source-archive paths, and all 103 declared license paths are verified. Both wheels have 99 valid declared paths; they were not replaced. The corrected source is published on PyPI as `kaksturbo-1.1.0rc10.tar.gz` and retained on GitHub as `kaksturbo-1.1.0rc10-sdist1.tar.gz` with identical bytes. Use [SHA256SUMS-indexes1.txt](https://github.com/707728642li/KaKsTurbo/releases/download/v1.1.0rc10/SHA256SUMS-indexes1.txt). Older archives and checksums remain historical records.

The GitHub publication workflow is manually dispatched from `main`, uses the dedicated `pypi` environment, fetches hash-pinned qualified distributions and publishes using PyPI Trusted Publishing. No long-lived PyPI token is stored in the repository.
