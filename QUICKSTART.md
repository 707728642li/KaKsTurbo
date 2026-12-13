<!-- homepage-refresh -->
# Quick start

**Choose your starting point:** [aligned input](#aligned-input-run-immediately) · [raw CDS and proteins](#start-here-raw-cds-to-kaks) · [中文](QUICKSTART_ZH.md)

## pip installation

For Python ≥3.11, Linux x86-64/glibc ≥2.17 or Windows x86-64:

```bash
python -m pip install --only-binary=:all: kaksturbo==1.1.0rc10
kaksturbo doctor --backend cpu
curl -fL https://raw.githubusercontent.com/707728642li/KaKsTurbo/v1.1.0rc10/examples/three_pair_smoke.axt -o demo.axt
kaksturbo run --input demo.axt --output demo_results --backend cpu --threads 2
```

This downloads the three-pair synthetic example from the fixed release tag: expect two finite ratios and one NA. In Windows PowerShell, use `curl.exe` instead of `curl`. [Package-index requirements](docs/PACKAGE_INDEX.md)

## Bioconda install (Linux x86-64)

Stable 1.1.0 is on the official Bioconda main channel. The same prefix can provide the CLI and the optional sequence-preparation tools:

```bash
conda create -n kaks-turbo --strict-channel-priority --override-channels \
  -c conda-forge -c bioconda \
  python=3.11 kaksturbo=1.1.0 mafft pal2nal parallel
conda activate kaks-turbo
kaksturbo doctor --backend cpu
```

For the repository tutorial, set the installed CLI and use tools from this prefix:

```bash
export KAKSTURBO_BIN="$(command -v kaksturbo)"
bash scripts/run_raw_cds_demo_linux.sh --env "$CONDA_PREFIX" \
  --parallel "$CONDA_PREFIX/bin/parallel" --output "$PWD/tutorial_demo_bioconda"
```

This route is Linux-only; GPU execution still requires supported NVIDIA hardware and drivers. [Package-index details and qualification limits](docs/PACKAGE_INDEX.md).

## Aligned input: run immediately

Download the [Linux portable package](https://github.com/707728642li/KaKsTurbo/releases/tag/v1.1.0rc10), extract it, and enter the package directory. No Conda/alignment installation is needed for this example:

```bash
./kaksturbo doctor --backend cpu
./kaksturbo run --input examples/three_pair_smoke.axt --output results_demo --backend cpu --threads 8
head -n 4 results_demo/result.tsv
```

Expect three ordered requests, two finite ratios and one identical-pair NA. [Actual output preview](examples/results/README.md) · [Windows instructions](docs/WINDOWS_PATHS.md) · [CLI options](docs/USAGE.md)

For your own aligned AXT, replace `--input`. For FASTA, provide `--pairs` with explicit directed IDs. [Input formats](docs/INPUT_OUTPUT.md)

---

## Start here: raw CDS to Ka/Ks

[中文快速入门](QUICKSTART_ZH.md) · [Full tutorial](docs/RAW_CDS_TUTORIAL.md) · [Batch helper](scripts/prepare_cds_pairs.py)

Extract the **whole Linux portable package** into a new directory and open a terminal there. CPU calculation needs no GPU or CUDA installation. The bundled Python runs KaKsTurbo; the optional alignment environment below runs MAFFT/PAL2NAL.

## Linux: install optional alignment tools once

If you already have suitable tools, reuse that Conda environment with `--env` instead of installing again. Otherwise, from the extracted directory:

```bash
conda env create -p "$PWD/envs/input-prep" -f workflow/raw_cds_environment.yml
```

The recipe uses conda-forge/bioconda and pins the tested MAFFT 7.526 and PAL2NAL 14.1 interfaces. Initial installation requires access to those channels; the aligners are not embedded in the binary package. Python and GNU parallel are included in this optional environment. The helper does not change the scientific engine.

## Linux: run the complete four-request demo

```bash
bash scripts/run_raw_cds_demo_linux.sh --output "$PWD/tutorial_demo"
```

This runs CPU diagnostics, raw CDS/PEP checks, parallel protein alignment, codon back-translation, `prepare`, `validate` and CPU fitting. It uses two single-threaded alignment jobs, followed by two CPU fitting threads. Inspect `tutorial_demo/results_cpu/result.tsv` and `quality_summary.txt`. The synthetic fixture has four directed requests, including a reverse request and an identical-sequence control; the tested result has three finite Ka/Ks and one NA. It is not a benchmark dataset.

For an existing environment or GNU parallel installed elsewhere:

```bash
bash scripts/run_raw_cds_demo_linux.sh \
  --env /absolute/path/to/existing/input-prep \
  --parallel /absolute/path/to/parallel \
  --output "$PWD/tutorial_demo_existing_env"
```

Each output directory must be new; a failure retains its evidence and stops subsequent steps. `--jobs` and `--threads` control the two sequential stages separately. For the source tree, set `KAKSTURBO_BIN=/absolute/path/to/installed/kaksturbo` first. See `--help` for options. The demo wrapper runs CPU only.

## Use your own data

Provide matching `cds.fa`, `pep.fa` and an explicit TAB-separated `pairs.tsv` with columns `pair_id`, `seq1`, `seq2`. Decide homologous relationships before alignment. Then follow the [full batch tutorial](docs/RAW_CDS_TUTORIAL.md#use-your-own-data-in-parallel). It explains ID mapping, terminal-stop opt-in, retained gap codons, failures and CPU/GPU commands. The basic helper requires frame-intact genetic-code-1 CDS and matching proteins; it does not repair frameshifts or infer orthology.

## Windows

The Windows package contains the same tutorial, script and raw example. Prepare the inputs on Linux as above, then copy the **whole** `tutorial_demo/prepared/` directory to Windows. Windows rc10 handles long input/output paths, spaces and Unicode without changing the system long-path policy. See docs/WINDOWS_PATHS.md for deep-installation launch and safe extraction. The scientific engine is unchanged from rc9. From the Windows package directory:

```powershell
.\kaksturbo.exe validate --input prepared
.\kaksturbo.exe run --input prepared --output D:/kt_run1 --backend cpu --threads 2
```

For an immediate Windows example without alignment software, use `examples/three_pair_smoke.axt` as `--input`. Native Windows MAFFT/PAL2NAL installation is not qualified by this tutorial; no WSL setup is required or performed.

Explicit GPU use requires a supported NVIDIA driver/device and sufficient free memory. Check `doctor --backend gpu --probe-gpu` before selecting `--backend gpu`; see [device requirements](docs/DEVICE_GUIDE_ZH.txt) and [Linux validation scope](docs/LINUX_COMPATIBILITY.md). GPU failures are reported rather than silently switching to CPU.
