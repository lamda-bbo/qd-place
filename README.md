# AAAI'27 QD-Place: Finding Diverse and High-Quality Macro Placements through Whitespace Width and Connectivity

Official reference implementation of the AAAI 2027 paper **"QD-Place: Finding Diverse and High-Quality Macro Placements through Whitespace Width and Connectivity"** by Ke Xue, Peng Xie, Yunqi Shi, Mingzhou Fan, Siyuan Xu, and Chao Qian.

<p align="center">
  <img src="assets/overview.png" width="98%" alt="QD-Place overview on superblue1">
</p>

> **Overview:** Macro placements with similar half-perimeter wirelength (HPWL) can organize physical whitespace very differently. QD-Place maintains a behavior-indexed archive organized by **whitespace width** and **whitespace connectivity**, retains the lowest-HPWL placement per behavior cell, focuses parent selection on the best-HPWL quartile of occupied cells, and outputs a compact diverse set of $K$ legal macro placements via **Cluster-$K$** selection for downstream physical-design evaluation.

## Repository Structure

```text
qd-place/
├── assets/overview.png                # Paper overview figure
├── configs/
│   ├── default.yaml                   # Default paper hyperparameters (budget=1000, 8x8 archive, top-25%, Cluster-8)
│   └── demo.yaml                      # Fast local demo hyperparameters
├── examples/openroad_sample/          # Self-contained OpenROAD-format sample LEF/DEF
├── src/qd_place/
│   ├── descriptor.py                  # Multi-scale whitespace width & 4-neighbor connectivity descriptor
│   ├── archive.py                     # 2D MP-HPWL MAP-Elites archive & warmup-range discretization
│   ├── selector.py                    # Deterministic Cluster-K (K-means++, n_init=50) candidate selection
│   ├── algorithm.py                   # QD-Place (Algorithm 1) and uniform-parent MAP-Elites (U-ME)
│   ├── synthetic_env.py               # Built-in synthetic grid-guide macro-placement environment
│   └── openroad_io.py                 # OpenROAD LEF/DEF macro parser and overlap-free DEF exporter
├── scripts/
│   ├── run_demo.py                    # Standalone synthetic demo (QD-Place vs. U-ME)
│   ├── run_openroad_demo.py           # OpenROAD demo: runs QD-Place and exports K=8 legal .def files
│   ├── eval_openroad_chipbench.sh     # Run ChiPBench OpenROAD full-flow evaluation on exported .def files
│   └── run_tests.sh                   # Unit and end-to-end verification tests
└── tests/test_qd_place.py             # Tests for descriptor, archive, Cluster-K, Algorithm 1, and DEF export
```

## Installation

Requires Python $\ge 3.9$ with only `numpy` and `PyYAML`:

```bash
pip install -e .
```

## Quick Start

### 1. Synthetic Demo (Runs in a Few Seconds on CPU)

Run QD-Place (top-25% parent selection) and uniform-parent MAP-Elites (U-ME) from the same warmup on the built-in synthetic macro-placement environment:

```bash
python scripts/run_demo.py
```

Outputs are written to `outputs/synthetic_demo/`:
- `summary.json`: archive coverage, $\text{HQD}_{5\%}$, $\text{NQD}_{10\%}$, and best MP-HPWL
- `qd_place/archive.csv` and `u_me/archive.csv`: occupied archive elites with `(width, connectivity)` coordinates and MP-HPWL
- `qd_place/cluster_k_placements.json` and `u_me/cluster_k_placements.json`: the $K=8$ diverse placements selected by Cluster-$K$

### 2. OpenROAD Demo (Generate $K=8$ Legal Macro `.def` Files)

Run QD-Place on the bundled OpenROAD-format sample design (`examples/openroad_sample/sample.{def,lef}`) and export 8 overlap-free, in-bounds `.def` placements:

```bash
python scripts/run_openroad_demo.py
```

To run on a custom macro-level OpenROAD design (for example, a Nangate45 benchmark with `0.005 um` / `10 DBU` manufacturing grid):

```bash
python scripts/run_openroad_demo.py \
  --def /path/to/macro_placed.def \
  --lef /path/to/macros.lef \
  --manufacturing-grid-dbu 10 \
  --config configs/demo.yaml \
  --output-dir outputs/my_design_qd
```

This writes `candidate_01.def` through `candidate_08.def` (with macro positions marked `FIXED` and verified overlap-free and manufacturing-grid aligned) together with `manifest.json`.

### 3. Evaluating Exported `.def` Files with OpenROAD (ChiPBench Full Flow)

To run full-flow physical design (standard-cell placement, legalization, detailed placement, CTS, global/detailed routing, RC extraction, and timing/power/area reporting) on the exported `.def` placements using the ChiPBench OpenROAD Docker container (`tuzj/chipbench:v1.0`):

1. Pull the container image and prepare a local `ChiPBench` checkout containing the Nangate45 designs:
   ```bash
   docker pull tuzj/chipbench:v1.0
   ```
2. Run the helper script over all `candidate_*.def` files exported in Step 2 (pass `--dry-run` first to inspect the exact Docker commands without executing them):
   ```bash
   bash scripts/eval_openroad_chipbench.sh \
     --chipbench-root /path/to/ChiPBench \
     --design-config flow/designs/nangate45/ariane133/config.mk \
     --def-dir outputs/my_design_qd \
     --tag qd_ariane133 \
     --threads 8 \
     --seed 1
   ```
   Pass `--def /path/to/candidate_01.def` instead of `--def-dir` to evaluate a single placement. Each run invokes `benchmarking/benchmarking.py --mode=macro` inside the container and writes its OpenROAD report to `<ChiPBench>/benchmarking_result/<tag>_<candidate>/metrics.json`.

The six OpenROAD Nangate45 benchmark configurations used in the paper are:

| Paper Benchmark | ChiPBench `--design-config` |
|---|---|
| `ariane133` | `flow/designs/nangate45/ariane133/config.mk` |
| `ariane136` | `flow/designs/nangate45/ariane136/config.mk` |
| `bp` | `flow/designs/nangate45/black_parrot/config.mk` |
| `bp_be` | `flow/designs/nangate45/bp_be_top/config.mk` |
| `bp_fe` | `flow/designs/nangate45/bp_fe_top/config.mk` |
| `swerv_wrapper` | `flow/designs/nangate45/swerv_wrapper/config.mk` |

> **Note on Search Backbone:** In our paper experiments, QD-Place uses the grid-guide legal decoder and variation operators from [WireMask-BBO](https://github.com/lamda-bbo/WireMask-BBO) / [BBOPlace-Bench](https://github.com/lamda-bbo/BBOPlace-Bench). Any macro-placement search backbone implementing the `PlacementBackbone` protocol (`die_width`, `die_height`, `sample`, `evaluate`, `vary` with 2D `int64` genotypes in `src/qd_place/algorithm.py`) plugs directly into `run_qd_place`.

### 4. Run Tests

```bash
bash scripts/run_tests.sh
```

## Experimental Environment & Settings

Summary of the software, hardware, and execution settings used for the paper results:

| Component | Setting |
|---|---|
| QD-Place search | Python 3.12 (`PYTHONHASHSEED=0`), `numpy`, `PyYAML`, CPU execution |
| Default search hyperparameters (`configs/default.yaml`) | $224 \times 224$ whitespace raster; clearance levels $\{0, 0.005, 0.01, 0.02, 0.04, 0.08\}$; $8 \times 8$ warmup-range archive; 250 shared warmup + 750 search evaluations (1,000 total); batch size 50; top-25% parent selection; Cluster-$K$ ($K=8$, K-means++ `n_init=50`); root seeds 1–5 |
| Macro-placement frontend | [BBOPlace-Bench](https://github.com/lamda-bbo/BBOPlace-Bench) / [WireMask-BBO](https://github.com/lamda-bbo/WireMask-BBO) grid-guide decoder |
| OpenROAD full-flow backend | ChiPBench Docker image `tuzj/chipbench:v1.0` (`OpenROAD v2.0-17198-g8396d0866`, Nangate45 PDK, `0.005 um` / `10 DBU` manufacturing grid, `NUM_CORES=8`, `OR_SEED=1`) |
| ICCAD2015 GP evaluation | GPU-accelerated DREAMPlace (CUDA 12.1, `numpy==1.26.4`, NVIDIA RTX 4090) |

## Notes & Limitations

- **Minimal OpenROAD DEF/LEF helper (`openroad_io.py`):** Designed for rectangular `DIEAREA`, `CLASS BLOCK` macro LEFs (pass `--macro-cells` or `--all-lef-macros` if your LEF omits `CLASS BLOCK`), and direct macro-to-macro nets. For full standard-cell-mediated netlists on large designs, use the [BBOPlace-Bench](https://github.com/lamda-bbo/BBOPlace-Bench) / [WireMask-BBO](https://github.com/lamda-bbo/WireMask-BBO) backbone via `PlacementBackbone`.
- **Zero-SciPy descriptor runtime:** To keep installation dependency-free, `descriptor.py` implements the exact 2D Euclidean distance transform in pure Python/NumPy (~23 ms/call at $64 \times 64$ in `configs/demo.yaml`, ~260 ms/call at $224 \times 224$ in `configs/default.yaml`).

## Citation

If you find this code useful in your research, please cite:

```bibtex
@inproceedings{xue2027qdplace,
  title     = {QD-Place: Finding Diverse and High-Quality Macro Placements through Whitespace Width and Connectivity},
  author    = {Ke Xue and Peng Xie and Yunqi Shi and Mingzhou Fan and Siyuan Xu and Chao Qian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

This project is released under the [BSD-3-Clause License](LICENSE).
