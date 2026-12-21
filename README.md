# LLM-guided sequential optimization of reaction conditions

This repository accompanies *Large Language Model-Guided Sequential Optimization of Reaction Conditions via Dynamic Integration with Random Forest–Expected Improvement*. It contains implementation and plotting scripts and selected numerical outputs from the paper's three reaction benchmarks and six external tasks.

## Reproduce figures from the included results

Create a Python environment with `requirements-figures.txt`, then run these commands from the repository root:

```sh
python -m pip install -r requirements-figures.txt
python submission/code/scripts/make_six_external_validation_figure.py
python submission/code/scripts/make_six_external_seed_paired_figure.py
python submission/code/scripts/plot_si_s1.py
```

These commands redraw Figure 6 and Supporting Figures S11 and S1 from saved numerical outputs. Each method has 20 seeds and 40 active rounds in each included task. External CSV files contain reported trajectory metrics without candidate identifiers. The nine-task CSV contains best-so-far and normalized AUC percentiles. The two external CSV files and the nine-task CSV overlap in coverage.

To rerun optimization, prepare the benchmark inputs below and follow the [experiment configurations](EXPERIMENTS.md). The saved numerical priors support offline reruns. Requests for additional historical trajectories and figure inputs may be directed to the corresponding authors.

## Benchmark sources

| Benchmark | Source | Candidates used |
| --- | --- | ---: |
| Buchwald–Hartwig | [EDBO](https://github.com/b-shields/edbo/tree/9b41eac3f6d9e520547702fd5b0c7ef6441625a4/experiments/data), `aryl_amination/experiment_index.csv` | 3,955 |
| Direct arylation | EDBO, `direct_arylation/experiment_index.csv` | 1,728 |
| Direct arylation, extended | EDBO, `direct_arylation_extended/experiment_index.csv` | 256 |
| OER catalyst | [GOLLuM](https://github.com/schwallergroup/gollum/tree/c418d7ed3c17e5995f503f6df7c26e9f7c58d09f/data), `data/oer/oer_data.csv` | 2,121 |
| Photoswitch | GOLLuM, `data/molecules/photoswitches.csv.gz` | 392 |
| Perovskites | [Matbench v0.1](https://hackingmaterials.lbl.gov/automatminer/datasets.html), `matbench_perovskites` | 18,928 |
| Matbench experimental gap | [Matbench v0.1](https://hackingmaterials.lbl.gov/automatminer/datasets.html), `matbench_expt_gap` | 4,604 |
| Matbench MP gap | [Matbench v0.1](https://hackingmaterials.lbl.gov/automatminer/datasets.html), `matbench_mp_gap`, fixed subset sampled with seed `20260919` | 20,000 |
| JARVIS 2D gap | [JARVIS-DFT 2D on Figshare](https://doi.org/10.6084/m9.figshare.6815705), file `38521268`, member `d2-12-12-2022.json` | 1,103 |

When using the benchmarks, cite the original sources and any underlying studies named by their maintainers. See the papers for [EDBO](https://doi.org/10.1038/s41586-021-03213-y), [GOLLuM](https://doi.org/10.1038/s42256-026-01283-z), the [photoswitch dataset](https://doi.org/10.1039/D2SC04306H), [Matbench](https://doi.org/10.1038/s41524-020-00406-3) and [JARVIS-DFT](https://doi.org/10.1038/s41524-020-00440-1).

### Download and verify

The download script retrieves the nine raw benchmark files from their original sources and verifies them against the study archive. [`benchmark-sources.json`](benchmark-sources.json) records each source URL, local path and SHA-256 digest. For JARVIS, the digest covers the extracted JSON. Have Python and `curl` on your PATH before downloading.

```sh
python fetch_benchmarks.py
python fetch_benchmarks.py --check-only
```

Use `--datasets edbo_aryl oer` to select individual tasks by their keys in the manifest. If a download requires manual retrieval, save the source file or extracted JARVIS member at the manifest path and run `--check-only`.

### Prepare the optimization inputs

From the repository root, run these commands after verifying the input hashes. Use the versions below to reproduce the archived feature matrices. The external descriptors can change with RDKit versions.

```sh
conda create -n mgea-data python=3.10 pip
conda activate mgea-data
python -m pip install numpy==1.26.4 pandas==2.2.3 rdkit==2026.9.2
python prepare_reaction_inputs.py
python submission/code/scripts/prepare_cross_domain_validation.py --datasets oer photoswitch perovskites matbench_expt_gap matbench_mp_gap jarvis_2d_gap
```

The reaction script drops the EDBO `entry` identifier, preserves input row order, and regenerates the full search spaces, fixed train/test files, test features and option lists under `paper_datasets/`. The fixed 10-row setup split uses NumPy seed `0`. The paired runs draw their 10 initial observations from the remaining pool using their run-specific seeds.

The external preparation script writes model features, objective values and option mappings to `submission/external/cross_domain_prepared/`. For Matbench MP gap it selects 20,000 of the original 106,113 rows without replacement using NumPy `default_rng(20260919)`, then sorts the selected row indices to retain source order. The original optimization environment is recorded separately in [`submission/code/environment.yml`](submission/code/environment.yml).

## License

The project-authored code and its software documentation are licensed under the [MIT License](LICENSE). The research results CSVs, saved numerical priors and third-party data are outside its scope. See [source notices](third_party_notices/README.md) for benchmark attribution.
