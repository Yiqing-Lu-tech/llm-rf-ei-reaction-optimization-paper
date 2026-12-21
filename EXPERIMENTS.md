# Rerun the optimization experiments

Start with the [benchmark setup](README.md#prepare-the-optimization-inputs). Verify the raw file digests, regenerate the three reaction inputs and prepare the six external tasks in the documented preprocessing environment. Run the optimizers in the [archived optimization environment](submission/code/environment.yml) using the generated inputs.

```sh
conda env create -f submission/code/environment.yml
conda activate coupling-bo
```

## Shared settings

The 20 paired seeds are `100, 200, ..., 2000`. Each run starts with 10 initial observations and acquires one additional candidate per round for 40 rounds. The reaction runs draw initial observations from the test pool after the fixed setup split. The six external runs draw from the lower half of the task utility distribution. The setup split seed `0` and Matbench MP gap subsampling seed `20260919` are separate from the paired run seeds.

For the time-decayed prior method, candidate scores are combined using rank fusion with initial weight `0.4` and exponential decay with time constant `8`. The first active query uses the initial weight. The archived reaction cache stores one score per variable level. The external cache also includes the candidate-level vectors in their original candidate order. These inputs let the optimizer run without sending LLM requests.

## Three reaction tasks

Repeat the reaction commands for `edbo_aryl`, `edbo_direct` and `edbo_direct_ext`. The examples below use Buchwald–Hartwig. Run from a clean checkout with prepared inputs so the runners generate fresh trajectories.

```sh
python submission/code/scripts/run_random_all.py
python submission/code/scripts/run_paper_edbo.py --dataset edbo_aryl --config rf_ei --seeds 20
python submission/code/scripts/run_paper_edbo.py --dataset edbo_aryl --config gp_edbo --seeds 20
python submission/code/scripts/run_paper_edbo.py --dataset edbo_aryl --config rf_llm_decay_rank_w04_tau8 --seeds 20
```

`run_random_all.py` covers all three tasks in one command. The file `submission/code/logs/prior_cache/<dataset>.json` supplies the default reaction prior. Files containing `__<tag>` identify model and temperature variants. Figure 3 uses `gp_edbo`. Supporting Figure S2 uses the separate [`run_gp_ei_paired_rerun.py`](run_gp_ei_paired_rerun.py) batch with its own output directory.

## Six external tasks

Run three tasks per group to match the archived prior paths. Use separate output directories so new runs leave the tracked result CSVs intact. Copy the respective `priors/` subdirectory into each output directory before running. On Windows PowerShell, for example:

```powershell
New-Item -ItemType Directory -Force reruns/cross_domain,reruns/cross_domain_additional | Out-Null
Copy-Item -Recurse submission/results/supporting/cross_domain/priors reruns/cross_domain/
Copy-Item -Recurse submission/results/supporting/cross_domain_additional/priors reruns/cross_domain_additional/
python submission/code/scripts/run_cross_domain_validation.py --datasets oer perovskites photoswitch --methods rf_ei rf_llm --model deepseek-ai/DeepSeek-V4-Flash --temperature 0.2 --seeds 20 --rounds 40 --random-init 10 --w0 0.4 --tau 8 --results-dir reruns/cross_domain
python submission/code/scripts/run_cross_domain_validation.py --datasets matbench_expt_gap matbench_mp_gap jarvis_2d_gap --methods rf_ei rf_llm --model deepseek-ai/DeepSeek-V4-Flash --temperature 0.2 --seeds 20 --rounds 40 --random-init 10 --w0 0.4 --tau 8 --results-dir reruns/cross_domain_additional
```

## Sensitivity analyses

| Analysis | Runner and settings |
| --- | --- |
| Initial prior weight and schedule | [`run_weight_ablation.py`](submission/code/scripts/run_weight_ablation.py) runs fixed and exponential schedules for `0.1` through `0.9`. The exponential schedule uses `tau=8`. |
| Model and Qwen-scale comparisons | [`run_model_downstream.py`](submission/code/scripts/run_model_downstream.py) accepts `--model-tag <tag>`. Use the archived tag from each model-specific filename, including any model, size or sampling suffix. |
| Sampling temperature and repeat | The archived cache filenames encode temperature and replicate (`__repN`). Supply the complete filename tag after `<dataset>__` to `run_model_downstream.py` to rerun the optimization for that exact score map. The three default temperatures in `run_temperature_downstream.py` describe a smaller sweep. |

New results can be compared with the saved paper trajectories in the internal archive. Matching inputs and seeds are necessary for the comparison. Software builds, numerical libraries and hardware can affect the optimizer. Use the archived score maps when checking historical results because a new LLM response can change the candidate ranking.

In a Windows CPU check with Python 3.10, scikit-learn 1.4.2, RDKit 2023.9.5 and PyTorch 2.2.2, the seed-100 extended direct arylation run with the decayed prior matched all 40 historical best-so-far yields and 37 of 40 historical candidate indices. The seed-100 OER run matched the historical queried percentiles in all 40 rounds for each method. These checks cover those runs only.
