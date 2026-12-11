# STHGNN for Disease Surveillance

**A heterogeneous spatiotemporal graph neural network that forecasts COVID-19 hospital care for Swedish neighbourhoods from individual, household and area data**

[![tests](https://github.com/xi2618zh-s/sthgnn-disease-surveillance/actions/workflows/ci.yml/badge.svg)](https://github.com/xi2618zh-s/sthgnn-disease-surveillance/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-3C2179)
[![MSc thesis](https://img.shields.io/badge/MSc%20thesis-Lund%20University-0B2A55)](https://lup.lub.lu.se/student-papers/search/publication/9252377)
![Privacy-safe](https://img.shields.io/badge/data-synthetic%20only-2EA043)

English | [简体中文](README.zh-CN.md)

**[📄 Read the MSc thesis](https://lup.lub.lu.se/student-papers/search/publication/9252377)** · [Privacy and scope](docs/privacy-and-scope.md) · [Synthetic demo](examples/synthetic_demo.py)

Most epidemic forecasting models treat each area as a single homogeneous node, losing who lives there and how households are composed. This MSc thesis project built **STHGNN**, which links individuals, households and neighbourhood areas (DeSO) in one typed graph and forecasts recorded COVID-19 inpatient-care episodes per DeSO 3, 7, 14 and 21 days ahead across Sweden in 2020. This repository is the public, privacy-safe reference implementation of the model.

![STHGNN forecasting pipeline: HGT context encoder, spatial GAT, temporal Transformer, Softplus output head](docs/assets/architecture.png)

## Highlights

- **Multi-level graph:** individual, household and DeSO nodes with typed relations, encoded by a two-stage Heterogeneous Graph Transformer (individual → household → area).
- **Best spatial ranking:** in the thesis, STHGNN had the highest mean DeSO-level ranking performance at all four horizons against LSTM, STGCN and Graph WaveNet; household information gave the clearest gain over area-only input, especially at 14 days.
- **Explainable:** ablation, Integrated Gradients, temporal occlusion and population-strata analyses show which sources, features and input days drive each forecast.
- **Privacy by design:** the governed register data never leaves the secure environment; this repository runs end to end on synthetic graphs only.

## How it works

![Study workflow: data processing, heterograph construction, STHGNN forecasting, evaluation and explanation](docs/assets/workflow.png)

1. **Heterogeneous context encoder.** HGT layers pass typed information from individuals to households, then from households and individuals to DeSO areas, using a sampled neighbourhood per area and day.
2. **Spatial encoder.** Graph attention propagates daily area-level signals across adjacent DeSOs (with self-loops).
3. **Temporal encoder.** A Transformer attends over 14 daily snapshots; the final time step goes to the head.
4. **Output head.** A Softplus regression head produces non-negative forecasts, with a separate model per horizon.

<details>
<summary><strong>Full architecture and evaluation figure from the thesis (Figure 3.1)</strong></summary>

![STHGNN architecture and workflow, thesis Figure 3.1](docs/assets/sthgnn_overview.jpg)

</details>

## Results (from the thesis)

The figures below are reproduced from the [published thesis](https://lup.lub.lu.se/student-papers/search/publication/9252377). They show only national totals and seed-level summaries; no DeSO-level or subgroup outputs are included in this repository.

**National forecasts.** Observed and predicted national daily inpatient-care episodes in 2020 at 3, 7, 14 and 21-day horizons, for STHGNN and the LSTM, STGCN and Graph WaveNet baselines (thesis Figure 4.2). Predictions are summed over all DeSO; the test period is November–December.

![National daily COVID-19 hospitalisations: observed vs STHGNN and baselines at four horizons](docs/assets/national_forecast.png)

**Which inputs help.** Daily DeSO-level ranking performance (AP lift) for four input configurations (thesis Figure 4.3). Adding household information gave the clearest gain over DeSO-only input, especially at 14 days.

<p align="center"><img src="docs/assets/ap_lift_inputs.png" width="85%" alt="Mean daily AP lift for DeSO-only, Individual + DeSO, Household + DeSO and full STHGNN at four horizons"></p>

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python examples/synthetic_demo.py  # forward pass on a random synthetic graph
python -m unittest discover -s tests -v
```

The demo prints a finite, non-negative forecast tensor with shape `[batch, areas]`.

## What is public and what is withheld

| In this repository | Kept in the secure research environment |
| --- | --- |
| Generic STHGNN architecture | Individual- and household-level register data |
| Synthetic graph generator and forward-pass demo | Data schemas, field mappings and private filenames |
| Tests on random data, including repository-policy checks | Preprocessing, training and evaluation pipelines on restricted inputs |
| Privacy policy and limitations | Checkpoints, embeddings, predictions, logs and result tables |

No file here was copied from the restricted dataset, and the example cannot reconstruct the study cohort. Full results are reported in the [thesis](https://lup.lub.lu.se/student-papers/search/publication/9252377); the README reproduces two of its national-level figures.

## Repository structure

```text
src/privacy_safe_sthgnn/
├── model.py          # generic HGT + GAT + Transformer model
└── synthetic.py      # anonymous random graph generator
examples/synthetic_demo.py
tests/
├── test_repository_policy.py
└── test_synthetic_forward.py
docs/
├── privacy-and-scope.md
└── assets/           # figures reproduced from the thesis
```

<details>
<summary><strong>Limitations</strong></summary>

- This repository does not reproduce the thesis results, establish clinical utility, or provide a deployable surveillance system. The synthetic model uses generic feature widths and random values.
- In the thesis, the STHGNN advantage was small at some horizons and did not consistently extend to municipality-level count accuracy; the study did not isolate a benefit attributable specifically to the heterogeneous graph structure.
- The thesis evaluation was limited by sparse outcomes, few training runs and constrained neighbourhood sampling (8 households and 4 individuals per sampled household per DeSO and anchor day).
- The study was retrospective and context-specific. Using this model with any other dataset is a new experiment that needs independent validation, data governance and ethical review.

</details>

## Citation

Cite the thesis:

> Zhang, X. (2026). *Heterogeneous explainable spatiotemporal graph neural networks for disease outbreak surveillance using individual and aggregated-level data.* MSc thesis, Department of Earth and Environmental Sciences, Lund University. Student thesis series INES 792. https://lup.lub.lu.se/student-papers/record/9252377

Software citation metadata: [`CITATION.cff`](CITATION.cff).

## License

No open-source license is granted at this time. The repository is shared for portfolio review and research transparency; contact the author before reuse or redistribution.
