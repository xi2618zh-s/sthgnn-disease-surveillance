# Privacy-Safe STHGNN for Disease Surveillance

A synthetic, privacy-preserving reference implementation of a heterogeneous spatiotemporal graph neural network for disease-surveillance research.

This repository is the public companion to the MSc thesis **“Heterogeneous Explainable Spatiotemporal Graph Neural Networks for Disease Outbreak Surveillance Using Individual and Aggregated-Level Data.”** It is intentionally incomplete: protecting restricted register data takes priority over end-to-end reproducibility.

## Public Scope

| Published | Deliberately withheld |
| --- | --- |
| Generic STHGNN architecture | Real individual- or household-level data |
| Fully synthetic graph generator | Data schemas, field mappings, and private filenames |
| Synthetic forward-pass example | Preprocessing, training, and evaluation pipelines tied to restricted inputs |
| Privacy policy and model limitations | Checkpoints, embeddings, predictions, logs, and result tables |
| Automated tests using random data only | Subgroup or fine-grained geographic outputs |

No file in this repository was copied from the restricted analytical dataset, and the example cannot reconstruct the study cohort.

## Architecture

```mermaid
flowchart LR
    P[Anonymous entity nodes] -->|typed relation| H[Group nodes]
    H -->|typed relation| A[Area nodes]
    P -->|typed relation| A
    A --> C[HGT context encoder]
    D[Area-level time series] --> S[Spatial GAT]
    C --> S
    S --> T[Temporal Transformer]
    T --> O[Non-negative forecast]
```

The synthetic reference keeps the central modeling idea:

1. Heterogeneous Graph Transformer layers aggregate typed context into area representations.
2. Graph attention propagates daily area-level signals over a spatial graph.
3. A Transformer encodes temporal dependencies.
4. A Softplus head produces non-negative forecasts.

The code uses generic feature widths and randomly generated values. It does not disclose the study's private feature schema.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python examples/synthetic_demo.py
python -m unittest discover -s tests -v
```

Expected demo output includes a finite, non-negative tensor with shape `[batch, areas]`.

## Repository Structure

```text
.
├── src/privacy_safe_sthgnn/
│   ├── model.py          # generic HGT + GAT + Transformer model
│   └── synthetic.py      # anonymous random graph generator
├── examples/
│   └── synthetic_demo.py
├── tests/
│   ├── test_repository_policy.py
│   └── test_synthetic_forward.py
└── docs/
    └── privacy-and-scope.md
```

## What This Repository Demonstrates

- A clear heterogeneous-to-spatiotemporal modeling pipeline.
- Shape-safe integration of HGT, GAT, and temporal attention.
- A runnable example that does not require research data.
- Explicit privacy boundaries suitable for a public portfolio.

It does **not** reproduce the thesis results, establish clinical utility, or provide a deployable surveillance system.

## Privacy and Research Limitations

The underlying thesis used governed register data that cannot be redistributed. Real-data loaders, preprocessing logic, detailed result exports, subgroup analyses, and operational paths are therefore absent by design. See [`docs/privacy-and-scope.md`](docs/privacy-and-scope.md).

The thesis was retrospective and context-specific. Any use of this generic model with another dataset constitutes a new experiment requiring independent validation, governance, and ethical review.

## Citation

Citation metadata are available in [`CITATION.cff`](CITATION.cff).

## License

No open-source license is granted at this time. The repository is shared for portfolio review and research transparency; contact the author before reuse or redistribution.
