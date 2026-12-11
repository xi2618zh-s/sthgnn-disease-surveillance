# Privacy and Scope

## Governing principle

This public repository favors privacy over completeness. It is a conceptual software artifact, not a data release and not an end-to-end reproduction package.

## Safe public content

- Generic neural-network modules using anonymous node types and configurable feature widths.
- Random synthetic tensors and toy graph relations.
- Tests that validate shapes, finite outputs, non-negative forecasts, and repository hygiene.
- High-level descriptions of the modeling stages and research limitations.

## Content withheld from GitHub

- Real records or derived row-level data at any spatial or population level.
- Private feature names, encodings, schemas, mappings, and preprocessing contracts.
- Exact data paths, cluster allocation information, and operational scripts.
- Fine-grained predictions, subgroup summaries, spatial outputs, and metric tables derived from restricted data (beyond the two published national-level thesis figures noted below).
- Trained parameters, embeddings, checkpoints, caches, and logs.
- The thesis PDF itself and unpublished follow-up experiments. The thesis is published open access on [LUP Student Papers](https://lup.lub.lu.se/student-papers/search/publication/9252377); the README reproduces its architecture figure (Figure 3.1) and two national-level result figures (Figures 4.2 and 4.3) that are already public in the thesis. DeSO-level maps, subgroup results and metric tables remain excluded.

## Interpretation

The synthetic implementation demonstrates software composition only. Its random outputs have no scientific, epidemiological, or clinical meaning. It cannot be used to infer the study population, reproduce thesis results, or evaluate any real group.

Any real-data adaptation requires a separate data-governance review, ethical approval where applicable, disclosure control, and independent technical validation.
