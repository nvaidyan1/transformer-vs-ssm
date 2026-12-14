# Replay the evidence

Run from the repository root or extracted bundle root with Python 3.10. The project source, configs and historical logs correspond to revision 40f60648d3c954a131a266ad0879ef40e9bd7aef. The new analysis is local to research/. CPU replay used PyTorch 2.4.0, NumPy 2.2.6, Matplotlib 3.10.7, PyYAML 6.0.3, einops 0.8.1 and pytest 9.0.2. The notebooks use plain Python and display local PNG links. No Kaggle account is required.

```sh
python -m pytest -q -rs
python -m research.evaluate
python -m research.figures
python -m research.run_books
```

The first command covers the original repository tests. Four official CUDA integration tests require mamba-ssm and CUDA. The remaining commands recompute CPU evaluations, regenerate the eight figures and registry, and replay each notebook in its own Python process. They overwrite only generated files in research/. For the exploratory Post 3 control run `python -m research.post_3.flag_control`.

## Provenance

- [Manifest](checkpoint_manifest.json) contains SHA-256 digests of the two retained copying checkpoints, source records and analysis files. [Registry](experiment_registry.csv) lists 79 selected records, including six private Lane E slot summaries. Some records reuse earlier runs. Do not treat rows as independent replications. The scaling and streaming measurements are separate JSON files.
- The [protocol](PROTOCOL.md) was written before the new checkpoint evaluations. Training used step-based seeds plus 10,000,000 times training seed. Original validation starts at 1,000,000,000. Calibration, evaluation and shortcut simulations use disjoint seeds. No hyperparameter search or new training was performed. Incremental GPU use was zero.
- [Model loader](evaluate.py#L16) maps official weights into the sequential CPU reference. Eight validation batches of 32 reproduce the archived Transformer and Mamba accuracies of 99.5117% and 99.6094%. The original figure script used four batches and reproduces 99.2188% and 99.4141%. These checks establish matching accuracy. Historical [implementation parity](../results/phase0_weight_copy/table.md) was a separate comparison.
- Historical sweeps use archived training records. Missing per-run weights include the TCN sweep, length-256 training arms and the six Lane E diagnostics. Those plots replay from logs. The paired interventions run from actual saved weights. No claim of a fresh GPU replication is made.
- The short convolution has maximum offset 126. At G=64 the farthest possible offset is 123. At G=160 the nearest is 164. The scored prediction precedes the teacher-forced copy by one token. The code checks that blanking all four future copies leaves marker logits unchanged. The paired movement control chooses the farthest legal position between adjacent sources. Two immovable examples were excluded from both conditions.
- The Mamba no-op preserved every predicted answer. The first layer readout was independently reconstructed at every position of one calibration sequence. Time and batch means preserve channel identity. Every intervention starts from the same unmodified checkpoint. [Raw values](evaluation.json) include the state-change trace and sequence-level standard errors.
- The four-pair simulation draws 10,000 original generator examples, including repeated values. The elimination strategy keeps the presented values in order, guesses the first remaining one and removes one occurrence of each revealed answer. It reads no keys. These baselines were designed after seeing the model scores.
