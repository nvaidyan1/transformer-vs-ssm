# Sequence memory on a laptop

Clone the full repository. Both labs load small trained models from [results/figure_models](../results/figure_models/) and check the SHA-256 hashes before using them. A local frozen archive is optional. No Kaggle account, training run or CUDA installation is needed.

From the repository root in a Python 3.10 environment, install the dependencies and launch JupyterLab. In VS Code you can open either notebook directly and select the same Python environment.

```sh
python -m pip install -r notebooks/requirements.txt
python -m jupyterlab
```

1. [Access](learn_ssm1.ipynb) computes attention, probes the trained Transformer and tests changes to symbol identity and position.
2. [Retention](learn_ssm2.ipynb) reconstructs the state update, changes one input-dependent quantity at a time in a trained Mamba, and simulates recall without reading the keys.

Both notebooks include saved outputs. Run all cells in order once before changing the examples.

## What can be verified?

| Question | Evidence |
|---|---|
| How does each trained model respond to new inputs? | CPU inference on the two saved 64-token checkpoints. These are single training seeds. |
| Do the interventions reproduce? | Run the notebooks or run the commands below. [Protocol](../research/PROTOCOL.md) and [reference results](../research/evaluation.json). |
| How did training differ across seeds and budgets? | Replot archived metrics from the [registry](../research/experiment_registry.csv). These are validation scores, with early stopping in some runs. |
| Can I measure the original GPU costs on CPU? | The saved [T4 sweep](../results/phase2/report.md) can be analyzed locally. Fresh device measurements and the original official Mamba training path require compatible GPU hardware. |

From the repository root these commands regenerate the intervention results, summary figures and article plots. They write generated files locally. The reference Mamba implementation runs on CPU. The original fused CUDA path is unnecessary for these checks.

```sh
python -m research.evaluate
python -m research.figures
python scripts/ssm_article_figures.py
```

The example in the attention plot is a single constructed sequence. The paired test uses separate generated examples. The recall simulation is an alternative explanation of a score pattern, not an identification of the model's strategy.
