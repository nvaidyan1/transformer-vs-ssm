# Can the learner infer a change in sensor reliability?

Design for review only. No new training has been run. The existing switching experiment exposes a flag and already includes a GRU. Run `python -m research.post_3.flag_control` from the repository root with NumPy to reproduce the post-hoc flag comparison.

## First exhaust the existing evidence

On full held-out traces compare gain error, calibration and correlations within each regime, stratified by time since switching. Fit two constant weights on separate calibration sequences, one per flag. Report the resulting filter's state MSE as well as gain error. The binary flag score alone tests discrimination, not calibration. The saved JSON contains only four example gain traces per model, so use reloaded models for full-trace comparisons.

## Proposed transfer test

Keep the scalar random walk and process variance 0.01. Generate independent sequences with the same random switching rule across splits. Supply observations only, with no flag, block clock or reset cue. Train on measurement variances 0.05 and 5. Evaluate separately on fresh sequences at those levels, unseen intermediate pairs (0.15, 1.5) and extrapolation pairs (0.025, 10). Reserve test seeds and choose hyperparameters on training levels only.

Compare selective Mamba, joint Δ/B/C ablation and GRU with matched data and update counts. Include a tuned constant gain, a causal rolling residual-variance estimator and a fixed-gain estimator with matched memory of recent observations. Report the true-regime Kalman filter as a privileged reference. Hidden switches create a mixture problem. An information-matched Bayesian comparator must infer the regimes from observations, for example by particle filtering with a fixed prior over variances and convergence checks.

Construct paired histories sharing the latent path and current observation but differing in preceding measurement noise. At each probe estimate local sensitivity from outputs at y plus and minus 0.01 using identical prefixes, then check step-size stability at 0.005. Compare paired sensitivities to an information-matched reference, stratifying by time since switch. A noisy past can raise prior uncertainty even when a noisy current sensor lowers trust. Do not assume a universal direction.

Primary outcome is held-out state MSE relative to the constant and adaptive baselines at intermediate levels. Report paired sensitivity, adaptation lag and extrapolation separately. Use at least three training seeds, show each result, and resample independent trajectories rather than individual time points. Freeze metrics, seeds, sample sizes and compute after a timing pilot and before confirmation. Transfer would support adaptive behavior. It would still leave the internal representation open.

Benchmark locally before allocating GPU. The original Phase 5 log reports 5–15 seconds per CPU step under load. A scalar task alone does not guarantee cheap training.
