# What does it mean to remember well?

*Proposed arc for a three-part series · For independent editorial and scientific review*

Imagine reading a list of names and phone numbers. If you keep the list, you can look up a number when someone asks. If you have to throw each line away after reading it, you have to decide what to keep before you know the question. Now suppose someone reads you a correction over a crackling phone line. Should you overwrite the number you remember?

These are three different demands on memory. **Can I reach the information? What should I retain? How much should I trust an update?** Each post changes one condition of the problem. The thread connecting them is that **matching behavior does not identify the mechanism**. A long receptive field does not guarantee retrieval. A correct answer need not come from looking up a key. A gain curve can look impressive even when the task supplies the answer to the reliability question.

This series takes up the question from Post 0 of *Latent Dynamics*. Given limited, noisy observations of a changing world, how does a system build and update a useful internal model?

Keep two design choices separate. How does the input affect routing or updating? How much information is carried forward as context grows? Dense causal attention computes content-dependent weights and its usual KV cache grows until the context limit. Our TCN has a fixed receptive field and a bounded history buffer. Mamba uses input-dependent updates with a fixed-size streaming state. These are different allocations of memory and computation, not stages of architectural progress.

## 1 · Where can I look?

Start with four symbols hidden among distractors. After a marker, reproduce them in order. Move the symbols farther away without changing what the reader has to remember. What would make the task impossible even for a perfectly trained model?

A short temporal convolutional network gives us a sharp boundary. With a receptive field of 127 tokens it reached 93.2% accuracy at a minimum gap of 32, then fell to about chance beyond its reach. The longer convolution could see every source and still struggled within the training budget. That distinction matters. Access is necessary, and learning to use it is another problem.

Show two attention maps from the same Transformer reading different inputs. Then show the bill for making all those positions directly accessible. Dense attention performs pairwise work. In our sweep, storing the full matrix made activation memory nearly quadratic at long lengths, while fused attention brought the measured memory slope close to linear. Keep training memory, arithmetic and inference cache separate.

**The turn.** The list has been available every time we wanted to look something up. What if we can read it only once, and the space for our notes stays fixed?

Evidence in the [distance sweep](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase3/report.md) and [cost measurements](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase2/report.md). The attention maps illustrate routing. They do not establish which connections caused a prediction.

## 2 · What should survive the next update?

Return to the same four symbols. This time follow the state through the sequence. Introduce a fixed recurrence, then show how Mamba lets the input influence retention, writing and reading. Use the state equations to explain a concrete choice the reader has just encountered. Keep the history of S4 and HiPPO brief.

The surprise is that the model with input-independent state-space parameters eventually learns the short task. In one 20,000-update run it reached 97.85% at length 64 and only 8.01% at length 256. At 256, three selective runs exceeded 99% by 4,000 updates. The comparison supports a claim about learning under a budget. The ablation changes Δ, B and C together, so attributing the difference to Δ alone would go beyond the evidence.

Then change the question. Copying a list in order lets you anticipate what will be requested. Looking up a value by key requires you to be ready for any query. We tried to measure that ability and discovered a problem with our test.

**Sidebar — Could you answer without reading the key?** With four pairs, the small Mamba answered approximately 24%, 33%, 47% and 99% of successive queries correctly. Every correct answer was revealed before the next question. A reader who ignores the keys and eliminates used values could produce a remarkably similar pattern. The pattern suggests a shortcut. We have yet to establish which strategy the model used.

Keep this sidebar short. The shortcut is the reason the sweep cannot isolate capacity. Fixed streaming storage is measured. A capacity ceiling specific to Mamba remains unproven.

**The turn.** Suppose your note says 7 and a new reading says 9. If you keep 80% of your old estimate and give the reading 20%, your estimate becomes 7.4. In this simple update, deciding how much to retain also decides how much to trust. What should set that weight?

Evidence in the [matched-schedule results](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase1_2/seq256_nd4_sched20k/report.md), [long runs](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase1_sched_followups/longbudget/report.md), [recall sweep](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase4/report.md) and per-query records included in the review package.

## 3 · When should I change my mind?

Return briefly to Post 0. For its scalar random walk with a direct measurement, the update is (1 − K) × previous estimate + K × observation. One weight links retention and trust. Mamba can change retention through Δ, write through B and read through C. Its coefficients need not sum to one. The shared question is how to update, and the algorithms can answer it differently.

**The result we can defend today.** A predictor that reads only the current reliability flag, remembers nothing and ignores every measurement scores **0.9455** correlation with the reference Kalman gain. The 18 trained models, including GRUs and ablated Mambas, scored **0.9688–0.9906**. The flag alone clears the original 0.70 criterion. This post-hoc control tests the gain metric only. It does not estimate the hidden state. The models' additional agreement deserves study.

Squared error rewards predicting the conditional mean. When the noise regime is observed and the assumed linear Gaussian model holds, the Kalman estimate is that target. This explains why different learners might agree. It does not guarantee that training finds the optimum or that derivatives match. Neither correlation nor the missed selectivity threshold identifies the learned mechanism.

**The next test.** Borrow a question from visuomotor adaptation. If the quality of a sensory cue changes, does the learner adjust its weight at reliability levels it has never trained on? Show the same current reading after different histories, hide the reliability flag and measure the response to a small perturbation. Compare selective Mamba, the joint ablation, a GRU and simple baselines. A filter told the hidden noise level has privileged information. Report it separately. This is a proposed experiment, not an observed result.

Evidence in the [filtering report](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase5/report.md), [exploratory gain analysis](https://github.com/nvaidyan1/transformer-vs-ssm/blob/40f60648d3c954a131a266ad0879ef40e9bd7aef/results/phase5/gain.json) and flag control included in the review package. The old pendulum and Lorenz outcomes are unverified.

## Questions for a second reader

1. Does access → retention → trust feel like one argument? Where, if anywhere, does the series change subjects?
2. Would you keep the failed recall experiment in the main text, move it to a sidebar, or leave it out? What would the reader lose?
3. Which claim most exceeds its evidence? What is the smallest experiment or editorial change that would resolve it?
4. If the controls learn Kalman-like behavior just as well, what ending would you find most compelling?
