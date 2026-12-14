# Access and retention · research handoff

**The revised experiments for Posts 1 and 2 are complete.** No new training was required. The experiments support two claims about these particular models. The results do not settle a universal ranking of architectures.

## Read in this order

1. Open [Access](post_1/Access.ipynb). Follow the four symbols from the generator to the scored positions. Compare the boundary of a convolution with the behavior of a trained Transformer.
2. Open [Retention](post_2/Retention.ipynb). Follow the state update and compare the consequences of changing a trained model with those of changing training itself.
3. Use the [claim table](CLAIM_TO_EVIDENCE.md) when revising the articles. [Reproduction](REPRODUCTION.md) covers the code, seeds, figures and missing historical weights. [The story brief](STORY_BRIEF.md) records the editorial starting point before these interventions. This handoff supersedes its experimental status.

## Post 1 · Access

At a minimum gap setting of 64, all four sources were in reach of the 127-position convolution, yet accuracy was only 25.8% at the training cap. At 160, no source was in reach and accuracy fell to 1.4%. The contrast separates a learning problem from a hard architectural limit.

Change one symbol and leave its rank among the four intact. On 510 paired examples the Transformer's corresponding prediction changed **510 times**. Move that symbol instead, preserving rank and value, and the prediction changed **zero times**. It got the replacement right 507 times. This tests the behavior of the whole system. An individual attention map alone cannot establish what caused an answer.

Use [distance](post_1/distance.png), [attention](post_1/attention_maps.png) and [cost](post_1/cost_scaling.png). End with the question of what must be kept available when the next question arrives.

## Post 2 · Retention

At length 256 all three selective runs exceeded 99% within 4,000 updates. The joint ablation averaged 1.33%, near chance. One extended ablation run at length 64 reached 97.85%. A short run can make slower learning look like inability.

[Training and intervention results](post_2/selection.png) put two different questions side by side. The left panel measures learning. The right panel asks how one trained model responds when a component loses its input dependence.

| Length 64, one Mamba checkpoint | Accuracy | Paired decrease ± one standard error, percentage points |
|---|---:|---:|
| Unchanged scan through hook | 99.66% | 0 |
| Replace Δ with calibration mean | 12.89% | 86.77 ± 0.75 |
| Replace B with calibration mean | 89.79% | 9.86 ± 0.60 |
| Replace C with calibration mean | 39.26% | 60.40 ± 0.62 |

The relatively large effect of changing the readout C is a reason to teach the full update. The intervention replaces one tensor at a time across all layers. It can produce unusual internal states. The magnitudes apply to one trained solution and one replacement rule. Standard errors use 512 independent sequences, with four answer scores averaged within each sequence. They exclude training-seed uncertainty.

Use [streaming state](post_2/streaming_state.png), [items](post_2/items_carried.png) and [step sizes](post_2/delta_trace.png) as supporting illustrations.

## The sidebar that keeps the ending honest

In the [recall comparison](post_2/recall.png), a rule that never reads the query key gets 25.86%, 33.11%, 50.16% and 100% across four queries. The small Mamba gets 24.48%, 33.07%, 47.14% and 99.09%. Every correct answer is revealed before the next query. Elimination is possible. Similar scores alone cannot tell us whether Mamba used it.

Carry that lesson into [the proposed Post 3 study](post_3/PROTOCOL.md). If a learner responds appropriately, what evidence would reveal how it did so?
