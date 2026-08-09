# Take home messages 


## Lecture 01

1. FL trades data movement for model movement: clients compute locally, the server
only ever sees weights – but that shifts the deployment cost, it does not
automatically guarantee privacy

2. FL has many faces: cross-device vs. cross-silo, hierarchical vs. vertical – the right
architecture depends on client population and trust model

3. FedAvg is FedSGD plus local computation. Setting E=1,B=∞recovers classic
federated (large-batch) SGD; E>1 and/or B<∞trade extra client-side computation
for far fewer communication rounds

4. The speedups are real but conditional. They are large under IID data and shrink –
sometimes sharply – as local computation is pushed too far

5. Only w ever crosses the network, in the broadcast and in the upload – a necessary
but not suﬃcient condition for privacy, as we will revisit this week.

## Lecture 02

1. Quantity skew is handled by the nk/n weights already inside FedAvg. It is the easy skew.

2. Label skew is diﬀerent in kind: clients optimise diﬀerent objectives, so their minimisers disagree and the average of disagreeing updates is not a good update.

3. Missing and rare labels create one-sided, systematic gradients. Averaging cannot cancel a systematic bias — we watched +1.152 become +0.002.

4. Severity is measurable (HD, JSD) and predicts drift (r = 0.924). Degradation is non-linear: cliﬀs at HD ≈0.5 and 0.75.

5. FedProx adds µ 2 ∥w−wt ∥2 locally, cutting drift by ≈60% at one line of code. It is a partial fix, and it knows it.

## Lecture 03 

1. Personalization (Clust-PSI-PFL): clustering clients by PSI signature and training one model per cluster turns non-IID data from a liability into a source of structure – up to 18% higher accuracy and 37% better fairness, with no penalty when data is already IID.

2. Selection (FedLECC): not all clients are equally valuable each round; clustering + loss-based cherry-picking finds the clients whose data most improves the global model, cutting communication by up to 50% while raising accuracy – the practical face of the Personal Data Economy.

3. Both rely on the same building block: a lightweight, privacy-conscious non-IID/similarity
metric computed from label histograms (PSI or Hellinger distance) plus classic clustering
(K-means++, OPTICS).

## Lecture 04

1. Name your fairness. Client-level fairness (performance distribution, selection, contribution) and group-level fairness(good-intent, group) are diﬀerent objectives with diﬀerent beneficiaries. FL literature defaults to the former;regulation cares about the latter. Neither implies the other.
2. Report three metrics, optimise one, always show accuracy. DP, EOD and AO disagree by construction when base rates diﬀer, and a constant predictor scores perfectly on all three. A fairness number without an accuracy number is not evidence.
3. Non-IID data is a fairness problem, not only an accuracy problem. Protected attribute skew hands the model to whichever device holds the most data; label skew does the same by a diﬀerent route. Quantify with HD, keep the two skew axes orthogonal, publish K alongside α.
4. Client selection is a surprisingly powerful fairness lever. FairChoice cuts disparity by up to 82% under protected attribute skew and up to 44% under label skew, with no accuracy penalty, disclosing only a loss, a fairness scalar and a count per device per round.