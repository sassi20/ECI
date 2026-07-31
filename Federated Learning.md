http://ichatz.me/Site/FederatedLearningFromTheoryToPracticeToAdvancedTopics

# Lecture 01
## centralized learning 
- all data gather in one place
- procesado en un lugar en especifico
- se entrena un modelo una vez en la suma de lod datasets "traidos"
- beneficios 
    1. Full statistical control. The trainer sees the entire joint distribution at once
    2. Straightforward debugging and reproducibility.
    3. Scales cleanly with compute. Given a unified dataset, throughput is limited only by
    hardware (GPUs/TPUs in one cluster), not by network heterogeneity across clients.
    4. Mature tooling. The entire ML ecosystem (PyTorch, TensorFlow, distributed was built around asumption
- contras
    1. Privacy/security is not guaranteed once data leaves the client
    2. Regulation (GDPR, CCPA, ...) restricts moving data across institutions or borders
    3. Bandwidth and storage cannot keep up as data volume grows
    4. The server itself becomes a bottleneck and the single biggest attack target
    -> 4 es rootcause y 1,2,3 son sintomas 

## from centralize to federated
- cada cliente traineea en local y comparte model parameters
    - se quea con datos raw
    - al ser dif se logran statistically significant res, mas muestras clases y se cubren muchos casos.
- server combines into common model until converge
- uses **agregation functions** 
    - son los metodos para que los pesos de los modelos locales puedan comb con los del global y que les sirva a todos
    - ensuars balanced learning  from diverse data -> influencia coverage, speed, quaality y security

Algoritmos de Optimización:

- FedSGD: Una base ingenua donde se realiza un paso de descenso de gradiente por ronda de comunicación.

- FedAvg (Local SGD): Los clientes realizan varias épocas de entrenamiento local antes de promediar los pesos en el servidor, lo que reduce drásticamente las rondas de comunicación necesarias.


**Mensaje Clave**: El FL intercambia el movimiento de datos por el movimiento de modelos, lo que permite entrenar a gran escala preservando la localidad de los datos



# Lecture 02

## centralized vs federated
Centralized: all n samples get pooled and shuﬄed – C6’s 120 samples become 120 rows in one big
table. What changes once each client’s whole local update becomes one unit to average?
1. Overrepresentation. An equal-vote average lets C6 (120 samples) sway wt+1 exactly as much
as C3 (5,300 samples).
2. Noisier votes from small clients. A gradient from 120 samples has far higher variance than
one from 5,000 – an equal vote trusts both the same.
3. Local overfitting. With few unique samples and several local epochs E, a small client’s model
drifts toward memorizing Dk, not approximating F(w).
4. Sampling mismatch. Selecting K clients uniformly is not the same as sampling n samples
uniformly from the pooled data.
=> All four are the same mistake: treating an update as if it carries the same statistical weight regardless of how much data produced it 

FL adds a second, distinct level:
• Intra-client non-IID. Client k’s own dataset Dk can internally be imbalanced or drifting – the
classic centralized problem, just now living on one device.
• Inter-client non-IID. The distribution Dk is drawn from can diﬀer from client to client – and
from the pooled distribution. This is the FL-specific problem, the subject of the rest of today

## non-IID data hurts: consequences for training
Model bias. Global model skews toward clients with larger or more influential datasets.
- Slower convergence. The global model struggles to reconcile local updates pulling in diﬀerent
directions.
- Reduced accuracy. Performance drops on the subsets of the federation that are underrepresented.
- Harder client selection. Choosing a representative subset of clients each round becomes nontrivial.
- Communication ineﬃciency. More rounds are needed for the same accuracy, raising network
overhead.
- Attack susceptibility. A malicious update looks less like an outlier when honest updates already
disagree.

## non-IID vs Heterogenity
- Non-IIDness: the umbrella term for any violation of the IID assumption across the
federation.
- Heterogeneity: broader still – diﬀerences in data, models, resources, or participation, not
necessarily distributional

## skews
1. Quantity Skew (Sesgo de Cantidad): Ocurre cuando los clientes tienen la misma distribución de datos (la "forma" de los datos es igual), pero la cantidad de muestras varía drásticamente entre ellos.
    - Ejemplo: Un hospital grande con miles de registros frente a una clínica pequeña con solo diez.
    - Impacto: Es el más fácil de manejar; FedAvg lo soluciona ponderando las actualizaciones por el volumen de datos de cada cliente
2. Label Skew (Sesgo de Etiquetas): La distribución de las etiquetas de clase difiere entre los clientes. Es decir, lo que cambia es "qué tipo de datos" tiene cada uno.
    - Ejemplo: En un sistema de cámaras de vigilancia de vida silvestre, una cámara en una llanura verá miles de ñus, mientras que otra en un bosque no verá ninguno.
    - Impacto: Es crítico porque puede reducir la precisión del modelo entre 20 y 35 puntos porcentuales, ya que el promedio de actualizaciones opuestas puede "borrar" la evidencia de clases minoritarias.
3. Attribute Skew (Sesgo de Atributos): También llamado sesgo de características. Los clientes tienen las mismas etiquetas pero los atributos o rasgos de los datos (x) varían.
    - Subtipo importante - Protected Attribute Skew: Un caso especial donde la distribución de un atributo sensible (como género o etnia) varía entre clientes, lo que afecta directamente a la equidad (fairness) del modelo.
    - Ejemplo: Diferentes rangos de presión arterial en hospitales según la demografía de sus pacientes.
4. Modality Skew (Sesgo de Modalidad): Los clientes tienen datos de diferentes modalidades de entrada (texto, imágenes, audio, etc.) en lugar de solo variaciones en la misma modalidad.
    - Ejemplo: Un hospital que aporta radiografías de tórax mientras que otro aporta tomografías computarizadas para resolver la misma tarea diagnóstica.
5. Participation Skew (Sesgo de Participación): A diferencia de los anteriores, este no es una propiedad intrínseca de los datos, sino de la dinámica del entrenamiento. Refleja qué tan a menudo y en qué condiciones participan los clientes.
    - Factores: Incluye la selección estratégica de clientes por parte del servidor o el abandono (dropout) de clientes debido a fallos de red o batería baja


# Lecture 03

## PSI driven clustering
- reasons why it works
    1. Quantifying the right thing. PSI was built (in credit
    scoring) to detect distributional drift. The non-IID
    problem in FL is distributional drift. Per-class terms
    make divergence attributable.
    2. Acting before gradients. CFL splits clients by
    similarity of updates; FedSoft optimizes a soft
    mixture — both tangle clustering with optimization
    dynamics. Clust-PSI-PFL clusters on label
    histograms, before any update is produced.
    3. Cluster-local data is near-IID. Once grouped by
    PSI signature, the cluster-local mini-federation looks
    IID — vanilla FedAvg suﬃces, no per-method tuning
    required.
- limittion:
    1. No built-in privacy mechanism yet. Label-count sharing could leak information; MPC-based secure aggregation adds only runtime/communication overhead (no accuracy cost), while DP may trade accuracy for privacy budget ϵ.
    2. Scoped to label skew. PSI features are class-frequency based; attribute skew or quantity imbalance are not explicitly modeled – clusters may be suboptimal when labels are balanced but attributes/volumes diﬀer.
    3. Small-client noise. Clients with very few samples can have noisy PSI signatures; mitigations include down-weighting or using ni as an auxiliary clustering feature.


## Three stages: quantify → cluster → select
- quantify -> each client shares label histograam
- clusterisamos por similar clients
- selecteamos -> Pick top-J clusters by avg. loss →top-z clients per cluster by individual loss.
- justifying design choices:
    - Clustering choice. A grid search over OPTICS, DBSCAN, and k-medoids (maximizing silhouette score, requiring ≥70% of clients assigned) found OPTICS on P(y) (label distribution) to work best – clustering on P(X |y) (feature-given-label) underperformed and sometimes failed the coverage constraint entirely.
    - Privacy note. Sharing label histograms can be vulnerable to inference attacks; DP noise on ounts or secure aggregation could mitigate this with minimal eﬀect on clustering quality – left to future work, as in Clust-PSI-PFL.


# Lecture 04

## fairness == overloaded word
- individual (client level)
    “Is each participating client treated well?”
    • Performance distribution — uniform accuracy across clients.
    • Selection — under-represented clients get to participate.
    • Contribution — payoﬀ proportional to contribution.
    • Regret / expectation — equitable waiting time for payoﬀ.
    Protects the sustainability of the federation.
- group level
    “Is each demographic group treated well?”
    • Good-intent fairness — reduce performance variance across groups;
    do not sacrifice any group.
    • Group fairness — minimise disparity in decisions across groups defined
    by a protected attribute A.
    Protects the people the model is applied to.

=> A model satisfying an individual-fairness criterion need not satisfy any group-fairness criterion, or vice versa. Most FL fairness papers optimise the left column; today we optimise the right.

- where do es it enter?
    - performace -> optimization 

## Key Fairness Metrics:

    - Demographic Parity (DP): Aims for equal positive prediction rates across groups.
    - Equal Opportunity Difference (EOD): Measures the gap in True Positive Rates (TPR).
    - Average Odds (AO): The primary target, averaging disparity in both TPR and False Positive Rates (FPR).

- The Trap of Accuracy: Aggregate accuracy can hide extreme group-level disparities; a model might have similar accuracy for all groups while its actual decisions (TPR) are wildly off.

- FairChoice Algorithm: A multi-pronged approach to fairness that uses Order-based local debiasing (interleaving group samples in the training order) and fairness-guided client selection at the server. It can reduce disparity by up to 80% without sacrificing global accuracy.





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