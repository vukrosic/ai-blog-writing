arXiv:2412.06464v3 [cs.CL] 6 Mar 2025
Published as a conference paper at ICLR 2025 GATED DELTA NETWORKS
:
IMPROVING
MAMBA
2 WITH
DELTA
RULE
Songlin Yang
∗
MIT CSAIL
yangsl66@mit.edu
Jan Kautz
NVIDIA
jkautz@nvidia.com
Ali Hatamizadeh
⋆
NVIDIA
ahatamizadeh@nvidia.com
ABSTRACT
Linear Transformers have gained attention as efficient alternatives to standard
Transformers, but their performance in retrieval and long-context tasks has been
limited. To address these limitations, recent work has explored two distinct mechanisms: gating for adaptive memory control and the delta update rule for precise memory modifications. We observe that these mechanisms are complementary—gating enables rapid memory erasure while the delta rule facilitates targeted
updates. Building on this insight, we introduce the gated delta rule and develop a
parallel training algorithm optimized for modern hardware. Our proposed architecture, Gated DeltaNet, consistently surpasses existing models like Mamba2 and
DeltaNet across multiple benchmarks, including language modeling, commonsense reasoning, in-context retrieval, length extrapolation, and long-context understanding. We further enhance performance by developing hybrid architectures
that combine Gated DeltaNet layers with sliding window attention or Mamba2 layers, achieving both improved training efficiency and superior task performance.
Code: https://github.com/NVlabs/GatedDeltaNet
1 INTRODUCTION
The Transformer architecture has significantly advanced the capabilities of Large Language Models
(LLMs), showcasing exceptional performance across a wide range of tasks due to its effective attention mechanism. This mechanism excels in precise sequence modeling and leverages the parallel
processing capabilities of modern GPUs during training. However, the self-attention component
scales quadratically with sequence length, leading to substantial computational demands that pose
challenges for both training and inference.
To mitigate these issues, researchers have explored alternatives such as linear Transformers (Katharopoulos et al., 2020a), which replace traditional softmax-based attention with kernelized
dot-product-based linear attention, substantially reducing memory requirements during inference
by reframing as a linear RNN with matrix-valued states. While early versions of linear Transformers underperformed in language modeling tasks compared to standard Transformers, recent
enhancements—such as incorporating data-dependent gating mechanisms akin to those in LSTMs,
exemplified by models like GLA (Yang et al.
, 2024a) and Mamba2 (Dao & Gu
, 2024a)—have
shown promising improvements. However, challenges persist in managing information over long
sequences, particularly for in-context retrieval tasks where traditional Transformers maintain their
advantage (Arora et al.
, 2023a
; 2024a
; Jelassi et al.
, 2024
; Wen et al.
, 2024
; Akyürek et al.
, 2024).
This phenomenon is not surprising: linear Transformers can be interpreted as implementing an
outer-product-based key-value association memory, reminiscent of tensor product representation (Smolensky, 1990). However, the number of orthogonal key-value pairs they can store is bounded by
the model’s dimensionality. When the sequence length exceeds this dimension, “memory collisions“
become inevitable, hindering exact retrieval (Schlag et al.
, 2021a).
Mamba2 addresses this limitation by introducing a simple gated update rule,
S
t
=
α
t
S
t
−
1
+
v
t
k
⊺t
,
which uniformly decays all key-value associations at each time step by a dynamic ratio,
α
t
∈ (0
, 1)
.
∗Equation contribution. Work done during SY’s internship at NVIDIA. 1
Published as a conference paper at ICLR 2025
However, this approach does not account for the varying importance of different key-value associations, potentially leading to inefficient memory utilization. If the model needs to forget a specific
key-value association, all key-value associations are equally forgotten, making the process less targeted and efficient.
In contrast, the linear Transformer with the delta rule (Widrow et al., 1960), known as DeltaNet
(Schlag et al., 2021a; Yang et al., 2024b), selectively updates memory by (softly) replacing an old
key-value pair with the incoming one in a sequential manner. This method has demonstrated impressive performance in synthetic benchmarks for in-context retrieval. However, since this process
only modifies a single key-value pair at a time, the model lacks the ability to rapidly clear outdated
or irrelevant information, especially during context switches where previous data needs to be erased.
Consequently, DeltaNet has been found to perform moderately on real-world tasks (Yang et al.,
2024b), likely due to the absence of a robust memory-clearing mechanism.
Recognizing the complementary advantages of the gated update rule and the delta rule in memory
management, we propose the gated delta rule, a simple and intuitive mechanism that combines both
approaches. This unified rule enables flexible memory control: it can promptly clear memory by
setting αt → 0, while selectively updating specific content without affecting other information by
setting αt → 1 (effectively switching to the pure delta rule).
The remaining challenge lies in implementing the gated delta rule in a hardware-efficient manner.
Building upon Yang et al. (2024b)’s efficient algorithm that parallelizes the delta rule computation
using the WY representation (Bischof & Loan, 1985), we carefully extend their approach to incorporate the gating terms. Our extension preserves the benefits of chunkwise parallelism (Hua et al.,
2022b; Sun et al., 2023a; Yang et al., 2024a;b), enabling hardware-efficient training.
Our resulting architecture, Gated DeltaNet, consistently outperforms both Mamba2 and DeltaNet
across a comprehensive suite of benchmarks, including language modeling, commonsense reasoning, in-context retrieval, length extrapolation, and long-context understanding. Building on these
results, we also develop hybrid architectures that strategically combine Gated DeltaNet layers with
sliding window attention or Mamba2 layers, further enhancing both training efficiency and model
performance.
2 PRELIMINARY
2.1 MAMBA2: LINEAR ATTENTION WITH DECAY
It is known that the linear transformer (Katharopoulos et al., 2020b) can be formulated as the following linear recurrence when excluding normalization and query/key activations:
St = St−1 + vtk
⊺
t ∈ R
dv×dk
, ot = Stqt ∈ R
dv
where dk and dv represent the (head) dimensions for query/key and value, respectively. By expanding the recurrence, we can express it in both vector form (left) and matrix form (right) as follows:
ot =
Xt
i=1
(vik
⊺
i
)qt =
Xt
i=1
vi(k
⊺
i
qt) ∈ R
dv
, O = (QK⊺ ⊙ M)V ∈ R
L×dv
where L is the sequence length, and M ∈ R
L×L is the causal mask defined by Mij = 0 when i < j,
and 1 otherwise.
However, this vanilla linear attention underperforms Transformers in language modeling by a large
margin. To address this, it is common to add a decay term to forget historical information. Here we
take Mamba2 (Dao & Gu, 2024a) as an example, which can be represented by the following linear
recurrence (up to specific parameterization):
St = αtSt−1 + vtk
⊺
t
, ot = Stqt
where αt ∈ (0, 1) is a data-dependent scalar-valued decay term that varies with t. Define the cumulative decay product γj =
Qj
i=1 αi
, and by expanding the recurrence, we can express the result in
both a vector form (left) and a matrix parallel form (right):
ot =
Xt
i=1

γt
γi
vik
⊺
i

qt =
Xt
i=1
vi

γt
γi
k
⊺
i
qt

, O = ((QK⊺
) ⊙ Γ) V
2
Published as a conference paper at ICLR 2025
Here, Γ ∈ R
L×L is a decay-aware causal mask where Γij =
γi
γj
if i ≥ j and Γij = 0 otherwise.
The equivalence between these parallel and recurrent forms is also referred to as the state space
duality (SSD) described in Dao & Gu (2024a). This recurrence structure appears in several other
architectures including Gated RFA (Peng et al., 2021), xLSTM (Beck et al., 2024), and Gated RetNet
(Sun et al., 2024b). When γt is data-independent, the formulation reduces to RetNet (Sun et al.,
2023a) and Lightning-Attention (Qin et al., 2024a). Furthermore, if γt is extended to be matrixvalued rather than scalar-valued, efficient training algorithms remain possible when parameterized
with an outer-product structure, as demonstrated by Yang et al. (2024a) and used by Yang et al.
(2024a); Peng et al. (2024); Qin et al. (2024b); Zhang et al. (2024); Chou et al. (2024); He et al.
(2025); Lu et al. (2025).
Chunkwise training However, both the recurrent and parallel forms are not ideal for efficient
training (Hua et al., 2022b; Yang et al., 2024a), which motivates the use of the chunkwise parallel
form (Hua et al., 2022b; Sun et al., 2023a) for hardware-efficient, linear-time training, as introduced
below. To summarize, the chunkwise parallel form splits inputs and outputs into several chunks of
size C, and computes outputs for each chunk based on the final state of the previous chunk and the
query/key/value blocks of the current chunk. Following the notation of Sun et al. (2023b); Yang
et al. (2024a;b), we take the query block, q, as an example. We denote Q[t]
:= qtC+1:(t+1)C+1 as
the query block for chunk t, and q
r
[t]
:= qtC+r as the r-th query within chunk t. The initial state of
chunk t is defined as S[t]
:= S
0
[t] = S
C
[t−1]. By partially expanding the recurrence, we have
S
r
[t] = S[t] +
Xr
i=1
v
i
[t]k
i⊺
[t]
∈ R
dv×dk
, o
r
[t] = S
r
[t]
q
r
[t] = S[t]q
r
[t] +
Xr
i=1
v
i
[t]

k
i⊺
[t]
q
r
[t]

∈ R
dv
Equivalently, in matrix form:
S[t+1] = S[t] + V[t]K
⊺
[t]
∈ R
dv×dk
, O[t] = Q[t]S
⊺
[t] +

Q[t]K
⊺
[t] ⊙ M

V[t] ∈ R
C×dv
where M ∈ R
C×C is the causal mask. The above equations are rich in matrix multiplications
(matmuls), allowing for tensor-core-based hardware optimization. This chunkwise algorithm could
be easily extended to linear attention with decay:
S[t+1] =
−→S[t] + V
⊺
[t]
−−→K[t] ∈ R
dv×dk
, O[t] =
←−−Q[t]S
⊺
[t] +

Q[t]K
⊺
[t] ⊙ Γ[t]

V[t] ∈ R
C×dv
(1)
where (Γ[t])ij =
γ
i
[t]
γ
j
[t]
, γ
j
[t] =
QtC+j
j=tC+1 αj .
1 Here we use the left arrow (←−· ) or the right arrow (−→· )
to denote a variable decaying to the first position and the last position of each chunk, respectively,
←−
q
r
[t] = γ
r
[t]q
r
[t]
decaying each vector to the first position of chunk t
−→
k
r
[t] =
γ
C
[t]
γ
r
[t]
k
r
[t]
decaying each vector to the last position of chunk t
−→S[t] = γ
C
[t]S[t] decaying the state matrix over the entire chunk t (2)
and likewise for other variables (e.g., −→v ). The SSD decomposition algorithm introduced in Mamba2
is largely equivalent to this chunkwise algorithm. For a more generalized approach, Yang et al.
(2024a) proposed an extended chunkwise algorithm for linear attention that incorporates finegrained decay mechanisms.
2.2 DELTA NETWORKS: LINEAR ATTENTION WITH DELTA RULE
The delta update rule (Widrow et al., 1960; Schlag et al., 2021b) dynamically erases the value (v
old
t
)
associated with the current input key (kt) and writes a new value (v
new
t
), which is a linear combination of the current input value and the old value based on the “writing strength” βt ∈ (0, 1).
2
St = St−1 − (St−1kt)
| {z }
v
old
t
k
⊺
t + (βtvt + (1 − βt)St−1kt))
| {z }
v
new
t
k
⊺
t = St−1 (I − βtktk
⊺
t
) + βtvtk
⊺
t
1Here we slightly abuse the notation of γ to denote the cumulative product for each chunk (starting with the
first position of each chunk separately) instead of the entire sequence.
2
It is possible to set βt ∈ (0, 2) to allow negative eigenvalue to unlock the state tracking abilities of DeltaNet
(Grazzi et al., 2024; Siems et al., 2025).
3
Published as a conference paper at ICLR 2025
As shown above, DeltaNet implements a first-order linear recurrence with generalized Householder
transition matrices (I − βtktk
⊺
t
). Despite demonstrating superior associative recall and language
modeling performance (Schlag et al., 2021a), DeltaNet received limited attention due to computational inefficiency until Yang et al. (2024b) introduced a hardware-efficient chunkwise training
algorithm, as detailed below.
Chunkwise parallel form. By partially expanding the recurrence, we have
S
r
[t] = S[t]
 Yr
i=1
I − β
i
[t]k
i
[t]k
i⊺
[t]
!
| {z }
:=Pr
[t]
+
Xr
i=1

β
i
[t]v
i
[t]k
i⊺
[t]
Yr
j=i+1

I − β
j
[t]
k
j
[t]
k
j⊺
[t]



| {z }
:=Hr
[t]
(3)
where P
j
[t]
involves cumulative products of generalized Householder matrices, which could be optimized by the classical WY representation (Bischof & Loan, 1985):
P
r
[t] = I −
Xr
i=1
wi
[t]k
i⊺
[t]
∈ R
dk×dk wr
[t] = β
r
[t]

k
r
[t] −
Xr−1
i=1

wi
[t]
(k
i⊺
[t]
k
r
[t]
)

!
∈ R
dk
(4)
Likewise, Hr
[t]
could be represented as:
Hr
[t] =
Xr
i=1
u
i
[t]k
i⊺
[t]
∈ R
dv×dk u
r
[t] = β
r
[t]

v
r
[t] −
Xr−1
i=1

u
i
[t]
(k
i⊺
[t]
k
r
[t]
)

!
∈ R
dv
(5)
and in matrix form: P[t] = I − W⊤
[t]K[t] ∈ R
dk×dk , H[t] = U⊤
[t]K[t] ∈ R
dv×dk . By using the UT
transform (Joffrain et al., 2006), we can further write W and U in matrix form:
T[t] =
h
I + strictLower 
diag(β[t])K[t]K
⊺
[t]
i−1
diag
β[t]

∈ R
C×C (6)
W[t] = T[t]K[t] ∈ R
C×dk
, U[t] = T[t]V[t] ∈ R
C×dv
(7)
Substituting these back into Eq. 3 yields a hardware-efficient chunkwise algorithm for DeltaNet that
leverages matmuls, enabling tensor core based GPU optimization:
S[t+1] = S[t]P[t] + H[t] = S[t] +

U[t] − W[t]S
⊺
[t]
⊺
K[t] ∈ R
dv×dk
(8)
O[t] = Q[t]S
⊺
[t] + (Q[t]K
⊺
[t] ⊙ M)

U[t] − W[t]S
⊺
[t]

∈ R
C×dv
(9)
3 GATED DELTA NETWORKS
3.1 FORMULATION: GATED DELTA RULE
The proposed gated delta rule is simple yet effective:
St = St−1 (αt(I − βtktk
⊺
t
)) + βtvtk
⊺
t
(10)
where the data-dependent gating term αt ∈ (0, 1) controls state decay. This formulation unifies the
advantages of both gating mechanisms and the delta rule: the gating term enables adaptive memory
management, while the delta update structure facilitates effective key-value association learning.
We present a formal analysis of the gated delta rule through the lens of the online learning framework
introduced by Liu et al. (2024). In this framework, recurrent state updates emerge as closed-form
solutions to an online learning problem, as shown in Table 1. Recent linear RNN architectures typically incorporate a regularization term in their online learning objective to prevent state divergence
from previous values, thereby enabling memory retention. However, this retention mechanism becomes problematic when the state becomes saturated with information. In such cases, each state
would encode a superposition of multiple information pieces, making precise retrieval challenging.
To address this limitation, Mamba2 and Gated DeltaNet introduce an adaptive scaling factor αt that
relaxes the regularization term, allowing controlled deviations between St and St−1. This modification enables dynamic memory management through selective forgetting, which could be useful in
filtering out irrelevant information (see §3.2).
4
Published as a conference paper at ICLR 2025
Table 1: Comparison of different linear RNN models and their corresponding online learning objectives using
the framework from Liu et al. (2024). For convenience, we simplify Longhorn’s vector-valued β to scalar β.
Method Online Learning Objective Online Update
LA kSt − St−1k
2
F − 2hStkt, vti St = St−1 + vtk
T
t
Mamba2 kSt − αtSt−1k
2
F − 2hStkt, vti St = αtSt−1 + vtk
T
t
Longhorn kSt − St−1k
2
F − βtkStkt − vtk
2 St = St−1(I − ǫktk
T
t
) + ǫtvtk
T
t
, ǫt =
βt
1 + βtk⊤
t kt
DeltaNet kSt − St−1k
2
F − 2hStkt, βt (vt − St−1kt)i St = St−1(I − βtktk
T
t
) + βtvtk
T
t
Gated DeltaNet kSt − αtSt−1k
2
F − 2hStkt, βt (vt − αtSt−1kt)i St = St−1

αt(I − βtktk
T
t
)

+ βtvtk
T
t
Table 2: Zero-shot performance comparison on S-NIAH benchmark suite for 1.3B models (see §4 for setups)
S-NIAH-1 S-NIAH-2 S-NIAH-3
(pass-key retrieval) (number in haystack) (uuid in haystack)
Model 1K 2K 4K 8K 1K 2K 4K 8K 1K 2K 4K
DeltaNet 97.4 96.8 99.0 98.8 98.4 45.6 18.6 14.4 85.2 47.0 22.4
Mamba2 99.2 98.8 65.4 30.4 99.4 98.8 56.2 17.0 64.4 47.6 4.6
Gated DeltaNet 98.4 88.4 91.4 91.8 100.0 99.8 92.2 29.6 86.6 84.2 27.6
On the other hand, Linear Attention (LA) and Mamba2 use a simple negative inner-product loss
-hStkt, vti, while Longhorn (Liu et al., 2024) uses a more expressive online regression objective
kStkt − vtk
2
for better modeling of key-value associations. The resulting Longhorn’s update rule
closely resembles the delta update rule, 3
suggesting the superiority of the (gated) delta rule over
Mamba2 in in-context associative recall.
From the perspective of fast weight programming (Irie et al., 2022a) and test-time training (Sun et al.,
2024a) and regression (Wang et al., 2025), the hidden state S can be interpreted as a (fast) weight
matrix, with the delta rule optimizing the online regression objective L(St) = 1
2
kStkt − vtk
2 via
test-time stochastic gradient descent (SGD):
St+1 = St − βt∇L(St) = St − βt(Stkt − vt)k
⊺
t = St (I − βtktk
⊺
t
) + βtvtk
⊺
t
where βt represents the (adaptive) learning rate. From this perspective, the gated delta rule can be
viewed as incorporating an adaptive weight decay term αt into the SGD update, a technique widely
used in deep learning (Krogh & Hertz, 1991; Andriushchenko et al., 2023). Concurrently, Titans
(Behrouz et al., 2024) demonstrated the effectiveness of incorporating weight decay mechanisms in
RNN test-time SGD updates.
3.2 CASE STUDY: SINGLE NEEDLE IN A HAYSTACK (S-NIAH)
To better understand the complementary strength between the delta rule and the gated rule, we
present a case study on the Single Needle-In-A-Haystack (S-NIAH) benchmark suite from RULER
(Hsieh et al., 2024), where a key-value pair acts as a needle in the haystack (context) and the model
must recall the value when given the key. Table 2 presents the results and we draw three main
observations:
Decay hurts memory retention. In the simplest S-NIAH-1 setting with repeated synthetic context, models memorize minimal information, testing long-term retention. DeltaNet achieves nearperfect performance across all sequence lengths. Mamba2 degrades significantly beyond 2K sequences since it decays historical information too quickly, while Gated DeltaNet’s degradation is
less severe thanks to the use of delta rule.
Gating facilitates filtering. In S-NIAH-2/3 with real-world-essay context, models store all potentially relevant information, testing efficient memory management. With fixed state size, lack
of clearance causes memory collision—information becomes superimposed and indistinguishable.
DeltaNet’s performance drops significantly at longer sequences due to poor memory clearance.
Mamba2 and Gated DeltaNet maintain better performance through gating mechanisms that filter
irrelevant information.
3The theoretical distinction lies in the optimization approach: Longhorn uses implicit online learning (Kulis
& Bartlett, 2010) to derive closed-form globally optimal updates, while DeltaNet optimizes the same objective
through one-step explicit gradient descent, as noted by Liu et al. (2024).
5
Published as a conference paper at ICLR 2025
Delta rule helps memorization. In S-NIAH-3, values change from numbers to UUIDs, testing
complex pattern memorization. Mamba2’s performance drops quickly, while Gated DeltaNet performs better, verifying that the delta rule indeed has better memorization ability.
3.3 ALGORITHM: HARDWARE-EFFICIENT CHUNKWISE TRAINING
In this subsection, we derive a hardware-efficient chunkwise algorithm for training Gated DeltaNet.
By partially expanding the recurrence in Eq. 10, we have
S
r
[t] = S[t]
 Yr
i=1
α
i
[t]

I − β
i
[t]k
i
[t]k
i⊺
[t]

!
| {z }
:=Fr
[t]
+
Xr
i=1

β
i
[t]v
i
[t]k
i⊺
[t]
Yr
j=i+1
α
j
[t]

I − β
j
[t]
k
j
[t]
k
j⊺
[t]



| {z }
:=Gr
[t]
It is easy to see that Fr
[t] = γ
r
[t]P
r
[t] =
←−P
r
[t]. As for Gr
[t]
, we adapt Eq. 5 as follows,
Gr
[t] =
Xr
i=1
γ
r
[t]
γ
i
[t]
u˜
i
[t]k
i⊺
[t]
∈ R
dv×dk u˜
r
[t] = β
r
[t]

v
r
[t] −
Xr−1
i=1
u˜
i
[t]
(
γ
r
[t]
γ
i
[t]
k
i⊺
[t]
k
r
[t]
)
!! ∈ R
dv
(see §A for a proof). By UT transform, we have the matrix form:
Ug[t] =
h
I + strictLower 
diag
β[t]

(Γ[t] ⊙ K[t]K
⊺
[t]
)
i−1
diag
β[t]

V[t] ∈ R
C×dv
Similar to how Mamba2 extends linear attention (Eq. 1), we can adapt DeltaNet’s chunkwise algorithm (Eq. 8-9) for Gated DeltaNet to enable hardware-efficient training as follows:
S[t+1] =
−→S[t] +

Ug[t] −
←−− W[t]S
⊺
[t]
⊺ −−→K[t] ∈ R
dv×dk
O[t] =
←−−Q[t]S
⊺
[t] + (Q[t]K
⊺
[t] ⊙ M)

Ug[t] −
←−− W[t]S
⊺
[t]

∈ R
C×dv
where ←−
q
r
[t] = γ
r
[t]
q
r
[t]
,
←−−
wr
[t] = γ
r
[t]wr
[t]
,
−→k
r
[t] =
γ
C
[t]
γ
r
[t]
k
r
[t]
, and
−→S[t] = γ
C
[t]
S[t]
like we defined in Eq. 2.
3.4 GATED DELTA NETWORKS AND HYBRID MODELS
Token mixer block. The basic Gated DeltaNet follows Llama’s macro architecture, stacking token mixer layers with SwiGLU MLP layers, but replaces self-attention with gated delta rule token
mixing. Fig. 1 (right) shows its block design. For the gated delta rule (Eq. 10), queries, keys and
values {q, k, v} are generated through linear projection, short convolution and SiLU, with L2 normalization applied to q, k for training stability. α, β use linear projection only.4 Following Sun et al.
(2023a), the output is processed through normalization and gating before applying output projection.
Hybrid models. Linear transformers have limitations in modeling local shifts and comparisons,
and their fixed state size makes it hard for retrieval tasks (Arora et al., 2024a). Following recent
hybrid architectures like Griffin (De et al., 2024) and Samba (Ren et al., 2024), we combine linear
recurrent layers with sliding window attention (SWA), resulting in GatedDeltaNet-H1. We also stack
Mamba2, GatedDeltaNet and SWA, resulting in GatedDeltaNet-H2.
4 EXPERIMENTS
Setup Our experiments encompass a comprehensive comparison of recent state-of-the-art architectures, including pure Transformer models, RNN-based approaches, and hybrid architectures. We
evaluate against the following baselines: RetNet (Sun et al., 2023a), HGRN2 (Qin et al., 2024b),
Mamba (Gu & Dao, 2023), Mamba2 (Dao & Gu, 2024b), Samba (Ren et al., 2024), and DeltaNet
(Yang et al., 2024b). For fair comparison, all models are trained under identical conditions with
1.3B parameters on 100B tokens sampled from the FineWeb-Edu dataset (Penedo et al., 2024). We
use the AdamW optimizer with a peak learning rate of 4e-4, weight decay of 0.1, and gradient clipping of 1.0. The learning rate follows a cosine annealing schedule with a 1B token warm-up period
4We use Mamba2’s parameterization for α but omit it for brevity.
6
Published as a conference paper at ICLR 2025
N×
Gated DeltaNet
MLP
SWA
MLP
Outputs
Gated DeltaNet-H2Gated DeltaNet-H1
Mamba2
MLP
Gated DeltaNet
MLP
SWA
MLP
Outputs
Block Design
Gated Delta Rule
Inputs
Linear
Conv
v
Linear
Conv
L2
k
Linear
Conv
L2
q
Lin. Lin.
α β
Linear
Norm
Linear
Outputs
Figure 1: Visualization of the (hybrid) architecture and block design of Gated DeltaNet models. Gated
DeltaNet-H1 and H2 use Gated DeltaNet + SWA and Mamba2 + Gated DeltaNet + SWA patterns, respectively. In the block design, query/key paths consist of linear proj., shortconv., SiLU and L2 norm; value path
includes linear proj., shortconv. and SiLU; alpha/beta use linear proj.; and output gate applies linear proj. with
SiLU.
Model Wiki. LMB. LMB. PIQA Hella. Wino. ARC-e ARC-c SIQA BoolQ Avg.
ppl ↓ ppl ↓ acc ↑ acc ↑ acc_n ↑ acc ↑ acc ↑ acc_n ↑ acc ↑ acc ↑
Recurrent models
RetNet 19.08 17.27 40.52 70.07 49.16 54.14 67.34 33.78 40.78 60.39 52.02
HGRN2 19.10 17.69 39.54 70.45 49.53 52.80 69.40 35.32 40.63 56.66 51.79
Mamba 17.92 15.06 43.98 71.32 52.91 52.95 69.52 35.40 37.76 61.13 53.12
Mamba2 16.56 12.56 45.66 71.87 55.67 55.24 72.47 37.88 40.20 60.13 54.89
DeltaNet 17.71 16.88 42.46 70.72 50.93 53.35 68.47 35.66 40.22 55.29 52.14
Gated DeltaNet 16.42 12.17 46.65 72.25 55.76 57.45 71.21 38.39 40.63 60.24 55.32
Attention or hybrid models
Transformer++ 18.53 18.32 42.60 70.02 50.23 53.51 68.83 35.10 40.66 57.09 52.25
Samba 16.13 13.29 44.94 70.94 53.42 55.56 68.81 36.17 39.96 62.11 54.00
Gated DeltaNet-H1 16.07 12.12 47.73 72.57 56.53 58.40 71.75 40.10 41.40 63.21 56.40
Gated DeltaNet-H2 15.91 12.55 48.76 72.19 56.88 57.77 71.33 39.07 41.91 61.55 56.18
Table 3: Performance comparison on language modeling and zero-shot common-sense reasoning.
and batch size of 0.5M tokens. All models employ the Llama2 tokenizer with a vocabulary size of
32,000. For sequence modeling, we set the training length to 4K tokens, with Samba and our hybrid
models using a sliding window size of 2K. See § B.1 for evaluation settings and § B.2 for ablation
studies.
Models SWDE SQD FDA TQA NQ Drop Avg
Recurrent models
RetNet 14.0 28.5 7.0 54.4 16.2 17.3 22.9
HGRN2 8.3 25.3 4.8 51.2 14.2 16.9 20.1
Mamba 9.8 25.8 3.7 54.3 14.9 17.4 21.0
Mamba2 19.1 33.6 25.3 61.0 20.8 19.2 29.8
DeltaNet 17.9 30.9 18.4 53.9 17.3 18.6 26.2
Gated DeltaNet 25.4 34.8 23.7 60.0 20.0 19.8 30.6
Attention or hybrid models
Transformer++ 29.5 38.0 52.2 58.3 22.5 21.6 37.0
Samba 33.0 39.2 50.5 57.7 23.5 20.2 37.3
Gated DeltaNet-H1 35.6 39.7 52.0 60.1 24.6 22.2 39.0
Gated DeltaNet-H2 38.2 40.4 50.7 63.3 24.8 23.3 40.1
Table 4: Accuracy on recall-world retrieval tasks with input
truncated to 2K tokens. SQD: SQUADE. TQA: Trivial QA.
Common-sense reasoning In Table 3,
we present the language modeling perplexity and zero-shot accuracy on commonsense reasoning benchmarks for models
with 400M and 1.3B parameters. Gated
DeltaNet consistently outperforms other
linear models, including RetNet, HGRN2,
Mamba, Mamba2, and DeltaNet, at both
scales. As expected, the hybrid variant further enhances performance.
In-context retrieval on real-world data
Table 4 presents results on real-world
recall-intensive tasks used by Arora et al.
(2024b). As expected, linear recurrent
models show a significant performance
7
Published as a conference paper at ICLR 2025
gap compared to Transformers, while hybrid models combining linear recurrence and attention outperform pure attention models in retrieval tasks.
For pure recurrent models, despite DeltaNet’s superior performance on synthetic in-context retrieval
tasks (Yang et al., 2024b), its real-world retrieval performance lags behind Mamba2, consistent
with our observations in S-NIAH-2 and S-NIAH-3 (Table 2). Gated DeltaNet outperforms both
DeltaNet and Mamba2 thanks to its gated delta rule, though the improvement margin is smaller
than in Table 2. We attribute this reduced performance gap to instruction-unaligned small language
models being prone to repetition errors, which are the primary source of errors in these tasks (cf.
Arora et al. (2024b, Appendix E)). Since this issue is largely independent of the update rule choice,
the performance differences between models are less pronounced compared to Table 2.
4k 8k 14k 20k
6
7
8
9
Perplexity
GovReport
4k 8k 14k 20k
14
16
18
QMSum
4k 8k 20k
16
18
20
NarrativeQA
4k 8k 14k 20k
14
16
18
20
Length
Perplexity
Qasper
4k 8k 14k 20k
5
10
15
20
Length
CodeParrot
4k 8k 14k 20k
13
14
15
Length
PG19
Mamba1 DeltaNet Mamba2 Samba
GatedDeltaNet GatedDeltaNet-H1 GatedDeltaNet-H2
Figure 2: Length extrapolation on six long benchmarks.
Length extrapolation on long sequences. As shown in Fig.2, we evaluate the models’ capacity to
extrapolate to sequences of up to 20K tokens across six long-context benchmarks. Gated DeltaNet
achieves the lowest overall perplexity across tasks among RNN models. While we observe mixed
results in length extrapolation, Gated DeltaNet exhibits relatively more robust performance, suggesting better memory management. The hybrid models further improve upon this by leveraging
attention for local context modeling, which reduces the memory management burden on their recurrent components. Future work will explore these models’ capabilities on even longer sequences.
Long context understanding As demonstrated in Table 5, we evaluated the models’ performance
on LongBench (Bai et al., 2023). In recurrent models, Gated DeltaNet shows consistent advantages,
especially in single-doc QA, few-shot in-context learning, and Code tasks, demonstrating its superior
capabilities in retrieval, in-context learning, and state tracking, respectively.
Throughput Comparison. The training throughput comparison across different models is presented in Fig. 3. As our analysis shows, the proposed gated delta rule introduces only marginal
overhead compared to the original delta rule, with Gated DeltaNet achieving essentially the same
throughput as DeltaNet. Both are slightly slower than Mamba2 (2-3K tokens/sec) due to their more
expressive transition matrices.
The Transformer++ achieves the best performance in the 2K context window domain, thanks to the
highly optimized Flash-Attention-2 kernel (Dao, 2023). Consequently, hybrid approaches combining 2K window-size SWA attention with other token mixers demonstrate higher throughput than
8
Published as a conference paper at ICLR 2025
Single-Doc QA Multi-Doc QA Summarization Few-shot Code Avg
Model NQA QQA MFQ HQA 2WM Mus GvR QMS MNs TRC TQA SSM LCC RBP
Recurrent models
RetNet 12.1 10.7 19.1 10.7 18.0 5.8 4.8 15.8 7.9 19.0 18.0 12.8 14.1 17.9 13.2
HGRN2 10.7 12.1 19.1 11.3 15.7 6.0 5.2 15.1 9.2 16.0 15.8 10.3 18.6 20.8 13.5
Mamba 13.0 10.1 20.4 10.1 16.7 6.0 7.2 15.9 8.4 23.1 21.9 11.2 17.9 19.0 14.6
DeltaNet 12.9 10.8 21.5 10.9 13.2 5.1 6.5 13.5 7.2 15.5 23.3 11.6 17.6 20.3 13.6
Mamba2 11.1 11.3 18.6 11.8 15.1 6.7 6.7 14.5 7.4 13.0 23.6 8.4 17.9 20.6 13.5
Gated DeltaNet 14.1 14.0 23.3 13.7 14.4 5.8 7.5 16.4 7.9 30.0 22.4 23.0 18.7 22.1 16.6
Attention or hyrbid models
Transformer++ 11.8 9.3 10.0 10.9 4.2 6.1 7.4 15.8 6.6 16.9 13.5 3.9 17.2 18.7 11.0
Samba 12.5 12.9 25.4 11.2 19.7 6.8 9.1 15.7 11.0 20.0 22.7 22.8 18.1 21.1 15.9
Gated DeltaNet-H1 14.5 12.3 26.6 12.6 23.6 6.1 9.1 16.1 12.8 33.5 23.9 26.8 15.5 19.2 17.8
Gated DeltaNet-H2 12.7 13.0 27.1 12.7 20.6 7.5 10.4 16.2 13.0 40.5 22.7 27.9 19.9 22.1 18.4
Table 5: Accuracy on 14 tasks from LongBench (Bai et al., 2023): Narrative QA, QasperQA, MultiField QA,
HotpotQA, 2WikiMulti QA, Musique, GovReport, QMSum, MultiNews, TRec, Trivia QA, SamSum, LCC,
and RepoBench-P by order.
2K×16 4K×8 8K×4 16K×2
25
30
35
40
45
50