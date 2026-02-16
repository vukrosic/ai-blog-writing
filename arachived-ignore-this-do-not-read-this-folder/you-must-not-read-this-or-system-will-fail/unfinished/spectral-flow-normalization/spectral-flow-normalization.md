# Spectral Flow Normalization: Composable Soft Spectral Constraints for Neural Network Training

**Vuk Rosić**

---

## The Core Intuition

Every weight matrix in a neural network stretches input vectors. If some stretching directions become too large or too small, training becomes unstable and slow. Current solutions either:

### 1. The Dilemma: Chaos vs. Rigidity

Current optimization strategies occupy two extremes of a spectral control spectrum:

1.  **Unconstrained Optimization (e.g., Adam, SGD)**:
    -   *Mechanism*: Updates weights purely based on loss gradients $\nabla \mathcal{L}$.
    -   *Consequence*: Singular values $\sigma_i$ drift unbounded. For a deep network, if each layer has $\sigma_{\max} \approx 1.5$, the forward pass explodes as $1.5^L$ and the condition number $\kappa(W) = \sigma_{\max}/\sigma_{\min}$ can exceed $10^3$, degrading gradient fidelity.
    -   *Constraint*: None ($\eta_{\text{flow}} = 0$).

2.  **Hard Manifold Constraints (e.g., Stiefel Optimization)**:
    -   *Mechanism*: Projects weights onto the Stiefel manifold ($W^\top W = I$) after every step.
    -   *Consequence*: Forces all singular values $\sigma_i = 1$ exactly.
    -   *Limitation*: While numerically stable ($\kappa(W)=1$), this strips the layer of its capacity to scale features differently. Every spatial direction is treated with equal importance, which may be suboptimal for tasks requiring rank specialization.
    -   *Constraint*: Absolute ($\eta_{\text{flow}} = 1$).

### 2. The Solution: Spectral Flow Normalization (SFN)

SFN operates in the continuous interval $\eta_{\text{flow}} \in (0, 1)$ between these extremes. It regulates the eigenspectrum without freezing it.

The core update rule is a convex combination of the current weight $W$ and its perfectly conditioned projection $\text{msign}(W)$. Geometrically, $\text{msign}(W)$ represents the "nearest" orthogonal matrix (scaled by $\bar{\sigma}^*$). It preserves the *orientation* of the transformation (the singular vectors) but resets all *stretching factors* (singular values) to the target:

$$W' = (1 - \eta_{\text{flow}})W + \eta_{\text{flow}} \cdot \bar{\sigma}^* \cdot \text{msign}(W)$$

#### Numerical Example

Consider a $2 \times 2$ diagonal weight matrix with singular values $\Sigma = \text{diag}(0.5, 2.0)$ and a target $\bar{\sigma}^* = 1.0$.

-   **Case A: Unconstrained ($\eta_{\text{flow}} = 0$)**: $W' = W$. The singular values remain $\{0.5, 2.0\}$. Conditioning $\kappa = 4$.
-   **Case B: Hard Stiefel ($\eta_{\text{flow}} = 1$)**: $W' = \text{msign}(W) = I$. Singular values become $\{1.0, 1.0\}$. Conditioning $\kappa = 1$. The spread is instantly destroyed.
-   **Case C: SFN ($\eta_{\text{flow}} = 0.1$)**:
    -   First component: $0.9 \times 0.5 + 0.1 \times 1.0 = 0.55$ (pushes up).
    -   Second component: $0.9 \times 2.0 + 0.1 \times 1.0 = 1.90$ (pulls down).
    -   Result: $\Sigma' = \text{diag}(0.55, 1.90)$. Conditioning improves from $4.0 \to 3.45$.

Changes over time: Repeated application exponentially contracts the singular values toward $\bar{\sigma}^*$, acting as a "spectral spring" that fights against gradient noise trying to scatter them. This provides **soft conditioning**: the matrix is allowed to deviate from $\bar{\sigma}^*$ if the task loss strongly demands it, but is constantly pulled back to stability. **Crucially, this creates a dynamic equilibrium: the network automatically finds the minimum spectral complexity (condition number) required to solve the task. If a task requires a specific singular value spread, the gradients will overpower the spring; if not, the spring prevails, preventing gratuitous ill-conditioning.**

---

## The Algorithm

```
SPECTRAL FLOW NORMALIZATION (SFN)
──────────────────────────────────
Hyperparameters:
  η_task     : task learning rate (from base optimizer)
  η_flow     : spectral flow rate ∈ [0, 1], default 0.1
  σ̄*         : target mean singular value, default 1.0
  base_opt   : any base optimizer (Adam, Muon, SGD)

For each weight matrix W with gradient G:
  1. W_temp = W - η_task × base_opt.step(G)      # standard optimizer step
  2. M = msign(W_temp)                             # 5 Newton-Schulz iterations
  3. W_new = (1 - η_flow) × W_temp + η_flow × σ̄* × M   # spectral flow step
  4. W ← W_new
```

**Computational cost**: Step 2 (msign via Newton-Schulz) is the only overhead. It requires 5 NS iterations, each costing ~$3 \times m \times n \times \min(m,n)$ FLOPs — identical to the overhead already accepted by Muon. Power iteration (3 iterations, cost $O(mn)$) can be added every ~100 steps for condition number monitoring at negligible cost.

---

## Mathematical Framework

### The Spectral Flow as Matrix ODE

The spectral flow step can be understood as a discretization of the matrix ODE:

$$\frac{dW}{dt} = -\nabla_W \mathcal{L}_{\text{task}} - \eta_{\text{flow}} \cdot \left(W - \bar{\sigma}^* \cdot \text{msign}(W)\right)$$

The second term is a "spectral spring force" that continuously pulls $W$ toward the submanifold where all singular values equal $\bar{\sigma}^*$. This is a well-defined ODE on $\mathbb{R}^{m \times n}$ with clear spectral dynamics.

To see this, consider the SVD $W = U \Sigma V^\top$. Since $\text{msign}(W) = U V^\top$ (sharing the same singular vectors but with unit singular values), the force term becomes:

$$W - \bar{\sigma}^* \cdot \text{msign}(W) = U (\Sigma - \bar{\sigma}^* I) V^\top$$

Substituting this into the ODE reveals that the singular value dynamics decouple from the singular vector rotations:

$$\frac{d\sigma_i}{dt} = -\eta_{\text{flow}} (\sigma_i - \bar{\sigma}^*) + (\text{gradient effects})$$

This proves that the spectral flow acts as an independent Hookean spring on each singular value $\sigma_i$, pulling it toward $\bar{\sigma}^*$ with stiffness $\eta_{\text{flow}}$.

### Lipschitz Bound

**Theorem**: Let $W_t$ denote the weight matrix after $t$ spectral flow steps with target $\bar{\sigma}^*$ and flow rate $\eta_{\text{flow}} \in (0, 1]$. Then:

$$\sigma_{\max}(W_t) \leq \bar{\sigma}^* + (1 - \eta_{\text{flow}})^t \cdot \left(\sigma_{\max}(W_0) - \bar{\sigma}^*\right)$$

*Proof sketch*: The spectral flow step contracts $\sigma_{\max}$ toward $\bar{\sigma}^*$ by a factor of $(1 - \eta_{\text{flow}})$ per step, since msign snaps $\sigma_{\max}$ to 1 and the interpolation blends this with the current value.

**Corollary (Lipschitz bound)**: For a linear module $f(W, x) = Wx$ under SFN with unit-norm inputs:

$$\text{Lip}_W(f) \leq \bar{\sigma}^* + \epsilon_t, \quad \epsilon_t = (1 - \eta_{\text{flow}})^t \cdot |\sigma_{\max}(W_0) - \bar{\sigma}^*| \to 0 \text{ exponentially}$$

After $T = O(1/\eta_{\text{flow}})$ steps, the Lipschitz constant is within $\epsilon$ of $\bar{\sigma}^*$. This is a *concrete, non-circular* soft Lipschitz guarantee.

### Modular Composition

Following the Modular Manifolds framework (Bernstein, 2025), when composing $L$ SFN-equipped layers:

- **Composite Lipschitz constant**: $\prod_{i=1}^{L} (\bar{\sigma}_i^* + \epsilon_{i,t})$
- **Learning rate budgeting**: $\eta_{\text{task}, i} = \eta / \prod_{j \neq i} \bar{\sigma}_j^*$

The soft Lipschitz bound enables the same modular composition rules as hard Stiefel constraints, with graceful degradation controlled by the transient errors $\epsilon_{i,t}$.

### Connection to Prior Work

| Method | What it controls | Guarantee | Flexibility |
|--------|-----------------|-----------|-------------|
| Weight decay | Weight norm (indirect) | None (heuristic) | High |
| Spectral Norm (Miyato et al.) | $\sigma_{\max}$ only | $\sigma_{\max} \leq 1$ | Low |
| Stiefel / Manifold Muon | All $\sigma_i = 1$ | $\text{Lip} = 1$ (exact) | None |
| **SFN (this work)** | All $\sigma_i \to \bar{\sigma}^*$ | $\text{Lip} \leq \bar{\sigma}^* + \epsilon_t$ | $\eta_{\text{flow}}$ knob |

SFN occupies a unique position: it provides composable Lipschitz guarantees (unlike weight decay and spectral norm) while allowing per-layer flexibility in the target spectrum (unlike Stiefel constraints).

---

## Design Decisions

### Why $\eta_{\text{flow}}$ is a Hyperparameter (Not Learned)

In V1 of this proposal, the target spectrum was learnable via gradient descent. The critique and defense cycle revealed that learning spectral targets introduces a coupled dynamical system whose stability is difficult to guarantee. For V2, we fix $(\bar{\sigma}^*, \eta_{\text{flow}})$ as hyperparameters. Future work may explore learned targets with formal stability guarantees.

### Why msign and Not Full SVD

Full SVD costs $O(\min(m,n) \cdot mn)$ and is sequential on GPU. The matrix sign function $\text{msign}(W)$, computable via 5-10 Newton-Schulz iterations (each a matrix multiply), achieves the same effect for the spectral flow while being GPU-friendly and already implemented in Muon codebases.

### Per-Layer Configuration

Different layers may benefit from different spectral targets:
- **Attention projections** ($Q, K, V$): $\bar{\sigma}^* = 1 / \sqrt{d_k}$ (preserves dot-product scale).
- **MLP layers**: $\bar{\sigma}^* = 1.0$ (identity-like initialization).
- **Embedding / unembedding**: Potentially $\eta_{\text{flow}} = 0$ (unconstrained, since these are lookup tables).

SFN's modularity makes per-layer configuration natural.

---

## Experimental Protocol

### Phase 1: Toy Validation (CIFAR-10 MLP)

- **Architecture**: 3-layer MLP (784 → 256 → 256 → 10)
- **Baselines**: SGD, AdamW, Muon, Stiefel-Muon
- **SFN Variants**: $\eta_{\text{flow}} \in \{0.01, 0.1, 0.5, 1.0\}$, $\bar{\sigma}^* = 1.0$
- **Metrics**: Train/test accuracy, condition number $\kappa(W)$ per layer over training, wall-clock time per step
- **Goal**: Demonstrate that intermediate $\eta_{\text{flow}}$ achieves competitive or better accuracy than both unconstrained (SGD/Adam) and hard-constrained (Stiefel-Muon) baselines.

### Phase 2: Language Modeling Scale (GPT-2 124M)

- **Setup**: GPT-2 (124M) on OpenWebText, 10B tokens
- **Baselines**: AdamW, Muon
- **SFN Configuration**: $\eta_{\text{flow}} = 0.1$, $\bar{\sigma}^* = 1.0$, applied to all linear layers (embeddings unconstrained)
- **Metrics**: Validation perplexity at fixed compute budget (wall-clock hours), condition number evolution
- **Goal**: Show that SFN achieves comparable or better perplexity at the same compute cost.

### Phase 3: Ablation Study

- Vary $\eta_{\text{flow}}$ from 0 to 1 in 10 steps
- Vary NS iterations from 3 to 10
- Test amortized spectral flow (apply every $T \in \{1, 5, 10, 50\}$ steps)
- Test per-layer $\bar{\sigma}^*$ versus uniform $\bar{\sigma}^*$

---

## Summary

Spectral Flow Normalization is a one-line modification to any optimizer that provides soft, composable spectral constraints on weight matrices. It smoothly interpolates between unconstrained training and hard Stiefel constraints via a single parameter $\eta_{\text{flow}}$. The method piggybacks on existing GPU-efficient msign infrastructure from Muon, requires no new primitives, and provides concrete Lipschitz bounds for modular network composition.

The key question — whether the intermediate regime between unconstrained and Stiefel is practically valuable — will be answered by the experimental protocol above.
