# Proposal Defense: Hyperbolic Gated Delta Networks

## 1. Addressing the "Hardware Efficiency" / Associativity Crisis
- **The Defense**: The critic assumes that "parallelizable" must mean "globally associative." This is a misunderstanding of how SSD (State Space Duality) and chunkwise parallelism function. SSD essentially "cheats" by using a linear recurrence that happens to have a matrix form.
- **The Solution (The "Escape Hatch")**: We replace the problematic Möbius addition with a **Tangent Space Parallel Training** (TSPT) algorithm. 
    1. For each chunk $C$, we map the queries, keys, and values to the tangent space at the starting state $S_{[t]}$ using the **Logarithm Map** $\text{Log}_{S_{[t]}}^c$. 
    2. Since the tangent space is Euclidean, we perform the **standard linear associative scan** (the original WY representation) on these tangent vectors. 
    3. We then map the result back to the manifold using the **Exponential Map** $\text{Exp}_{S_{[t]}}^c$.
    This creates a "locally Euclidean, globally Hyperbolic" trainee that is $100\%$ compatible with Flash-Attention-style kernels.
- **The Trade-off**: The state updates become $O(L)$ with a higher constant factor due to the log/exp map calls at chunk boundaries, and we lose some curvature information within the chunk.

## 2. Defining the Manifold for the State Matrix $S$
- **The Defense**: A matrix $S \in \mathbb{R}^{d_v \times d_k}$ can be viewed as an operator, but in HGDN, we interpret it as a collection of $d_v$ points residing on the **Product Manifold** of $d_v$ Poincaré balls: $\mathcal{M} = \mathbb{B}_c^n \times \dots \times \mathbb{B}_c^n$. 
- **The Solution**: The "state" is no longer a single flat matrix, but a **Row-Wise Hyperbolic Operator**. Each value-head $v_i$ is a coordinate on its own hyperbolic manifold. The update rule is applied per-row using the **Einstein Addition** on the manifold's product space. This preserves the "associative memory" interpretation (rows are entries) while ensuring rigorous geometric grounding.
- **The Trade-off**: Requires custom CUDA kernels to handle row-wise manifold operations efficiently, which prevents using vanilla PyTorch matmuls.

## 3. Solving the Boundary Catastrophe (Stability)
- **The Defense**: Exploding values are a function of unchecked growth. In Euclidean models, we use LayerNorm; in Hyperbolic models, we use **Curvature Normalization**.
- **The Solution**: We implement **Hyperbolic Spectral Normalization (HSN)**. At each step, we calculate the geodesic distance of the state $S_t$ from the origin $O$. If $d(S_t, O) > R_{max}$, we apply a radial contraction (a hyperbolic scalar multiplication) to pull the state back toward the origin.
    $$\text{Norm}(x) = \text{tanh}\left(\frac{R_{max}}{2} \cdot \frac{x}{\|x\|}\right)$$
    This ensures $S_t$ is strictly bounded within a stable disk $\|x\| \le 1 - \epsilon$, preventing NaNs.
- **The Trade-off**: The radial contraction introduces a global "forgetting" bias similar to weight decay, but specifically targeted at the most "extreme" (hierarchically deep) memories.

## 4. Interaction between Gating and Hyperbolic Volume
- **The Defense**: The critic argues erasure is independent of volume. This is incorrect. In Euclidean space, the "overlap" (erasure) of two signals is additive. In Hyperbolic space, the distance between two distinct points grows exponentially as they move toward the boundary.
- **The Solution**: We introduce **Curvature-Gated Erasure**. The gating term $\alpha_t$ is conditioned on the distance from the origin.
    $$\beta_t = \text{sigmoid}(W_{\beta} [k_t, v_t, d(S_{t-1}, O)])$$
    This allows the model to "protect" specific tree-structured memories near the boundary while aggressively erasing "shallow" noise near the center of the ball.
- **The Trade-off**: Slightly more complex parameterization of the gating mechanism.
