# Brutal Critique: Hyperbolic Gated Delta Networks

## 1. The "Hardware Efficiency" Lie
The proposal claims "Hardware Efficiency" by suggesting an approximation of the WY representation via linearization. This is hand-wavy at best and technically fraudulent at worst. The entire power of the Gated Delta Rule (and Mamba2) comes from the **associativity** of the operations in Euclidean space, which allows for $O(L)$ parallel training. Hyperbolic operations (Gyrovector addition, Möbius transformations) are **not associative**. Linearizing them within chunks "to preserve throughput" simply destroys the hyperbolic geometry you claim to be leveraging. You are either training a Euclidean model with a "hyperbolic" label or you are sacrificing the very $O(L)$ scaling that makes Linear Transformers viable. **Choose one: Correct Geometry or GPU Efficiency.**

## 2. The "State Matrix" Category Error
You treat $S_t \in \mathbb{R}^{d_v \times d_k}$ as a point on a Poincaré Ball. A matrix is not a "point" in the traditional sense used by hyperbolic embeddings (which usually embed vectors). If $S_t$ is a matrix, what manifold does it actually live on? If it's the space of Symmetric Positive Definite (SPD) matrices, that's one thing, but standard DeltaNet states are not necessarily SPD. If you are just flattening the matrix into a vector, you've lost the structural benefits of matrix-valued states. The "Mathematical Hook" is just cool-sounding jargon without a defined manifold for matrix-valued RNN states.

## 3. The Boundary Catastrophe
Hyperbolic models are notoriously unstable because the distance function $\text{arcosh}(1 + \frac{2\|x-y\|^2}{(1-\|x\|^2)(1-\|y\|^2)})$ approaches infinity as points move toward the boundary of the Poincaré ball. In an RNN setting, where we have thousands of sequential updates, the "exploding gradient" problem isn't just a possibility—it's a mathematical guarantee. Your "Curvature-Aware" encoding is a vague band-aid. Without a rigorous normalization scheme that prevents states from hitting the boundary, the model will NaN out before it finishes the first epoch.

## 4. The Collision Fallacy
You argue that hyperbolic space solves memory collisions because of "exponential volume." While true for static embeddings, the Delta Rule is an **erasure** mechanism. If the model uses the Delta Rule to overwrite an old memory, the volume of the space is irrelevant—the overwrite happens because of the update logic, not the capacity of the manifold. You have failed to explain how hyperbolic geometry interacts with the *dynamic* process of rewriting memory.

## Demands for Improvement
1. **Define the Manifold**: Explicitly state the Riemannian manifold for the state matrix $S$ (e.g., the manifold of matrices with a specific metric).
2. **Solve Associativity**: Provide a rigorous derivation for how a non-associative hyperbolic update can be parallelized, or admit that it can't be.
3. **Stability Blueprint**: Propose a concrete "Manifold Normalization" (similar to Spectral Flow or LayerNorm) that is mathematically guaranteed to keep $S_t$ within the stable region of the manifold.
4. **Clarify Gating**: Explain how the gating term $\alpha_t \in (0, 1)$ interacts with hyperbolic distance. Is it a contraction toward the origin? If so, does that erase "hierarchical" information?
