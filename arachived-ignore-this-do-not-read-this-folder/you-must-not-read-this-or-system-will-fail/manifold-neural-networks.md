# Manifold Neural Networks

Constrain each part of neural network to a manifold.

In the context of Jeremy Bernstein's "Modular Manifolds," the idea of **Modularity** represents a shift from treating a neural network as a monolithic block of parameters to viewing it as a composition of specialized mathematical objects, each potentially living on its own geometric surface (manifold).

Below is an explanation of what it means to investigate "which manifolds are best" for specific architectural components.

## 1. The Core Concept
Standard optimization (like Adam or SGD) allows weights $W$ to move freely in Euclidean space $\mathbb{R}^{m \times n}$. Manifold optimization instead constrains $W$ to a specific submanifold $M$. For example, the **Stiefel manifold** constrains a matrix to have orthonormal columns ($W^T W = I$).

The "Modularity" research direction asks: **Is the Stiefel manifold the best choice for every layer, or do different roles require different geometries?**

---

## 2. Specialized Manifolds for Architectural Components

### Attention Heads (Query, Key, Value)
In Transformers, the attention mechanism relies on dot products between Query ($Q$) and Key ($K$) vectors. 
*   **Hypothesis**: If $Q$ and $K$ matrices are constrained to the Stiefel manifold, they preserve the Euclidean norm of the input embeddings. This could prevent the "softmax saturation" problem where dot products grow too large, causing vanishing gradients.
*   **Research Question**: Should $Q, K,$ and $V$ all use the same manifold, or should $V$ (which produces the output) have a different constraint?

### Embeddings and Unembeddings
The embedding layer maps discrete IDs to continuous vectors, while the unembedding layer maps hidden states back to vocabulary logits.
*   **Embeddings**: Could be constrained to a **Hypersphere** ($S^n$). If every word vector has a unit norm, the model is forced to learn semantic relationships based purely on the *angle* (cosine similarity) between words, rather than their magnitude.
*   **Unembeddings**: These often act as a set of "prototypes." Constraining them might ensure that no single word can dominate the probability distribution simply by having a weight matrix with a massive norm.

### Feed-Forward Networks (FFNs)
FFN layers are "vector-multipliers" that expand and then contract the hidden dimension.
*   **Research Question**: Does an expansion layer (e.g., $d \to 4d$) benefit more from a Stiefel constraint (orthonorthonormal columns) or a different operator-norm constraint that allows for more expressive stretching?

---

## 3. "Mix-and-Match": The Theory of Modular Manifolds
The most powerful aspect of this direction is the ability to **combine** these constraints. 

Bernstein proposes a "Modular Norm" abstraction:
1.  **Isolation**: We define the best manifold for a Layer A (e.g., Stiefel) and Layer B (e.g., Euclidean with a norm bound).
2.  **Composition**: We use "Modular Manifold" theory to "glue" these together. 
3.  **Automatic Budgeting**: The theory provides a principled way to budget learning rates between these heterogeneous layers. If Layer A is on a "tight" manifold and Layer B is "loose," the optimizer adjusts the step sizes automatically to maintain a global Lipschitz guarantee for the whole network.

## 4. Why This Matters
*   **Principled Scaling**: Instead of hacking learning rates and weight decay for different parts of a 100B parameter model, researchers could define the *geometrical role* of each part, and the optimizer would handle the rest.
*   **Robustness**: Manifold constraints (like Stiefel) provide natural Lipschitz constants, ensuring that a small change in input doesn't lead to a wild swing in output.
*   **Predictability**: It moves us toward "certainty about the network internals," meaning we don't have to monitor training logs constantly to ensure weights aren't exploding; the geometry physically prevents it.
