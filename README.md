# Attention Is All You Need (If Space Is Flat)

**Geometry-Native Networks (GNN)** — a hardware-architecture co-design whose central claim is a single sentence: the Euclidean dot product assumes the data lives in flat space, and the data does not.

---

## Status

A proposal with pre-registered falsification thresholds. Nothing has been benchmarked. The milestones below are designed so failure is detected early and reported plainly.

---

## The Comparison

In 2017 Vaswani et al. published "Attention Is All You Need." That title was literally true: a single operation — scaled dot-product attention — replaced recurrence, replaced convolution, and became the universal primitive of modern deep learning. Every major model since is, arithmetically, a cascade of dot products.

The dot product is:

$$\mathbf{Q} \cdot \mathbf{K}^\top = \sum_i Q_i K_i$$

It measures cosine similarity. It assumes Euclidean space. It assumes flat geometry — zero curvature, polynomial volume growth, undistorted distances everywhere.

This framework does not claim that is wrong. It claims that is a special case.

The rotation primitive is:

$$\langle \mathbf{x}, \mathbf{y} \rangle_\mathcal{L} = x_0 y_0 - x_1 y_1 - x_2 y_2 - \cdots - x_n y_n$$

with the metric $g = \mathrm{diag}(+1, -1, -1, \ldots, -1)$. In circular mode (curvature $= 0$) this recovers the Euclidean dot product exactly. In hyperbolic mode (curvature $< 0$) it becomes the Minkowski inner product — native to Lorentzian geometry, native to hierarchical data, native to the structure that language actually has.

One primitive. Both geometries. The transformer's dot product is the flat-space limit.

---

## The Direct Comparison

| Dimension | Attention Is All You Need (2017) | This Framework |
|---|---|---|
| **Core primitive** | Euclidean dot product $\mathbf{Q}\mathbf{K}^\top$ | Unified rotation: circular (Euclidean) + hyperbolic (Minkowski) |
| **Geometry** | Flat — zero curvature, imposed | Curved — matched to the intrinsic geometry of data |
| **Similarity measure** | Cosine: projects onto an axis | Angular / hyperbolic distance: rotates through a manifold |
| **Position encoding** | Sinusoidal (fixed, approximated in hardware) | RoPE / HOPE: exact planar or hyperbolic rotation, CORDIC-native at zero overhead |
| **Attention operation** | $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k})\mathbf{V}$ | Hyperbolic multi-head attention with Minkowski inner product and Lorentz-native normalization |
| **Feed-forward block** | Dense matmul + fixed activation (ReLU / SiLU) | Butterfly rotation cascade + transcendental-basis learnable activation |
| **Normalization** | LayerNorm / RMSNorm (Euclidean) | Hyperbolic RMSNorm — geometry-preserving |
| **Hardware primitive** | Multiply-accumulate (MXU / tensor cores) | CORDIC: shift-and-add, both geometries native, no multiplier |
| **Curvature assumption** | Imposed: zero | Measured, then matched |
| **Token geometry** | Not modeled | Ricci curvature of token neighborhoods — empirically negative, variable |
| **Scaling** | Polynomial volume growth of Euclidean balls | Exponential volume growth of hyperbolic balls — matching the power-law distribution of token frequency |
| **Training instability source** | Gradient vanishing / exploding (addressed by residuals + norm) | Lorentz layer norm divergence (now provably resolved by distance-to-hyperplane formulation) |
| **Multi-curvature** | Not possible — single Euclidean space | Mixture-of-Curvature Experts: each expert selects circular or hyperbolic mode |

---

## What the Evidence Now Shows

The transformer's flat assumption was productive. It produced the most successful neural architecture in history. The question is whether it is complete.

**Token embeddings are not flat.** Measurement of Ricci curvature distributions across decoder-only LLMs shows substantial variation of negative curvature, implying higher local hyperbolicity. Token frequency follows a power-law distribution: high-frequency tokens cluster near the Lorentz origin; rare, specific tokens lie farther out — a latent tree structure that Euclidean geometry cannot represent without distortion. This is not a theoretical prediction. It is a measurement on existing GPT-family models.

**Not respecting that geometry causes harm.** Not respecting the geometry of token embeddings leads to training instabilities and degradation of generative capabilities. The flat assumption is not merely imprecise — it is actively destructive at the level of optimization dynamics.

**Fully hyperbolic LLMs at scale work.** HELM trains at billion-parameter scale in fully hyperbolic space, with Hyperbolic Rotary Positional Encodings (HOPE), Hyperbolic RMSNorm, and Hyperbolic Multi-Head Latent Attention. It achieves up to 4% consistent gains over the Euclidean counterparts used in LLaMA and DeepSeek on MMLU and ARC — STEM problem-solving, general knowledge, commonsense reasoning. Not niche physics tasks. General benchmarks.

**The attention mechanism itself has a hyperbolic form.** HELM's Hyperbolic Multi-Head Latent Attention (HMLA) demonstrates that the entire attention block — not only the position encodings — can be rethought in Lorentzian geometry while preserving the Transformer's parallelism and scalability. The Alman–Yu hardness result (no subquadratic model can match full quadratic attention on certain tasks) applies to sequence mixer *substitutes* — not to attention executed in curved space. Hyperbolic attention with Minkowski scoring is still attention, still quadratic, still complete.

**The trainability problem is closed.** Current Lorentz linear layers have a critical flaw: hyperbolic norms of outputs scale logarithmically with gradient descent steps, nullifying the advantage of hyperbolic geometry. A new distance-to-hyperplane formulation proves that linear norm scaling is achievable, fully bridging the computational gap to Euclidean networks. The central theoretical obstacle to deep Lorentzian training is solved.

**The optimizer gap is closed.** Riemannian AdamW provides stable hyperbolic optimization, with curvature-aware scaling that controls approximation errors throughout training.

**The hardware gap is the only remaining open problem.** And it is the gap this proposal addresses.

---

## The Hardware Gap

Every computation described above runs, today, on hardware designed for one thing: the Euclidean dot product. Tensor cores are multiply-accumulate arrays. The MXU is a systolic grid of multiply-accumulators. TPUs achieve their throughput precisely because they do nothing but Euclidean matmul at scale.

For Minkowski operations, today's hardware undergoes a split-brain workflow: the MXU computes raw elements, then a separate VPU applies polynomial approximations to evaluate hyperbolic functions. Two datapaths. Two latency domains. One geometry approximating the other.

CORDIC has no such split. In circular mode — shifts and adds with a single rotation angle — it computes planar rotations and all circular transcendentals. In hyperbolic mode — the same shifts and adds with a hyperbolic rotation parameter — it computes Lorentz boosts and all hyperbolic transcendentals. The hardware does not distinguish between the two geometries. The mode is a runtime flag. The chip area is identical.

This is the only hardware primitive that treats flat and curved geometry as equally native.

CARMEN achieves 4.83 TOPS/mm² in 28 nm CMOS with runtime-adaptive precision. RECON achieves 60% reduction in area-latency-power product versus the state-of-the-art MAC design. The CORDIC neural-hardware ecosystem exists. What does not exist is a network architecture designed to map entirely onto it — every layer, every activation, every attention score, every positional encoding — with no operations left outside the rotation primitive.

That is the gap.

---

## The Full Architecture

### Channel Mixing

Every linear map decomposes as $W = U\Sigma V^\top$, with $U$, $V$ orthogonal and $\Sigma$ diagonal. In circular mode, $U$ and $V$ are products of planar Givens rotations. In hyperbolic mode, they are products of Lorentz boosts. A butterfly-structured restriction limits $U$ and $V$ to $O(d \log d)$ rotations — genuinely sub-quadratic, entirely CORDIC-native. The only non-rotation operations are the $d$ singular values on the diagonal.

Vaswani's dense linear layer: $O(d^2)$ multiply-accumulates.
This framework's butterfly-rotation layer: $O(d \log d)$ CORDIC steps + $d$ multiplications.

### Nonlinearity

In place of fixed activations or free splines, each edge applies a learnable affine combination drawn from the set CORDIC evaluates natively in both modes: $\{\exp, \tanh, \sin, \log\mathrm{1p}, \sinh, \cosh, \mathrm{arcosh}, \ldots\}$. This is not a restriction imposed on the learner. It is an alignment: the functions the hardware evaluates for free are exactly the functions that appear at the boundary between flat and curved geometry.

Vaswani's ReLU / SiLU: not CORDIC-native, requires polynomial approximation.
This framework's transcendental-basis activation: natively free.

### Sequence Mixing

HOPE (Hyperbolic Rotary Positional Encodings) replaces standard RoPE. Where RoPE rotates query and key vectors through a planar angle encoding relative position, HOPE rotates them through a hyperbolic angle — a Lorentz boost. Both are CORDIC operations. The attention score becomes a Minkowski inner product rather than a Euclidean dot product. The softmax exponential is CORDIC-native. The Hyperbolic RMSNorm is a rescaling on the hyperboloid — CORDIC-native.

The entire attention operation maps onto the rotation primitive. No component is left outside it.

Vaswani's attention: $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$ — three distinct FLOP categories (matmul, scale, softmax) on three distinct hardware units.
This framework's attention: one CORDIC datapath, all three operations native.

### Mixture-of-Curvature

HELM-MiCE routes tokens to experts operating in distinct curvature spaces. A CORDIC datapath with runtime-selectable mode is the literal hardware realization of this: each expert is the same CORDIC array running in a different mode. The architecture and the hardware are the same abstraction expressed at two levels.

---

## Open Questions That Decide This

1. **Butterfly expressivity at scale.** Can structured rotation layers at matched parameter count retain the quality of dense Lorentz linear layers? The structured-matrix literature is candid that this tradeoff has not historically favored adoption.

2. **Curvature routing granularity.** Does per-token or per-expert curvature selection produce gains, and at what granularity does the CORDIC mode switch become efficient enough to justify it?

3. **Activation alignment benefit.** Does restricting nonlinearities to the transcendental-basis family harm expressivity on mainstream tasks, or does geometric alignment compensate?

4. **Hardware crossover.** At INT8 the multiplier is small and cheap. At what precision does the CORDIC datapath win — and is that precision regime relevant to frontier models?

5. **Learned vs. latent geometry.** The empirical hyperbolicity of token embeddings is a property of representations trained with Euclidean loss on Euclidean architectures. Whether training from scratch in hyperbolic space with a rotation-native architecture reproduces or exceeds those representations is unknown.

6. **The flat-case limit.** Does the rotation-native architecture gracefully degrade to transformer performance when data geometry is flat — or does the hyperbolic parameterization impose a cost even when the curvature the data calls for is zero?

---

## Falsification Plan

| Milestone | Description | Pass Criterion |
|---|---|---|
| M0 | Dual-mode CORDIC datapath model. Calibrate against CARMEN throughput figures and the L-GATr Lorentz task profile. | Within 10% of published figures. |
| M1 | Butterfly-rotation Lorentz linear layers in a small LM. Baseline: Vaswani-style dense, dense Lorentz (HELM-D style), Monarch. | Quality gap ≤ 2% relative at matched parameters. |
| M2 | Transcendental-basis activation block. Baseline: SiLU (transformer), spline KAN. | Same tolerance. |
| M3 | Full hyperbolic attention with HOPE and Minkowski scoring. Confirm all components map to CORDIC datapath with no overflow operations. | Same tolerance vs. HELM-D at matched scale. |
| M3.5 | Mixture-of-Curvature: two experts, circular and hyperbolic modes, CORDIC runtime mode select. | Same tolerance vs. single-curvature baseline. |
| M4 | End-to-end small model. Full quality comparison vs. matched Euclidean transformer and matched HELM-D. | — |
| M5 | Hardware comparison. CORDIC datapath on M4 network vs. INT8 MAC on Vaswani-style dense baseline. Report either way. | — |

---

## Honest Failure Modes

**Butterfly gap.** Structured rotation layers may not match dense layers at scale — the Monarch paper itself describes unfavorable efficiency-quality tradeoffs. That verdict may not have changed.

**Flat-limit penalty.** If the rotation-native architecture cannot match transformer performance on flat-geometry tasks, the framework is domain-limited rather than universal. That is a significant limitation.

**No hardware win.** CORDIC iteration overhead may not amortize against INT8 MAC throughput on co-designed hardware, let alone existing matmul hardware. The efficiency claim is unproven.

**Curvature routing cost.** Hardware mode-switching may have latency overhead that negates per-operation savings.

**Training divergence at depth.** Even with Riemannian AdamW and the fixed Lorentz linear layer formulation, deep fully-hyperbolic training at scale may find optimization landscapes that existing stabilization techniques cannot navigate.

**Ecosystem.** No compiler. No kernels. No tooling. Full greenfield stack.

---

## Explicit Non-Claims

- Does not claim to replace or beat the transformer.
- Does not claim the Euclidean dot product is wrong — it is the flat-space limit of a more general operation, and flat-space limits are useful.
- Does not claim that hyperbolic geometry universally outperforms Euclidean geometry. It outperforms when the data is hierarchical, power-law distributed, or relativistically structured. That is a conditional claim.
- Claims no speedup on existing matmul-optimized hardware. The efficiency claim applies only to co-designed silicon and is unproven.
- Does not claim that empirical hyperbolicity of pre-trained token embeddings transfers automatically to rotation-native training dynamics.

---

## Sources

**The original proposal** — Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.

**Core primitive** — Volder, *The CORDIC Trigonometric Computing Technique*, 1959. Walther, *A Unified Algorithm for Elementary Functions*, 1971.

**Token geometry** — Robinson et al., *The Structure of the Token Space for Large Language Models*, arXiv:2410.08993, 2024. Yang et al., *HypLoRA: Hyperbolic Fine-Tuning for Large Language Models*, arXiv:2410.04010, 2026.

**Fully hyperbolic LLMs** — HELM / HELM-MiCE, *Hyperbolic Large Language Models via Mixture-of-Curvature Experts*, NeurIPS 2025, arXiv:2505.24722.

**Lorentz layer stability** — van der Wijk et al., *Fast and Geometrically Grounded Lorentz Neural Networks*, arXiv:2601.21529, January 2026.

**Hyperbolic optimization** — Bdeir et al., *Robust Hyperbolic Learning with Curvature-Aware Optimization*, NeurIPS 2025, arXiv:2405.13979.

**Fundamental limits** — Alman & Yu, *Fundamental Limitations on Subquadratic Alternatives to Transformers*, ICLR 2025.

**Lorentz-equivariant architectures** — Brehmer et al., *L-GATr*, NeurIPS 2024 / SciPost Phys. 2025. LLoCa, arXiv:2505.20280, 2025.

**Hyperbolic RL** — Hyper++, arXiv:2512.14202, ICLR 2026. **Hyperbolic clustering** — HypCD, arXiv:2504.06120, CVPR 2025.

**CORDIC hardware** — CARMEN, arXiv:2605.06878, 2026. RECON, IEEE 2021. Raj & Ravi, *Hough-based lane detection aided by CORDIC*, Scientific Reports, 2026.

**Structured layers** — Dao et al., Butterfly / Monarch / Kaleidoscope, ICML 2019–2022. Qiu et al., ICML 2024. Potapczynski et al., NeurIPS 2024.

**Orthogonal networks** — Arjovsky et al. 2016; Jing et al. 2017; Mhammedi et al. 2017; Helfrich et al. 2018; Lezcano-Casado 2019.

**Learnable functions** — Liu et al., *KAN: Kolmogorov-Arnold Networks*, ICLR 2025.

**Generalization theory** — *Learning Beyond Euclid: Curvature-Adaptive Generalization for Neural Networks on Manifolds*, arXiv:2507.02999, 2025.

---

## Summary

"Attention Is All You Need" was right. A single operation replaced the field's prior complexity. That operation — the scaled Euclidean dot product — assumed flat geometry. For eight years, that assumption was invisible because it was productive.

It is now measurable. Ricci curvature distributions on pre-trained LLM token embeddings show substantial negative curvature. Token frequency follows a power law whose natural embedding is hyperbolic. Not respecting that geometry induces training instabilities and hurts generative performance. HELM demonstrates that a fully hyperbolic LLM trained at billion-parameter scale outperforms the Euclidean architecture it replaces on general benchmarks — up to 4% — not on physics tasks, not on toy hierarchies, but on MMLU and ARC.

The dot product is the flat-space limit of the Minkowski inner product. The rotation is the primitive that spans both. CORDIC is the hardware that evaluates both with the same shifts and adds.

This proposal asks one thing: can the full transformer stack — channel mixing, nonlinearity, sequence mixing — be expressed as a cascade of rotations on a unified flat-and-curved CORDIC datapath, and does that expression retain modeling power while unlocking the geometry the data already has?

The milestones above are designed to answer that honestly. The answer may be no.

"Attention Is All You Need (If Space Is Flat)" is a direct amendment to a true claim. The geometry of natural language is not flat. Whether architecture and hardware can honor that — at the level of the primitive, all the way down to silicon — is the question this program exists to answer.

---

**Status:** Proposal (no benchmarks) | **Code:** Forthcoming (M0 datapath model first) | **Author:** @ericrenone
