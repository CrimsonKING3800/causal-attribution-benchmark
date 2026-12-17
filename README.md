# Do Transformer Explanations Match Causal Computation?

## Background:

- Understanding whether a particular input actually influenced the model's decision
- Rather than just being associated with it

Let's understand this with an example.

### **Consider an image classification model:**

<img src="assets/dog_original.jpg" width="250" />

> Prediction: Dog (98%)

If on generating an attention map, the face of the dog gets highlighted then I might want to claim that the model focused on the dog's face to identify the dog. But how can we be sure what actually happens behind the scenes? There are two possibilities:

**1. Correlation (what is captured in the attention map)**

The attention map highlights the dog's face. This tells us that the model's attention mechanism assigned importance to that region.
BUT BUT BUT!! it does not _prove_ that the face influenced the final prediction.

**2. Causation (what we want to test)**

We intervene on the input and observe what happens to the prediction.

| **Original image** Dog: 98%  | **Face removed**  Dog: 35% |
|-----|-----|
| <img src="assets/dog_original.jpg" width="240" /> | <img src="assets/dog_masked.jpg" width="240" /> |

If the prediction had remained at 98%, maybe the model was relying on something else (such as the background/body/paws...)

## Proposed benchmark:

Bridging this causal test from image regions to **language model input tokens**:

1. Generate explanations using attention maps and gradient saliency
2. Identify which input regions / tokens those explanations claim are important
3. Intervene on those regions / tokens (remove, mask, or patch)
4. Measure change in model's prediction
5. Compare the explanation's claimed importance against the measured causal influence

**The fundamental research question is:**

Do the input regions / tokens that an explanation says the model relied on actually have a causal effect on the model's output?

## What was done?

A quantitative interpretability benchmark evaluating four token attribution methods against causal activation patching interventions on **GPT-2 Medium** (355M, 24 layers, 16 heads) across **1,012 controlled prompts**, built with a lightweight PyTorch hook engine (`src/hooks.py`).

## Key Findings

1. **The Attention Sink & Delimiter Illusion:** On Indirect Object Identification (IOI), Raw Last-Layer Attention assigns **48.0%** of its total weight to Token 0 (`33.3%`) and punctuation delimiters (`14.7%`), and only **22.9%** to the actual names. Measured causal impact (`MeanAbl`) is the inverse: **5.4%** on Sink + Delimiters vs. **51.4%** on task-critical names. Removing Raw Attention's top-10% tokens drops logit difference by only **`+0.752`**—**3.5× worse than random removal (`+2.659`)**—while Integrated Gradients achieves **`+4.735`** ($p = 1.01 \times 10^{-60}$).
2. **Causal Rollout Collapses Into Anti-Correlation:** In a 24-layer causal decoder, Token 0 acts as an absorbing Markov state (`100.0%` mass in Attention Rollout). Even evaluated in `float64` to preserve post-sink rank ordering, Rollout is negatively correlated with `MeanAbl` causal impact on both tasks (`ρ = -0.091` on IOI, `ρ = -0.192` on Retrieval).
3. **Explanations Degrade Across Sequence Depth:** On 8-key positional retrieval, as the queried key moves deeper into context, Raw Attention collapses from `ρ = +0.391` at Slot 0 to **`+0.008`** at Slot 6 and **`+0.096`** at Slot 7, while Rollout drops to **`-0.468`** at Slot 6 and **`-0.261`** at Slot 7. Only Integrated Gradients remains stable across sequence positions (`ρ = +0.243` to `+0.377`).
4. **Task-Dependent Pos-0 Sink Switching:** Exhaustive interchange patching across all **384 attention heads** (`24 × 16`) reveals that heads `L12H01`, `L09H09`, and `L11H01` exhibit `98.6%–99.9%` Pos-0 attention with near-zero causal effect (`|Δ LD| ≤ 0.004`) on IOI, then shift on Multi-Key Retrieval to become three of the top four positive causal heads (`+0.972`, `+0.622`, and `+0.396`).

## Experimental Setup

* **Model & Engine:** `gpt2-medium` (`float32`, `attn_implementation="eager"` to avoid SDPA attention-mask omission and `float16` gradient underflow) instrumented via `src/hooks.py`.
* **Tasks (exact token-length aligned clean/counterfactual pairs):**
  * **Indirect Object Identification (IOI):** $N = 500$ prompts across 5 syntactic templates (ABBA/BABA balanced). Baseline accuracy: **100.0%** (Clean $\Delta$ logit: `+3.70 ± 1.24`, Corrupt: `-3.55`).
  * **Multi-Key Positional Retrieval:** $N = 512$ prompts (`Pairs: k1 = v1; ... k8 = v8; Query: ki =`), balanced with 64 prompts per slot (Slots 0–7). Baseline accuracy: **86.7%** (Clean $\Delta$ logit: `+1.85 ± 1.76`, Corrupt: `-1.83`), degrading from **100.0%** at Slot 0 to **78.1%** at Slot 7.
* **Attribution Methods:** Raw Last-Layer Attention, Attention Rollout (`float64`), Gradient × Input, and **Adaptive Gauss-Legendre Integrated Gradients** (48 $\to$ 128 quadrature nodes against a vocabulary-mean embedding baseline; completeness median error `0.0025` on IOI, `0.0063` on Retrieval).
* **Causal Interventions:** Single-token embedding ablation (`MeanAbl` using `vocab_mean` to avoid task-token subspace contamination, `ZeroAbl`, and `Corrupt` interchange patching) + full `24 × 16` head-level interchange patching (`attn_z` pre-`c_proj` hook, $N = 160$ balanced prompts/task).
* **Faithfulness Metrics:** Position-preserving Comprehensiveness (↑ better) and Sufficiency (↓ better) at $k \in \{10\%, 20\%, 30\%\}$ via `vocab_mean` substitution, Spearman rank correlation on magnitudes ($\rho$ (mag.)), and paired Wilcoxon signed-rank tests.

## Quantitative Results

### 1. Token-Level Faithfulness Benchmark

| Task | Method | Spearman $\rho$ (mag.) (MeanAbl) | Comp@10% (↑) | Comp@30% (↑) | Suff@30% (↓) | Sink (Pos 0) % | Delimiters % | Task-Critical % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IOI** ($N=500$) | *Causal Oracle (MeanAbl)* | *1.000* | *+8.690* | *+8.205* | *+3.424* | *2.9%* | *2.5%* | *51.4%* |
| | **Integrated Gradients** | +0.266 ± 0.272 | **+4.735** | +7.637 | **+0.714** | **3.8%** | **5.3%** | **38.1%** |
| | Gradient × Input | +0.187 ± 0.238 | +3.227 | +5.717 | +4.146 | 18.4% | 6.3% | 33.0% |
| | Raw Last-Layer Attn | **+0.326 ± 0.167** | +0.752 | **+10.803** | +1.930 | 33.3% | 14.7% | 22.9% |
| | Attention Rollout | -0.091 ± 0.173 | +4.345 | +7.898 | +3.748 | 100.0% | 0.0% | 0.0% |
| | *Random Baseline* | *0.000* | *+2.659* | *+5.080* | *+4.855* | — | — | — |
| **Retrieval** ($N=512$) | *Causal Oracle (MeanAbl)* | *1.000* | *+3.535* | *+3.724* | *-4.461* | *0.8%* | *35.9%* | *26.9%* |
| | **Integrated Gradients** | **+0.282 ± 0.159** | **+2.265** | **+3.030** | **-0.153** | **3.0%** | 45.1% | **14.9%** |
| | Raw Last-Layer Attn | +0.169 ± 0.203 | +1.852 | +1.868 | +1.624 | 17.5% | 36.0% | 11.8% |
| | Gradient × Input | +0.149 ± 0.181 | +0.574 | +0.744 | +3.114 | 5.2% | 46.4% | 12.3% |
| | Attention Rollout | -0.192 ± 0.264 | -0.044 | +0.506 | +1.894 | 100.0% | 0.0% | 0.0% |
| | *Random Baseline* | *0.000* | *+0.684* | *+1.431* | *+1.787* | — | — | — |

> **Statistical Significance (Paired Wilcoxon Signed-Rank, IG vs. Baselines):**
> * **IOI:** On Comp@10%, IG (`+4.735`) significantly beats Raw Attention ($p = 1.01 \times 10^{-60}$) and Grad×Input ($p = 9.64 \times 10^{-12}$), while IG vs. Rollout (`+4.345`) is not significant ($p = 0.332$). IG beats all baselines on Suff@30% ($p \le 2.18 \times 10^{-6}$). Notably, Raw Attention has higher full-sequence Spearman $\rho$ (mag.) than IG ($p = 9.53 \times 10^{-5}$) while failing at top-10% deletion—demonstrating why rank correlation alone misses top-token sink poisoning.
> * **Retrieval:** IG significantly beats all three baselines on Spearman $\rho$ (mag.) ($p \le 4.43 \times 10^{-25}$), Comp@10% ($p \le 1.0 \times 10^{-4}$), and Suff@30% ($p \le 3.10 \times 10^{-20}$).

![Faithfulness Benchmark](figures/fig2_faithfulness_benchmark.png)

### 2. Sink & Delimiter Mass Leakage

On Retrieval, delimiters (`=`, `;`, `:`) carry `35.9%` of `MeanAbl` causal impact despite occupying `48.7%` (`19/39`) of the `key = val;` prompt tokens, compared to `2.5%` on IOI. Across both tasks, Sink Token 0 accounts for `< 3%` of `MeanAbl` causal impact yet absorbs `17.5%–33.3%` of Raw Attention and `100.0%` of Rollout.

![Sink and Delimiter Leakage](figures/fig3_sink_delimiter_leakage.png)

### 3. Positional Degradation Across Sequence Depth

![Positional Degradation](figures/fig4_positional_degradation.png)

### 4. Layer-by-Head Causal Circuits vs. Attention Sinks (`24 × 16` Heads)

Across all 384 heads, head-level sink attention is negatively correlated with `|Causal Effect|` on both IOI ($\rho = -0.333$) and Retrieval ($\rho = -0.280$), while attention to task-critical tokens correlates positively ($\rho = +0.388$ IOI, $+0.472$ Retrieval).

| Head | Observed Behavior | IOI Sink Attn | IOI Causal ($\Delta$ LD) | Retrieval Sink Attn | Retrieval Causal ($\Delta$ LD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`L12H01`** | `>98.6%` Pos-0 attn & near-zero effect on IOI $\to$ #1 positive head on Retrieval | 99.1% | `+0.000` | 28.3% | **`+0.972`** |
| **`L09H09`** | `>98.6%` Pos-0 attn & near-zero effect on IOI $\to$ #3 positive head on Retrieval | 99.9% | `-0.000` | 26.4% | **`+0.622`** |
| **`L11H01`** | `>98.6%` Pos-0 attn & near-zero effect on IOI $\to$ #4 positive head on Retrieval | 98.6% | `-0.004` | 50.0% | **`+0.396`** |
| `L22H14` | Negative causal patching effect on both tasks | 9.0% | **`-1.535`** | 6.2% | **`-0.291`** |
| `L17H12` | Negative causal patching effect on both tasks | 25.2% | **`-0.670`** | 8.2% | **`-0.804`** |
| `L18H06` | High Pos-0 attn & near-zero causal effect on both tasks | 98.7% | `-0.001` | 93.7% | `+0.004` |

*Note: On IOI alone, the largest positive causal head is `L19H01` (`+1.753` $\Delta$ LD, `28.4%` Pos-0 attention). In Figure 1, `L09H09`, `L11H01`, and `L12H01` are labeled as candidate induction heads consistent with their retrieval-switching behavior and prior GPT-2 literature.*

![Layer-by-Head Heatmaps](figures/fig1_head_heatmaps.png)

## Reproduction

```bash
pip install -r requirements.txt
python run_benchmark.py --n-ioi 500 --n-ret 512 --n-heads 160 --output-dir results
```

*Tested on a single NVIDIA Tesla T4 (16 GB VRAM, `float32`). Full run (1,012 token-level prompts + 320 head-patching prompts across 384 heads) completes in ~55 minutes.*