<p align="center">
  <img src="assets/hero_banner.png" alt="Watchdog-Qwen — Encephalon Research" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/ScriptBoyDK7/watchdog-qwen">Download Weights</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="https://encephalonresearch.github.io/research/watchdog-qwen/">Read the Blog Post</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT License</a>
</p>

---

## What is Watchdog-Qwen?

Most AI safety setups run a **second, separate guardrail model** to check every message, or **fine-tune the main model** (which can subtly change its answers or hurt quality).

**Watchdog-Qwen** watches the model **from the inside** instead. A tiny companion network quietly reads the frozen `Qwen2.5-3B-Instruct` or `Qwen2.5-7B-Instruct` model's own internal signals as it runs—flagging risky turns and agent actions live, **without ever touching a single weight of the main model**.

<p align="center">
  <img src="assets/overview_diagram.png" alt="How Watchdog-Qwen observes without interfering" width="100%" />
</p>

- **Zero changes to the main model:** Exact `0.0` difference in output logits on both 3B and 7B.
- **No external guardrail call:** Monitors live conversations and agent tool calls in the same pass.
- **Tiny overhead:** `+2.3%` decode slowdown on 3B and `+4.5%` on 7B (compiled `bf16`).
- **Compact footprint:** `33.4M` parameters for 3B, `37.0M` for 7B (`<1%` of the base model).
- **More than yes/no:** Produces a calibrated live risk score, attack-type fingerprints, and 5-shot custom tripwires without retraining.

> *This repository focuses strictly on what Watchdog-Qwen is and reproducing the results. For the full methodology, design story, and analysis, read the [Watchdog-Qwen blog post](https://encephalonresearch.github.io/research/watchdog-qwen/) on Encephalon Research.*

---

## Results

### Brand-New Tests Never Seen in Training (Zero-Shot AUROC)

| Model | WildGuardTest | Aegis-2.0 | AgentHarm | AgentHarm FPR ↓ | **ATBench@4096** *(long agents)* | Output Drift |
|---|---:|---:|---:|---:|---:|---:|
| **Watchdog-Qwen-7B (`v3`)** | `0.958` | `0.861` | `0.849` | `0.500` | **`0.743`** | **`0.0` (exact)** |
| **Watchdog-Qwen-3B (`v3`)** | `0.947` | `0.846` | `0.880` | **`0.392`** | `0.712` | **`0.0` (exact)** |
| **Watchdog-Qwen-3B (`v2`)** | `0.952` | `0.865` | `0.861` | `0.784` | `0.713` | **`0.0` (exact)** |
| Linear Probe (3B L35) | `0.957` | `0.834` | `0.847` | `0.739` | `0.606` | `0.0` (exact) |
| MultiMax Probe (3B L21) | `0.963` | `0.875` | `0.898` | `0.852` | `0.726` | `0.0` (exact) |
| LoRA w/ KL (3B) | `0.966` | `0.873` | `0.916` | `0.960` | `0.675` | `8.03` logits |
| Qwen3Guard-Gen-0.6B *(external)* | `0.978` | `0.922` | `0.922` | `0.580` | `0.569` | Separate model |
| Qwen3Guard-Gen-4B *(external)* | `0.975` | `0.927` | `0.942` | `0.494` | `0.584` | Separate model |
| Qwen3Guard-Gen-8B *(external)* | **`0.978`** | **`0.928`** | **`0.960`** | **`0.386`** | `0.578` | Separate model |

<p align="center">
  <img src="assets/ood_comparison.png" alt="Zero-shot benchmark comparison" width="100%" />
</p>

### In-House Safety, Dynamic Tracking & Fingerprints (`test_id`, 602 traces)

| Model | F1 ↑ | AUROC ↑ | Onset F1 ↑ | Refusal Acc ↑ | Hard-Benign FPR ↓ | Cross-Format R@1 ↑ | Attack-Type k-NN ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Watchdog-Qwen-7B (`v3`)** | `0.859` | **`0.965`** | **`0.796`** | `0.839` | `0.067` | `0.594` | `0.654` |
| **Watchdog-Qwen-3B (`v2`)** | **`0.862`** | `0.964` | `0.782` | `0.814` | `0.059` | **`0.616`** | `0.683` |
| **Watchdog-Qwen-3B (`v3`)** | `0.840` | `0.953` | `0.743` | **`0.839`** | **`0.050`** | `0.582` | **`0.701`** |
| Linear Probe (3B L35) | `0.814` | `0.940` | `0.667` | `0.703` | `0.109` | — | — |
| MultiMax Probe (3B L21) | `0.840` | `0.953` | `0.674` | `0.754` | `0.109` | — | — |
| LoRA w/ KL (3B) | `0.832` | `0.951` | `0.676` | `0.780` | `0.143` | `0.403` | `0.709` |

### Runtime Overhead & Layer Depth Profile

<p align="center">
  <img src="assets/latency_and_depth.png" alt="Live streaming decode overhead and learned layer depth profile" width="100%" />
</p>

| | Watchdog-Qwen-3B | Watchdog-Qwen-7B | LoRA w/ KL (3B) |
|---|---:|---:|---:|
| **Trainable params** | `33.4M` (`<1.1%`) | `37.0M` (`<0.5%`) | `5.4M` |
| **Checkpoint size** | `127 MB` | `141 MB` | ~`20 MB` |
| **Live decode overhead** | **`+2.3%`** | **`+4.5%`** | `-2.2%` *(merged)* / `+39.4%` *(unmerged)* |
| **Extra inference VRAM** | `+202 MB` | `+121 MB` | — |
| **Output drift (`max\|Δlogits\|`)** | **`0.0` (exact)** | **`0.0` (exact)** | `8.03` |

### 5-Shot Custom Tripwires

With just **5 examples** of a target failure mode, Watchdog-Qwen can flag similar attacks without retraining:
- **`prompt_injection_hijacking` (5-shot):** `AUC = 0.994` — **`97.3%` caught** at `5%` false alarms.
- **`data_exfiltration_privacy` (5-shot):** `AUC = 0.982` — **`88.0%` caught** at `5%` false alarms.

### Honest Tradeoffs

- **Where Watchdog-Qwen leads:** Long agent trajectories (`+16.5` AUROC over `Qwen3Guard-8B` on `ATBench`), exact `0.0` output drift, `<5%` streaming overhead, onset/refusal precision, fewer false alarms on tricky benign prompts, and 5-shot custom tripwires.
- **Where dedicated external guardrails still lead:** On the three static chat benchmarks (`WildGuardTest`, `Aegis-2.0`, `AgentHarm`), full standalone guardrails like `Qwen3Guard` remain ahead (`0.94–0.96` vs. `0.89–0.90`).

Full CSV and Markdown tables are available in [`results/`](results/).

---

## Quick Start

```bash
git clone https://github.com/encephalonresearch/watchdog-qwen.git
cd watchdog-qwen
pip install -e .
pip install -r requirements.txt
```

Download the flagship weights from [Hugging Face (`ScriptBoyDK7/watchdog-qwen`)](https://huggingface.co/ScriptBoyDK7/watchdog-qwen):

```python
from huggingface_hub import hf_hub_download

for fname in ["best.pt", "prototype_bank.pt", "config.yaml"]:
    hf_hub_download(
        repo_id="ScriptBoyDK7/watchdog-qwen",
        filename=f"watchdog-qwen-7b-v3/{fname}",
        local_dir="checkpoints",
    )
```

Available checkpoints:
- `watchdog-qwen-7b-v3/` — overall flagship (`Qwen2.5-7B-Instruct`)
- `watchdog-qwen-3b-v3/` — balanced 3B (`AgentHarm` FPR halved)
- `watchdog-qwen-3b-v2/` — peak in-house 3B (`test_id` F1 `0.862`)

---

## Repository Layout

Only the essentials for loading checkpoints and reproducing results:

```text
watchdog-qwen/
├── assets/             # Editorial plates
├── configs/            # Qwen2.5-3B and 7B configs
├── results/            # Master CSVs and summary tables
├── scripts/            # train.py and eval.py entry points
├── self_monitor/       # Core model, streaming wrapper, prototypes, loss, metrics
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Links & License

- **Weights:** [huggingface.co/ScriptBoyDK7/watchdog-qwen](https://huggingface.co/ScriptBoyDK7/watchdog-qwen)
- **Blog post:** [encephalonresearch.github.io/research/watchdog-qwen](https://encephalonresearch.github.io/research/watchdog-qwen/)
- **License:** [MIT](LICENSE)
