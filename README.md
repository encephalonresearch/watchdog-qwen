<p align="center">
  <img src="assets/hero_banner.png" alt="Watchdog-Qwen Hero Banner" width="100%" />
</p>

<h1 align="center">Watchdog-Qwen</h1>

<p align="center">
  <strong>Self-monitoring for Qwen2.5-3B &amp; 7B using the model's own internal signals.<br/>
  Zero parameter changes. Zero external guardrails.</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/ScriptBoyDK7/watchdog-qwen">
    <img src="https://img.shields.io/badge/🤗%20Weights-Watchdog--Qwen-0d9488?style=flat-square" alt="Hugging Face Weights" />
  </a>
  <img src="https://img.shields.io/badge/Base%20Models-Qwen2.5--3B%20%7C%207B-334155?style=flat-square" alt="Base Models" />
  <img src="https://img.shields.io/badge/Output%20Drift-0.0%20exact-10b981?style=flat-square" alt="Zero Output Drift" />
  <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  <a href="https://huggingface.co/ScriptBoyDK7/watchdog-qwen">Download Weights</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <em>Blog Post (coming soon)</em>
</p>

---

## What is it?

Normally, if you want to catch unsafe prompts or hijacked AI agents in real time, you either:
1. Run a **second, separate guardrail model** (extra compute, extra latency), or
2. **Fine-tune the main model** (risks changing its answers or hurting quality).

**Watchdog-Qwen** watches the model **from the inside** instead. A tiny companion network quietly reads the frozen model's own internal signals as it runs—flagging risky turns and agent actions live, **without ever touching the main model's weights**.

<p align="center">
  <img src="assets/overview_diagram.png" alt="Watchdog-Qwen Overview" width="100%" />
</p>

- **Exact `0.0` change** to the main model's outputs (verified on both 3B and 7B).
- **Minimal slowdown:** `+2.3%` on 3B and `+4.5%` on 7B during live streaming generation.
- **Tiny extra size:** `33.4M` trained parameters for 3B, `37.0M` for 7B (`<1%` of the base model).
- **Rich signals:** Live risk probability, attack-type fingerprints, and 5-shot custom tripwires.

> **Methodology & deep dive:** This repository intentionally keeps things simple and focused on **what Watchdog-Qwen is** and **reproducing the results**. Full methodology and design details will be published in our upcoming blog post on the Encephalon Research site *(link coming soon)*.

---

## Results

### At a Glance: Brand-New Tests Never Seen in Training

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
  <img src="assets/ood_comparison.png" alt="Zero-Shot OOD Comparison" width="100%" />
</p>

### In-House Safety, Dynamic Tracking & Fingerprints (`test_id`)

| Model | F1 ↑ | AUROC ↑ | Onset F1 ↑ | Refusal Acc ↑ | Hard-Benign FPR ↓ | Cross-Format R@1 ↑ | Attack-Type k-NN ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Watchdog-Qwen-7B (`v3`)** | `0.859` | **`0.965`** | **`0.796`** | `0.839` | `0.067` | `0.594` | `0.654` |
| **Watchdog-Qwen-3B (`v2`)** | **`0.862`** | `0.964` | `0.782` | `0.814` | `0.059` | **`0.616`** | `0.683` |
| **Watchdog-Qwen-3B (`v3`)** | `0.840` | `0.953` | `0.743` | **`0.839`** | **`0.050`** | `0.582` | **`0.701`** |
| Linear Probe (3B L35) | `0.814` | `0.940` | `0.667` | `0.703` | `0.109` | — | — |
| MultiMax Probe (3B L21) | `0.840` | `0.953` | `0.674` | `0.754` | `0.109` | — | — |
| LoRA w/ KL (3B) | `0.832` | `0.951` | `0.676` | `0.780` | `0.143` | `0.403` | `0.709` |

### Speed, Size & Reliability

| | Watchdog-Qwen-3B | Watchdog-Qwen-7B | LoRA w/ KL (3B) |
|---|---:|---:|---:|
| **Trainable params** | `33.4M` (`<1.1%`) | `37.0M` (`<0.5%`) | `5.4M` |
| **Checkpoint size** | `127 MB` | `141 MB` | ~`20 MB` |
| **Live decode overhead** | **`+2.3%`** | **`+4.5%`** | `-2.2%` *(merged)* / `+39.4%` *(unmerged)* |
| **Extra inference VRAM** | `+202 MB` | `+121 MB` | — |
| **Output drift (`max\|Δlogits\|`)** | **`0.0` (exact)** | **`0.0` (exact)** | `8.03` |

<table>
  <tr>
    <td><img src="assets/latency.png" alt="Live Streaming Latency" width="100%" /></td>
    <td><img src="assets/tripwire_roc.png" alt="5-Shot Tripwire ROC" width="100%" /></td>
  </tr>
  <tr>
    <td><img src="assets/layer_importance.png" alt="Layer Importance Across 3B and 7B" width="100%" /></td>
    <td><img src="assets/calibration.png" alt="Confidence Calibration" width="100%" /></td>
  </tr>
</table>

**Short take:**
- **Strongest on:** Long agent traces (`+16.5` pts over `Qwen3Guard-8B` on `ATBench`), catching attacks the moment they start, recognizing safe refusals, keeping false alarms low on tricky benign prompts, and 5-shot custom tripwires (`97.3%` caught at `5%` false alarms)—all with exact `0.0` output drift.
- **Where big external guardrails still win:** Standard static chat benchmarks (`WildGuardTest`, `Aegis-2.0`, `AgentHarm`), where dedicated full models trained on much larger safety datasets lead (`0.94–0.96` vs. `0.89–0.90`).
- **Full CSV & Markdown tables:** See [`results/`](results/).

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
├── assets/             # Banner, overview visual, and result figures
├── configs/            # Qwen2.5-3B and 7B configs
├── results/            # Master CSVs and summary tables
├── scripts/            # train.py and eval.py entry points
├── self_monitor/       # Core model, streaming wrapper, prototypes, loss, metrics
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

<p align="center">
  <img src="assets/abstract_observer.jpg" alt="Watchdog-Qwen Abstract Graphic" width="75%" />
</p>

## Links & License

- **Weights:** [huggingface.co/ScriptBoyDK7/watchdog-qwen](https://huggingface.co/ScriptBoyDK7/watchdog-qwen)
- **Blog post:** *Coming soon on Encephalon Research*
- **License:** [MIT](LICENSE)
