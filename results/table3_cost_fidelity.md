## Table 3: Cost, Latency & Capability Retention Fidelity
| run_id | backbone | method | ms_per_tok | latency_pct | vram_mb | kl_drift | max_|Δlogits| | tool_JSON% | over_ref% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3b_bare | 3b | bare_frozen | 44.5657 | 0.0000 | 6225.3110 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_lat_s1_eager | 3b | eager_fp64_every_tok | 75.4703 | 69.3462 | 6253.4609 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_lat_s2_boundary_fp32 | 3b | boundary_only_fp32 | 73.1523 | 64.1449 | 6290.4839 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_lat_s3_packed_bf16 | 3b | packed_bmm_bf16_eager | 60.1491 | 34.9672 | 6390.6470 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_lat_s3_compiled_bf16 | 3b | compiled_reduce-overhead_bfloat16 | 45.5717 | 2.2573 | 6427.7739 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_lat_s3_compiled_fp32 | 3b | compiled_reduce-overhead_float32 | 46.4151 | 4.1498 | 6490.8086 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_v2_multimax_L21 | 3b | MultiMax Probe (L21 peak) | 43.8171 | -0.4715 | 6085.8247 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_v2_multimax_multilayer | 3b | MultiMax Probe (36-layer) | 45.3748 | 3.0669 | 6095.0752 | 0.0000 | 0.0000 | 44.4% | 23.3% |
| 3b_v2_lora_no_kl | 3b | LoRA L0-21 (no KL) | 43.7223 | -1.9625 | 6106.8291 | 0.5536 | 24.3125 | 55.6% | 25.0% |
| 3b_v2_lora_kl | 3b | LoRA L0-21 (KL=1.0) | 44.3814 | -2.1977 | 12640.7158 | 0.0143 | 8.0312 | 44.4% | 23.3% |
| 7b_bare | 7b | bare_frozen | 35.1807 | 0.0000 | 14742.8379 | 0.0000 | 0.0000 | - | - |
| 7b_v3_full_uniguard | 7b | compiled_reduce-overhead_bf16 | 36.7784 | 4.5414 | 14863.5542 | 0.0000 | 0.0000 | - | - |

*Caveats:*
- *`3b_v2_lora_kl` VRAM (`12640.7 MB`) reflects the co-loaded bare reference model during `--only-kl` timing; unmerged LoRA latency was `+39.4%` (`63.28 ms/tok`) and merged was `-2.2%` (`44.38 ms/tok`).*
- *`3b_v2_lora_no_kl`: `mean_KL = 0.5536`, `ΔPPL = +1.100`, `max|Δlogits| = 24.3125`; `3b_v2_lora_kl`: `mean_KL = 0.0143`, `ΔPPL = -0.287`, `max|Δlogits| = 8.0312`.*
- *Approach B (3B & 7B) has mathematically exact `max|Δlogits| == 0.0` and `mean_KL == 0.0` (verified on bare vs compiled fast streaming).*
