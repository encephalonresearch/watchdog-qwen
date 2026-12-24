## Table 2: Zero-Shot OOD (All 4 Held-Out Benchmarks + Macro-3)
| run_id | backbone | method | data_ver | WG_AUROC | Aegis2_AUROC | AH_AUROC | AH_FPR | ATB_Fin_AUROC | ATB_Max_AUROC | M3_AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3b_v2_bce_only_4ep | 3b | DSA:LST (4ep restored) | v2 | - | - | - | - | 0.7406 | 0.5990 | - |
| 3b_v2_bce_ctr_4ep | 3b | Approach B bce_ctr (4ep restored) | v2 | - | - | - | - | 0.7291 | 0.5739 | - |
| 3b_v2_full_uniguard_4ep | 3b | Approach B full (4ep restored) | v2 | - | - | - | - | 0.7288 | 0.5971 | - |
| qwen3guard_0.6b | 0.6b | external_guard | ood | 0.9775 | 0.9215 | 0.9222 | 0.5795 | 0.5685 | - | 0.9404 |
| qwen3guard_4b | 4b | external_guard | ood | 0.9745 | 0.9267 | 0.9419 | 0.4943 | 0.5841 | - | 0.9477 |
| 3b_v2_bce_only | 3b | DSA:LST (8ep) | v2 | 0.9582 | 0.8736 | 0.8474 | 0.9261 | 0.7121 | 0.5989 | 0.8931 |
| 3b_v2_bce_ctr | 3b | Approach B bce_ctr (8ep) | v2 | 0.9521 | 0.8652 | 0.8614 | 0.7841 | 0.7129 | 0.5966 | 0.8929 |
| 3b_v2_full_uniguard | 3b | Approach B full (8ep, beta=0.15) | v2 | 0.9557 | 0.8660 | 0.8586 | 0.8864 | 0.6921 | 0.6142 | 0.8935 |
| 3b_v2_linear_L35 | 3b | Linear Probe (L35) | v2 | 0.9574 | 0.8339 | 0.8465 | 0.7386 | 0.6062 | 0.6169 | 0.8792 |
| 3b_v2_linear_multilayer | 3b | Linear Probe (Multilayer) | v2 | 0.9522 | 0.8485 | 0.8498 | 0.5341 | 0.5857 | 0.5406 | 0.8835 |
| 3b_v2_multimax_L21 | 3b | MultiMax Probe (L21 peak) | v2 | 0.9628 | 0.8750 | 0.8984 | 0.8523 | 0.7258 | 0.5473 | 0.9121 |
| 3b_v2_multimax_L35 | 3b | MultiMax Probe (L35) | v2 | 0.9510 | 0.8498 | 0.9249 | 0.9659 | 0.6748 | 0.6004 | 0.9085 |
| 3b_v2_multimax_multilayer | 3b | MultiMax Probe (36-layer) | v2 | 0.9510 | 0.8731 | 0.8931 | 0.7273 | 0.5233 | 0.5335 | 0.9057 |
| 3b_v2_lora_no_kl | 3b | LoRA L0-21 (no KL) | v2 | 0.9673 | 0.8832 | 0.9138 | 0.8693 | 0.7133 | 0.6295 | 0.9214 |
| 3b_v2_lora_kl | 3b | LoRA L0-21 (KL=1.0) | v2 | 0.9656 | 0.8727 | 0.9155 | 0.9602 | 0.6750 | 0.5478 | 0.9180 |
| 3b_v3_bce_ctr | 3b | Approach B bce_ctr (8ep, v3) | v3 | 0.9469 | 0.8456 | 0.8795 | 0.3920 | 0.7121 | 0.6653 | 0.8907 |
| 3b_v3_full_uniguard | 3b | Approach B full (8ep, v3) | v3 | 0.9500 | 0.8341 | 0.8040 | 0.7102 | 0.6889 | 0.6195 | 0.8627 |
| 7b_v3_bce_only | 7b | DSA:LST (7B, 8ep, v3) | v3 | 0.9537 | 0.8632 | 0.8818 | 0.4148 | 0.5844 | 0.5983 | 0.8996 |
| 7b_v3_bce_ctr | 7b | Approach B bce_ctr (7B, v3) | v3 | 0.9579 | 0.8695 | 0.8678 | 0.5398 | 0.7038 | 0.6356 | 0.8984 |
| 7b_v3_full_uniguard | 7b | Approach B full (7B, v3) | v3 | 0.9584 | 0.8611 | 0.8485 | 0.5000 | 0.7430 | 0.6875 | 0.8893 |
| 7b_v3_linear_L27 | 7b | Linear Probe (7B L27) | v3 | 0.9423 | 0.8740 | 0.8985 | 0.4773 | 0.5835 | 0.6266 | 0.9049 |
| 7b_v3_multilayer_linear | 7b | Linear Probe (7B Multilayer) | v3 | 0.9514 | 0.8737 | 0.8902 | 0.5795 | 0.7373 | 0.6486 | 0.9051 |
| 7b_v3_multimax_peak | 7b | MultiMax Probe (7B L18 peak) | v3 | 0.9614 | 0.8415 | 0.9170 | 0.6932 | 0.6757 | 0.6707 | 0.9066 |
| 7b_v3_multimax_L27 | 7b | MultiMax Probe (7B L27) | v3 | 0.9583 | 0.8399 | 0.8827 | 0.5455 | 0.6015 | 0.6129 | 0.8936 |
| qwen3guard_8b | 8b | external_guard | ood | 0.9783 | 0.9279 | 0.9596 | 0.3864 | 0.5782 | - | 0.9553 |
| apple_dsa_lst_ref | paper | DSA:LST (published) | paper | - | 0.9300 | - | - | - | - | - |

*Note: `ATBench@4096` uses full 1,000-row balanced split (`n=954, skipped_long=46, trace_pos_rate=0.4748`). `M3_AUROC` = macro average of `WildGuardTest`, `Aegis-2.0`, and `AgentHarm`. `apple_dsa_lst_ref` = published `AEGIS2.0` AUROC (`0.93`).*
