# Experiment index

Each command runs one five-seed trajectory set from the repository root. Repeated reference curves share an experiment key.

| Tables | Query rule | Command |
|---|---|---|
| 2 | rasa | `python scripts/run_variant.py rasa_mpqat MPQA-T full 5` |
| 2 | rep_clun | `python scripts/run_variant.py baseline_mpqat MPQA-T full 5` |
| 2, 4 | rasa | `python scripts/run_variant.py rasa_mpqap MPQA-P full 5` |
| 2 | rep_clun | `python scripts/run_variant.py baseline_mpqap MPQA-P full 5` |
| 2, 4, 5 | rasa | `python scripts/run_variant.py rasa_mpqai MPQA-I full 5` |
| 2, 5 | rep_clun | `python scripts/run_variant.py baseline_mpqai MPQA-I full 5` |
| 2, 4 | rasa | `python scripts/run_variant.py rasa_agnews AGNEWS full 5` |
| 2 | rep_clun | `python scripts/run_variant.py baseline_agnews AGNEWS full 5` |
| 2 | rasa | `python scripts/run_variant.py rasa_amzn AMZN-EN full 5` |
| 2 | rep_clun | `python scripts/run_variant.py baseline_amzn AMZN-EN full 5` |
| 4 | fixed_weight | `python scripts/run_variant.py mpqa_i_fixed_weight MPQA-I full 5` |
| 4 | reverse_schedule | `python scripts/run_variant.py mpqa_i_reverse_schedule MPQA-I full 5` |
| 4 | without_warmup | `python scripts/run_variant.py mpqa_i_without_warmup MPQA-I full 5` |
| 5 | fallback | `python scripts/run_variant.py mpqa_i_fallback MPQA-I full 5` |
| 5 | seqprob_baseline | `python scripts/run_variant.py mpqa_i_seqprob_baseline MPQA-I full 5` |
| 5 | seqprob_rasa | `python scripts/run_variant.py mpqa_i_seqprob_rasa MPQA-I full 5` |
| 4 | reverse_schedule | `python scripts/run_variant.py mpqa_p_reverse_schedule MPQA-P full 5` |
| 4 | fixed_weight | `python scripts/run_variant.py agnews_fixed_weight AGNEWS full 5` |
| 4 | reverse_schedule | `python scripts/run_variant.py agnews_reverse_schedule AGNEWS full 5` |
| 4 | without_warmup | `python scripts/run_variant.py agnews_without_warmup AGNEWS full 5` |
| 4 | fixed_weight | `python scripts/run_variant.py mpqa_p_fixed_weight MPQA-P full 5` |
| 4 | without_warmup | `python scripts/run_variant.py mpqa_p_without_warmup MPQA-P full 5` |
| 5 | uniform_treatment | `python scripts/run_variant.py mpqa_i_uniform_treatment MPQA-I full 5` |
| 2 | promptal_adapted | `python scripts/run_variant.py mpqa_i_promptal_adapted MPQA-I full 5` |
| 2 | promptal_adapted | `python scripts/run_variant.py agnews_promptal_adapted AGNEWS full 5` |
| 2 | cfp_al_adapted | `python scripts/run_variant.py mpqa_i_cfp_al_adapted MPQA-I full 5` |
| 2 | cfp_al_adapted | `python scripts/run_variant.py agnews_cfp_al_adapted AGNEWS full 5` |
| 2 | random | `python scripts/run_variant.py random MPQA-I full 5` |
| 2 | rep_un | `python scripts/run_variant.py rep_un MPQA-I full 5` |
| 2 | rep_rep | `python scripts/run_variant.py rep_rep MPQA-I full 5` |
| 2 | random | `python scripts/run_variant.py agnews_random AGNEWS full 5` |
| 2 | rep_un | `python scripts/run_variant.py agnews_rep_un AGNEWS full 5` |
| 2 | rep_rep | `python scripts/run_variant.py agnews_rep_rep AGNEWS full 5` |
