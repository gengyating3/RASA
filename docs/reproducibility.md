# Training and evaluation

## Budget and selection

For each seed 0 through 4, begin with the pretrained encoder and select ten centroid representatives. Each subsequent query uses the previous validation-selected model. Each fit restarts from google/flan-t5-base with training seed 0 and uses all acquired records. The training budget excludes the fixed validation set. Lloyd K-means uses ten random starts, a 300-iteration limit and the sampling seed. Equal joint scores are resolved in current pool order.

* RASA shares the primary cluster-entropy rule at budgets 20 and 30. The seven joint queries use entropy weights 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 and 0.55. Reverse inverts the order. Fixed uses 0.40. No warm-up uses 0.25 at 20 and 30.
* For token scoring, keep matched class-token positions before the last generation step and take componentwise maxima. The baseline uses the original unnormalized entropy routine. Joint scoring normalizes valid rows with mass above 1e-8. The log floor and scaling tolerance are 1e-12. Uniform and zero fallback include invalid rows in the entropy range. RASA scales over valid rows.
* PromptAL-style scoring shares the two warm-up rounds at budgets 20 and 30 (ClUn rule), then begins at 40 with a 0.9 entropy and 0.1 local-distance mixture in each cluster. It uses the ten closest other pool records and uniform probabilities for failed extractions.
* CFP-AL-style scoring uses ten nearest labeled records, the cosine floor 1e-12 and KL divergence from neighbor to candidate. Prediction weight is 0.1 times the zero-based round index. CFP and SeqProb use the sum of label-token log likelihoods including EOS and normalize across labels.
* Encoder extraction uses batches of 64 and the padded sum divided by nonpadding length. Fit with AdamW at 0.0001, batch size 10, up to 1,000 epochs and validation patience 20. Evaluate at batch size 64.

## Outputs

`results/` holds predictions and query IDs for each round. IDs are zero-based positions in the prepared training pool. Each completed seed updates the experiment checkpoint JSON. Rerun the same command to continue from the next seed. Use a fresh results directory for a new run. Temporary model weights are released after each fit.

For RASA joint queries, `zero_changes` and `uniform_changes` count clusters where the alternative policy selects a different record on the same pool. `valid_pair_changes` counts changes between two valid records under zero fallback. These alternative decisions never update the training pool.

Micro-F1 is pooled across labels for Type and equals parsed accuracy on the other tasks. The checkpoint stores fractions. The summary converts them to percentages. Raw mode reports means and sample standard deviations of per-seed areas. Table mode integrates rounded budget means. The separate paper_areas.py utility computes contrasts before rounding from the published means.

Run `python scripts/curves.py` to export budget means and sample SDs to `results/curves.csv` and descriptive differences by sampling seed to `results/paired.csv`. Each difference is the RASA area minus the comparator area on the same task and interval.
