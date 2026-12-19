# Training and evaluation

## Budget and selection

For each seed 0 through 4, begin with the pretrained encoder and select ten centroid representatives. Each subsequent query uses the previous validation-selected model. Each fit restarts from google/flan-t5-base with training seed 0 and uses all acquired records. The training budget excludes the fixed validation set. Lloyd K-means uses ten random starts, a 300-iteration limit and the sampling seed. Equal joint scores are resolved in current pool order.

* RASA shares the primary cluster-entropy rule at budgets 20 and 30. The seven joint queries use entropy weights 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 and 0.55. Reverse inverts the order. Fixed uses 0.40. No warm-up uses 0.25 at 20 and 30.
* For token scoring, keep matched class-token positions before the last generation step and take componentwise maxima. The baseline uses the original unnormalized entropy routine. Joint scoring normalizes valid rows with mass above 1e-8. The log floor and scaling tolerance are 1e-12. Uniform and zero fallback include invalid rows in the entropy range. RASA scales over valid rows.
* PromptAL-style scoring has no warm-up: the shared representative cold start ends at K=10, and from the batch ending at K=20 onward every round uses a 0.9 entropy and 0.1 local-distance mixture with K-means quotas. Invalid rows receive uniform class probabilities. The distance term averages the ten nearest other pool records (eleven retrieved, the zero-distance self-match discarded); entropy and distance are min-max scaled separately. Neighbours are computed in bounded blocks, so no full distance matrix is built.
* CFP-AL-style scoring has no warm-up: after the shared cold start it runs from the batch ending at K=20 onward. It uses the real accumulated labelled set (10, 20, ..., 90 records) recomputed with the previous validation-selected model; ten nearest labelled neighbours by Euclidean distance, the cosine floor 1e-12, and KL divergence from neighbour to candidate. Feature and prediction scores are min-max scaled separately, then combined as (1 - 0.1t) F + 0.1t P at round t = 1,...,9. CFP and SeqProb use the complete-label conditional log probability: the sum of teacher-forced target-token log likelihoods including EOS once, excluding padding and the decoder start token, with no length normalization and a stable log-sum-exp across labels. Query IDs never expose unlabelled targets.
* Encoder extraction uses batches of 64 and the padded sum divided by nonpadding length. Fit with AdamW at 0.0001, batch size 10, up to 1,000 epochs and validation patience 20. Evaluate at batch size 64.

## Shared selection rules across both execution paths

The arithmetic of every acquisition rule is defined once in
`src/methods/selection.py`. The self-contained notebooks embed the same source
through `src/methods/selection_notebook_core.py` and the generator
`scripts/generate_notebook_core.py`; each notebook carries a generated cell
that redefines the `sample_*` wrappers in terms of that core. After changing a
rule, run the generator, then the parity suite:

```bash
python scripts/generate_notebook_core.py
python -m unittest discover -s tests -v
```

`tests/test_selection_parity.py` executes the notebook-embedded functions and
the shared module on identical candidate IDs, labelled IDs, encoder vectors,
class probabilities, seeds, rounds and clustering parameters. It compares the
selected IDs, the remaining pool order, the uncertainty / representativeness /
joint scores, invalid-score handling and weight schedules for every paper
method across five seeds and ten rounds. The self-contained notebooks need no
package import at run time; the generator is a maintenance tool, not a runtime
dependency.

## Outputs

`results/` holds predictions and query IDs for each round. IDs are zero-based positions in the prepared training pool. Each completed seed updates the experiment checkpoint JSON. Rerun the same command to continue from the next seed. Use a fresh results directory for a new run. Temporary model weights are released after each fit.

For RASA joint queries, `zero_changes` and `uniform_changes` count clusters where the alternative policy selects a different record on the same pool. `valid_pair_changes` counts changes between two valid records under zero fallback. These alternative decisions never update the training pool.

Micro-F1 is pooled across labels for Type and equals parsed accuracy on the other tasks. The checkpoint stores fractions. The summary converts them to percentages. Raw mode reports means and sample standard deviations of per-seed areas. Table mode integrates rounded budget means. The separate paper_areas.py utility computes contrasts before rounding from the published means.

Run `python scripts/curves.py` to export budget means and sample SDs to `results/curves.csv` and descriptive differences by sampling seed to `results/paired.csv`. Each difference is the RASA area minus the comparator area on the same task and interval.
