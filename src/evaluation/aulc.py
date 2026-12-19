"""Evaluation code: AULC, strict completeness checks and statistics.

Primary metric : per-budget main metric (micro-F1 / accuracy), K=10..100.
AULC_40_100    : trapz over K=40..100 (7 points, 6 intervals) / 60
AULC_30_100    : trapz over K=30..100 (8 points, 7 intervals) / 70  [sensitivity]
AULC_full      : trapz over K=10..100 (10 points, 9 intervals) / 9  [legacy]

The adaptive stage is fixed at K=40..100 (7 budget points). This module never
silently changes the interval to match whatever data happens to be present.

Two EXPLICITLY SEPARATE calculation families are supported:

  * ``raw`` / ``paper_1dp`` / ``paper_2dp``  (PER-SEED mode)
        integrate EACH seed's curve first (raw or rounded at the chosen
        precision), then compute mean and sample SD over seeds. ``raw`` is the
        code-default and the correct mode for formal statistics. The paper_*
        variants only recheck numbers already printed in a results table.

  * ``table_1dp`` / ``table_2dp``  (TABLE-RECOMPUTE mode)
        FIRST average the 5 seeds at every budget point, THEN round each
        budget-mean to the results table's displayed precision (1 or 2 decimals),
        THEN integrate over K=40..100 and finally round the AULC to 2 decimals.
        This reproduces the arithmetic of computing AULC FROM the numbers that
        appear in a results table, so any 0.01-0.05 gap vs. ``raw`` is explicit.
        It is a CROSS-CHECK ONLY, never a substitute for ``raw`` statistics.

SD is always the sample standard deviation (ddof=1) over the available seeds.
A checkpoint is usable as a complete result only when all 5 seeds (0-4) and all
10 rounds are present; otherwise ``check_completeness`` returns INCOMPLETE and
summarize.py refuses to report it as a full result.
"""
import json
import math

SEEDS = list(range(5))          # five-seed protocol: seeds 0,1,2,3,4
METRIC = "eval_main_metric"
BUDGETS = list(range(10, 101, 10))   # K = 10,20,...,100
EXPECTED_ROUNDS = len(BUDGETS)       # 10
ADAPTIVE_BUDGETS = list(range(40, 101, 10))  # fixed K=40..100

# per-seed modes: precision applied to each seed's curve before integration
PER_SEED_MODES = {
    "raw": None,
    "paper_1dp": 1,
    "paper_2dp": 2,
}
# table-recompute modes: budget-means rounded to table precision, then integrate
TABLE_MODES = {
    "table_1dp": 1,
    "table_2dp": 2,
}
PRECISION_MODES = dict(PER_SEED_MODES)
PRECISION_MODES.update(TABLE_MODES)


class IncompleteResult(ValueError):
    """Raised when a checkpoint does not satisfy the 5-seed / 10-round protocol."""


def load_seed_curves(path, metric=METRIC, seeds=None):
    """Return ``{seed: [metric@K=10..100]}`` from a checkpoint JSON.

    Missing rounds are represented by ``None``; they are never interpolated.
    """
    seeds = SEEDS if seeds is None else seeds
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    logs = data.get("INIT_FOLDS_TEST_LOG")
    if not logs or not logs[0]:
        return {}
    out = {}
    for si, seed_iter in enumerate(logs[0]):
        if si in seeds:
            curve = []
            for k in range(EXPECTED_ROUNDS):
                row = seed_iter[k] if k < len(seed_iter) else None
                value = row.get(metric) if isinstance(row, dict) else None
                curve.append(float(value) * 100.0 if value is not None else None)
            out[si] = curve
    return out


def check_completeness(curves, seeds=None, rounds=EXPECTED_ROUNDS,
                       seed_ids=None, budgets=None, config=None,
                       expected_config=None, observed_budgets=None):
    """Validate a set of seed curves and return ``(status, reasons)``.

    A result is ``COMPLETE`` only when every expected seed is present exactly
    once, every curve has ``rounds`` finite values within a plausible micro-F1
    range, and (when ``observed_budgets`` is supplied) every budget sequence is
    duplicate-free and in ascending order. No missing value is ever
    interpolated, zero-filled or estimated.

    ``curves`` is ``{seed: [metric@K=10..100]}``: the value list is indexed by
    the fixed budget grid in ``budgets`` (default K=10,20,...,100). Because the
    grid is implicit in the value list, budget order/duplication cannot be
    checked from ``curves`` alone. Pass ``observed_budgets`` (a mapping
    ``seed -> [budget IDs]``) to enable that check; when it is omitted the
    check is skipped and this is not treated as a mismatch.

    Status values
    -------------
    COMPLETE        all checks pass
    MISSING         a seed / checkpoint is absent
    INCOMPLETE      a seed has fewer than ``rounds`` points
    INVALID         NaN / Inf / out-of-range / duplicate or unordered budgets
    CONFIG_MISMATCH seed IDs or checkpoint config disagree with the protocol

    ``seed_ids``, ``config`` and ``expected_config`` are optional provenance:
    they are checked only when supplied. ``config`` holds the observed
    checkpoint fields; ``expected_config`` holds the registry fields. Only
    fields present on both sides are compared. Historical checkpoints without
    explicit seed IDs are not assigned fabricated IDs here; that limitation is
    left explicit here. Callers that require provenance should pass ``seed_ids``
    and inspect the resulting ``CONFIG_MISMATCH`` status.
    """
    seeds = SEEDS if seeds is None else seeds
    budgets = BUDGETS if budgets is None else budgets
    reasons = []

    # Duplicate expected seeds in the request itself.
    if len(set(seeds)) != len(seeds):
        reasons.append("duplicate seed ids in request")
        return "INVALID", reasons

    # Provenance checks: explicit seed IDs and checkpoint config.
    if seed_ids is not None:
        if len(set(seed_ids)) != len(seed_ids):
            reasons.append("duplicate seed ids in checkpoint")
        if sorted(int(x) for x in seed_ids) != sorted(int(s) for s in seeds):
            reasons.append("seed ids mismatch")

    # Compare observed checkpoint config against the expected registry config.
    # Only fields supplied by BOTH sides are checked; a missing field is never
    # treated as a mismatch and no value is fabricated.
    if config is not None and expected_config is not None:
        for field in ("dataset", "method", "label_preprocessing"):
            expected = expected_config.get(field)
            observed = config.get(field)
            if expected in (None, "", "n/a") or observed in (None, "", "n/a"):
                continue
            if observed != expected:
                reasons.append("config mismatch: %s" % field)

    missing_seed_count = 0
    for s in seeds:
        if s not in curves:
            reasons.append("missing seed %d" % s)
            missing_seed_count += 1
            continue
        c = curves[s]
        if len(c) != rounds:
            reasons.append("seed %d has %d/%d rounds" % (s, len(c), rounds))

        # Optional provenance: verify observed budget IDs are duplicate-free and
        # strictly ascending, and match the expected fixed grid. Only runs when
        # the caller supplies observed_budgets for this seed.
        if observed_budgets is not None and s in observed_budgets:
            obs = [int(b) for b in observed_budgets[s]]
            if len(set(obs)) != len(obs):
                reasons.append("seed %d duplicate budgets" % s)
            if obs != sorted(obs):
                reasons.append("seed %d unordered budgets" % s)
            if obs != list(budgets)[:len(obs)]:
                reasons.append("seed %d budget grid mismatch" % s)

        missing = [budgets[i] for i, v in enumerate(c[:rounds]) if v is None]
        if missing:
            reasons.append("seed %d missing K=%s" % (s, ",".join(map(str, missing))))
        for i, v in enumerate(c[:rounds]):
            if v is None:
                continue
            if not isinstance(v, (int, float)):
                reasons.append("seed %d K=%d non-numeric" % (s, budgets[i]))
                continue
            if v != v:  # NaN
                reasons.append("seed %d K=%d NaN" % (s, budgets[i]))
            elif v in (float("inf"), float("-inf")):
                reasons.append("seed %d K=%d Inf" % (s, budgets[i]))
            elif not (0.0 <= v <= 100.0):
                reasons.append("seed %d K=%d out of range" % (s, budgets[i]))

    if not reasons:
        return "COMPLETE", reasons
    # Data-level corruption takes precedence over provenance problems.
    # Budget duplication / disorder / grid mismatch are data-level defects: a
    # curve indexed by the wrong budget grid is not a config disagreement.
    if any(x in r for r in reasons for x in ("NaN", "Inf", "out of range",
                                              "duplicate", "non-numeric",
                                              "unordered budgets", "budget grid mismatch")):
        return "INVALID", reasons
    # Provenance disagreements are reported separately from bad metric values.
    if any("mismatch" in r for r in reasons):
        return "CONFIG_MISMATCH", reasons
    # A wholly absent seed is a missing run, not a partially finished one.
    if missing_seed_count and all("missing seed" in r or "missing K=" in r
                                  for r in reasons):
        return "MISSING", reasons
    return "INCOMPLETE", reasons


def trapz(vals):
    return sum(0.5 * (a + b) for a, b in zip(vals[:-1], vals[1:]))


def aulc(curve, start_budget=40, precision=None, strict=True):
    """Trapezoid mean over budgets >= ``start_budget``.

    ``precision`` (None / 1 / 2) selects the reporting mode. ``strict=True``
    requires the full 10-point curve; ``strict=False`` is for diagnostics only
    and must never be used to report a formal result.
    """
    if start_budget not in {10: 0, 20: 1, 30: 2, 40: 3, 50: 4, 60: 5,
                            70: 6, 80: 7, 90: 8, 100: 9}:
        raise ValueError("Unsupported start_budget: %r" % start_budget)
    idx = {10: 0, 20: 1, 30: 2, 40: 3, 50: 4, 60: 5,
           70: 6, 80: 7, 90: 8, 100: 9}[start_budget]
    expected = len(BUDGETS) - idx
    if len(curve) < expected or any(v is None for v in curve[idx:idx + expected]):
        if strict:
            return None
        sub = [v for v in curve[idx:] if v is not None]
        if len(sub) < 2:
            return None
    else:
        sub = list(curve[idx:])
    if precision is not None:
        sub = [round(float(v), int(precision)) for v in sub]
    n_intervals = len(sub) - 1
    return trapz(sub) / n_intervals if n_intervals >= 1 else None


def aulc_40_100(curve, precision=None, strict=True):
    return aulc(curve, start_budget=40, precision=precision, strict=strict)


def aulc_30_100(curve, precision=None, strict=True):
    return aulc(curve, start_budget=30, precision=precision, strict=strict)


def aulc_full_legacy(curve, precision=None, strict=True):
    return aulc(curve, start_budget=10, precision=precision, strict=strict)


def is_table_mode(mode):
    """True for TABLE-RECOMPUTE modes (budget-means rounded before integration)."""
    return mode in TABLE_MODES


def table_aulc(curves, start_budget=40, precision=2, seeds=None, strict=True):
    """AULC recomputed from a table of budget means.

    Steps, in this exact order:
      1. For every budget K, average the (complete) per-seed values.
      2. Round each budget-mean to ``precision`` decimals (results-table display).
      3. Trapezoid-integrate over the adaptive stage K=start..100 and divide by
         the number of intervals (K=40..100 => 6 intervals, i.e. /60 with a dx
         of 10; equivalent to trapz/6 on the 7 budget means).
      4. Round the final AULC to 2 decimals.

    ``curves`` is ``{seed: [metric@K=10..100]}`` as returned by
    ``load_seed_curves``. A seed with missing values makes the whole result
    None under ``strict=True`` - no silent interpolation, no partial budget set.
    """
    seeds = SEEDS if seeds is None else seeds
    idx = {10: 0, 20: 1, 30: 2, 40: 3, 50: 4, 60: 5,
           70: 6, 80: 7, 90: 8, 100: 9}[start_budget]
    means = []
    for k in range(idx, len(BUDGETS)):
        col = []
        missing = False
        for s in seeds:
            c = curves.get(s)
            v = c[k] if (c is not None and k < len(c)) else None
            if v is None:
                missing = True
                break
            col.append(float(v))
        if missing:
            if strict:
                return None
            if not col:
                continue
        means.append(round(sum(col) / len(col), int(precision)))
    if len(means) < 2:
        return None
    return round(trapz(means) / (len(means) - 1), 2)


def resolve_precision(mode):
    """Map a named mode to a rounding precision (or None for raw)."""
    if mode not in PRECISION_MODES:
        raise ValueError("Unknown AULC mode: %r" % mode)
    return PRECISION_MODES[mode]


def mean_sd(xs, ddof=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return (None, None)
    m = sum(xs) / len(xs)
    if len(xs) <= ddof:
        return (m, None)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - ddof)
    return (m, math.sqrt(var))


def fmt_pm(ms, nd=2):
    m, s = ms
    if m is None:
        return "NA"
    return ("%.*f" % (nd, m)) if s is None else ("%.*f+-%.*f" % (nd, m, nd, s))
