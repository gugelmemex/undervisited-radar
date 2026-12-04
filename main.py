"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from the input directory and writes a ranked list
of at most 10 eligible games (visits < 25,000) judged most likely to reach
100,000 total visits within 30 days after the snapshot.

Method
------
A logistic-regression scorer fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts).  Each game is described by features
of its 14-day visit history: recent level, exponential growth rates over
the full window and the last week, growth ratios, how much of its traffic
sits in the last days (new-launch bursts), a one-day-spike measure
(discounted: spikes fade), staying-power signals (favorites share and
average session length, which make growth persist), age, and the distance
still needed to reach 100,000 visits.  One feature projects the recent
trend forward 30 days with a slowly decaying growth rate and compares the
projection with the visits still needed.  A snapshot-level "drift"
feature (median growth of established games) captures the kind of week:
viral weeks lift the whole platform, no-breakout weeks sag.

Decision layer
--------------
Games are sorted by estimated breakout probability.  The list length is
chosen to maximise the expected contest score: with lambda = sum of all
probabilities (the expected number of breakouts) treated as a Poisson
mean, the expected score of every prefix length 0..10 is computed under
the contest's rank weights 1/log2(i+1) and its denominator rule, and the
best prefix wins, with a floor of 3 picks so a real week is never
answered with a token list.  One exception: when the platform drift is
strongly negative and the expected breakout count is low, the snapshot
looks like a no-breakout week, where any pick scores 0, so the program
answers with the empty list.

The program is deterministic: fixed constants, no clock, no randomness,
and probability ties are broken by game id.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted logistic-regression constants (from the practice snapshots).
# FEATURE_MEAN / FEATURE_STD standardise each feature; WEIGHTS are the
# fitted coefficients in standardised space; BIAS is the intercept.
# ---------------------------------------------------------------------------
BIAS = -4.95096
FEATURE_MEAN = [
    4.68177, 1.47545, 0.60146, 0.15252, 0.14552, 0.35174, 0.14268,
    0.67794, 0.52467, 1.38987, 3.57277, 8.05943, -0.01521, -2.89308,
    0.08523, 0.23329, -0.07266, 4.69669, 0.22986, 0.12269, 0.52512,
    0.85226, 3.36401,
]
FEATURE_STD = [
    1.58916, 2.42192, 1.71392, 0.86941, 1.43073, 0.26643, 0.17876,
    0.80260, 0.29847, 0.77481, 1.58174, 1.31632, 0.20327, 2.33810,
    0.51916, 1.35151, 1.00584, 1.61479, 0.20018, 0.21457, 0.90926,
    0.28770, 1.62190,
]
WEIGHTS = [
    0.28999, -0.15258, -0.09533, 0.32276, -0.22518, -0.01886, 0.17154,
    -0.87248, 0.30078, 0.17438, -0.03243, 0.06893, 0.21186, 0.62086,
    0.10440, 0.21407, 0.48626, 0.44611, 0.04125, 0.13285, 0.35426,
    0.45845, -0.25358,
]

# Rank weights of the contest score: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1).
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]

# No-breakout detector: platform drift below this, together with a low
# expected breakout count, marks a week where nothing breaks out.
EMPTY_DRIFT = -0.17
EMPTY_LAMBDA = 3.6
# Never answer a (non-empty) week with fewer than this many picks.
MIN_PICKS = 3
# Trailing picks weaker than this probability are trimmed (above MIN_PICKS).
TRIM_PROB = 0.03


def _median(values):
    """Median of a non-empty list of numbers."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _log_slope(days):
    """Least-squares slope of log(count) against day index, nonzero days only.

    Returns 0.0 when fewer than three nonzero days make a slope meaningless.
    """
    points = [(i, math.log(x)) for i, x in enumerate(days) if x > 0]
    if len(points) < 3:
        return 0.0
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    if denom <= 0:
        return 0.0
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / denom


def _daily14(game):
    """The game's daily visits as exactly 14 entries, oldest first.

    Shorter histories (the brief's example has 7) are padded at the front
    with zeros, matching the "zero before release" convention; a missing
    field yields all zeros.
    """
    daily = game.get("daily_visits") or []
    daily = [int(x) for x in daily]
    if len(daily) > 14:
        daily = daily[-14:]
    if len(daily) < 14:
        daily = [0] * (14 - len(daily)) + daily
    return daily


def _game_stats(game):
    """Raw per-game quantities the features are built from."""
    daily = _daily14(game)
    visits = int(game.get("visits") or 0)
    favorites = int(game.get("favorites") or 0)
    last3 = sum(daily[-3:]) / 3.0
    prev3 = sum(daily[-6:-3]) / 3.0
    first3 = sum(daily[:3]) / 3.0
    total14 = sum(daily)
    nonzero = [x for x in daily if x > 0]
    med = _median(nonzero) if nonzero else 0.0
    peak = max(daily) if daily else 0
    age = game.get("days_since_release") or 999
    return {
        "visits": visits,
        "need": max(1, 100000 - visits),
        "last3": last3,
        "prev3": prev3,
        "first3": first3,
        "total14": total14,
        "spike": (peak / med) if med > 0 else 0.0,
        "rate": _log_slope(daily),
        "rate7": _log_slope(daily[-7:]),
        "favr": favorites / max(visits, 1),
        "sess": float(game.get("avg_session_min") or 0),
        "age": int(age),
        "lastday": daily[-1],
        "nzdays": len(nonzero),
    }


def _project30(stats):
    """Projected visits over the next 30 days.

    Continues the recent level at the fitted exponential rate, with the
    rate decaying 1% per day (growth rarely persists undamped for a
    month) and capped so a noisy slope cannot explode the projection.
    """
    level = max(stats["last3"], 1.0)
    rate = max(-0.05, min(0.25, stats["rate"]))
    total = 0.0
    for _ in range(30):
        level *= math.exp(rate)
        total += level
        rate *= 0.99
    return total


def _features(stats, drift):
    """The 23 model features, in the order of the fitted constants."""
    last3 = stats["last3"]
    age = max(stats["age"], 1)
    sqrt_age = math.sqrt(age)
    log_last3 = math.log(max(last3, 1.0))
    share3 = (stats["total14"] and
              (stats["last3"] * 3.0) / stats["total14"]) or 0.0
    share1 = (stats["total14"] and
              stats["lastday"] / stats["total14"]) or 0.0
    return [
        log_last3,                                            # log_last3
        math.log((last3 + 1.0) / (stats["first3"] + 1.0)),    # loggrowth
        math.log((last3 + 1.0) / (stats["prev3"] + 1.0)),     # loggrowth_recent
        stats["rate"] * 10.0,                                 # rate10
        stats["rate7"] * 10.0,                                # rate7_10
        share3,                                               # share3
        share1,                                               # share1
        math.log(max(stats["spike"], 1.0)),                   # log_spike
        stats["favr"] * 10.0,                                 # favr10
        stats["sess"] / 10.0,                                # sess10
        math.log(age),                                        # log_age
        math.log(max(stats["visits"], 1)),                    # log_visits
        drift,                                                # drift
        math.log(max(_project30(stats), 1.0) / stats["need"]),  # log_proj_ratio
        stats["rate"] * 10.0 * stats["favr"] * 10.0,          # rate_favr
        (stats["sess"] / 10.0) * stats["rate"] * 10.0,        # rate_sess
        log_last3 * drift,                                    # last3_drift
        math.log(max(stats["lastday"], 1)),                   # log_lastday
        1.0 / sqrt_age,                                       # newness
        share3 / sqrt_age,                                    # launch_burst
        (stats["lastday"] / max(stats["visits"], 1)) * 5.0,   # today_share5
        stats["nzdays"] / 14.0,                               # nzfrac
        math.log(stats["need"] / (30.0 * max(last3, 1.0))),   # log_req_mult
    ]


def _probability(stats, drift):
    """Logistic-regression estimate of the breakout probability."""
    feats = _features(stats, drift)
    z = BIAS
    for value, mean, std, weight in zip(feats, FEATURE_MEAN, FEATURE_STD,
                                        WEIGHTS):
        z += weight * (value - mean) / std
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _platform_drift(games):
    """Median log growth (last 3 days vs first 3) of established games.

    Established games (visits >= 25,000) are not candidates themselves,
    but their drift reveals the kind of week: viral weeks lift them,
    quiet weeks sag, and no-breakout weeks sag furthest.
    """
    growths = []
    for game in games:
        if int(game.get("visits") or 0) >= 25000:
            daily = _daily14(game)
            last3 = sum(daily[-3:]) / 3.0
            first3 = sum(daily[:3]) / 3.0
            growths.append(math.log((last3 + 1.0) / (first3 + 1.0)))
    return _median(growths) if growths else 0.0


def _expected_score(sorted_probs, k, lam):
    """Expected contest score of answering with the top-k probabilities.

    The number of breakouts T is modelled as Poisson(lam).  For each t,
    the expected numerator is the probability-weighted sum of rank
    weights over the k picks, and the denominator follows the contest
    rule: rank weights summed to max(k, min(t, 10)).
    """
    numerator = sum(sorted_probs[i] * RANK_W[i] for i in range(k))
    total = 0.0
    pmf = math.exp(-lam) if lam < 60 else 0.0
    term = pmf
    for t in range(0, 30):
        if t > 0:
            term *= lam / t
        if t == 0:
            total += term * (1.0 if k == 0 else 0.0)
        else:
            span = max(k, min(t, 10))
            denom = sum(RANK_W[i] for i in range(span))
            total += term * (numerator / denom if denom else 0.0)
    return total


def _choose_picks(scored, drift):
    """scored: list of (probability, game id).  Returns the ranked ids."""
    scored.sort(key=lambda item: (-item[0], item[1]))
    lam = sum(p for p, _ in scored)
    if drift < EMPTY_DRIFT and lam < EMPTY_LAMBDA:
        return []  # a no-breakout week: any pick scores 0
    probs = [p for p, _ in scored]
    ids = [gid for _, gid in scored]
    if lam >= 25.0:
        # Far more breakouts expected than list slots (a strong viral
        # week): the Poisson expectation below would underflow, and the
        # full top-10 is optimal anyway.
        return ids[:10]
    best_k, best_e = 0, -1.0
    for k in range(0, min(10, len(ids)) + 1):
        e = _expected_score(probs, k, lam)
        if e > best_e:
            best_e, best_k = e, k
    k = max(best_k, min(MIN_PICKS, len(ids)))
    while k > MIN_PICKS and probs[k - 1] < TRIM_PROB:
        k -= 1
    return ids[:k]


def rank_games(snapshot):
    """The ranked answer for one parsed snapshot."""
    games = snapshot.get("games") or []
    drift = _platform_drift(games)
    scored = []
    for game in games:
        stats = _game_stats(game)
        if stats["visits"] >= 25000:
            continue  # not eligible
        scored.append((_probability(stats, drift), str(game.get("id"))))
    if not scored:
        return []
    return _choose_picks(scored, drift)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = sorted(os.listdir(input_dir))
    inputs = [n for n in names if n.endswith(".in")] or names
    if not inputs:
        return 1
    name = inputs[0]
    with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    os.makedirs(output_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(output_dir, out_name), "w",
              encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
