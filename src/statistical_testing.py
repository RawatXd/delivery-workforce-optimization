import numpy as np
from scipy import stats


def compare_paired(base, opt, n_boot=5000, seed=42):
    """Paired t-test, Wilcoxon test, bootstrap CI and Cohen's d for baseline vs optimized."""
    base = np.asarray(base, dtype=float)
    opt = np.asarray(opt, dtype=float)
    diff = base - opt

    _, p_t = stats.ttest_rel(base, opt)
    try:
        _, p_w = stats.wilcoxon(base, opt)
    except ValueError:
        p_w = float("nan")

    rng = np.random.default_rng(seed)
    boot = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)]
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    return {
        "mean_diff": round(diff.mean(), 3),
        "ci_low": round(ci_lo, 3),
        "ci_high": round(ci_hi, 3),
        "p_ttest": p_t,
        "p_wilcoxon": p_w,
        "cohens_d": round(diff.mean() / diff.std(ddof=1), 3),
    }