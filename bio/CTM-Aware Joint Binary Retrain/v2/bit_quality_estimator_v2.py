"""Bit quality estimator formula for v2."""

def quality_score(impostor_diff_rate, genuine_flip_rate, near_zero_ratio=0.0, balance_deviation=0.0):
    return impostor_diff_rate - genuine_flip_rate - 0.5 * near_zero_ratio - 0.2 * balance_deviation
