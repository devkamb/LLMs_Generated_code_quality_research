# policy_081_100.py
# Declare rows that are expected to mismatch under strict equality
# (e.g., stochastic/stateful behavior like dropout, batchnorm in train, RNG).
#
# Key = snippet_id (int). Value = dict with a short reason and which checks
# are allowed to differ (subset of {"forward","grad","jit"}).

EXPECTED = {
    # examples (uncomment/add when needed):
    # 90: {"reason": "stochastic: dropout (train semantics)", "checks": {"forward","grad"}},
    # 97: {"reason": "stateful: batchnorm (running stats)",  "checks": {"forward"}},
}
