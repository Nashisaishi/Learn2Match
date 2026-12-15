"""Phase constants and string-valued config tags for HireRL."""

INTERVIEW_PROPOSE = 0
INTERVIEW_RESPOND = 1
MATCH_PROPOSE = 2
MATCH_RESPOND = 3
RETENTION = 4

NUM_PHASES = 5

INTERVIEW_MODE_EXCLUSIVE = "exclusive_role"
INTERVIEW_MODE_CAPACITY = "capacity_limited"

VISIBILITY_MATCHED_STATUS = "matched_status"
VISIBILITY_MATCHED_STATUS_AND_CHANGE = "matched_status_and_change"
VISIBILITY_MATCHING_PAIRS = "matching_pairs"

RECEIVER_FIRM_FIRST = "firm_first"
RECEIVER_WORKER_FIRST = "worker_first"

# How the post-retention belief signal depends on tenure. See
# HireRLConfig.revelation_model.
REVEAL_SCALED_NOISY = "scaled_noisy"
REVEAL_SHRINKING_NOISE = "shrinking_noise"
REVEAL_CARRYOVER = "carryover"
REVEAL_MODELS = (REVEAL_SCALED_NOISY, REVEAL_SHRINKING_NOISE, REVEAL_CARRYOVER)

NOOP = 0
