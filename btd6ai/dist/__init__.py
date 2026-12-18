"""Distributed trainer client.

Standalone play is unchanged. When distributed mode is on, this package talks to the
server that owns the brain: it downloads that brain, plays, and uploads finished games.
It does not run the optimizer and it does not overwrite the standalone checkpoint.
"""

PROTOCOL_VERSION = "1"
CLIENT_VERSION = "2.0.0"

# The brain the server and every trainer must share. A 26-slot map cannot drive it.
CONTRACT = {
    "obs_dim": 392,
    "hidden": [128, 128],
    "n_actions": 1038,
    "towers": 28,          # tower list plus the hero entry
    "slots": 32,
    "board_slots": 16,
    "tower_feats": 13,
    "n_threats": 9,
    "rejected_slot_counts": [26],
}
