"""Train the isolated, non-deployable Stage 4.2 oracle diagnostic actor."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.trainer import Trainer


def main() -> int:
    """Require an oracle-marked config and use the guarded diagnostic trainer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--initialize-from")
    parser.add_argument(
        "--transfer-mode",
        choices=("none", "actor_only", "actor_and_critic"),
        default="none",
    )
    args = parser.parse_args()
    learning = load_training_config(args.learning_config)
    if learning.reachability_variant != "oracle" or not learning.oracle_reachability_features:
        raise ValueError("the oracle diagnostic CLI requires an explicitly oracle-marked config")
    if args.seed is not None:
        learning.seed = args.seed
    if args.total_steps is not None:
        learning.total_environment_steps = args.total_steps
    result = Trainer(
        learning,
        load_config(args.env_config),
        args.run_name,
        initialize_from=args.initialize_from,
        transfer_mode=args.transfer_mode,
        allow_oracle_diagnostic=True,
    ).train()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
