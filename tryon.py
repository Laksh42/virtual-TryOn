"""Virtual try-on entrypoint. Reads config.yaml and runs the pipeline.

Phase 0: loads and validates the config only. The pipeline is built from Phase 1 onward.
"""

import argparse
import sys

from config_schema import DEFAULT_CONFIG_PATH, ConfigError, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Virtual try-on prototype")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to config yaml")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"config OK: category={cfg.run.category} generator={cfg.models.generator.provider}")
    print("pipeline not built yet (Phase 1+)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
