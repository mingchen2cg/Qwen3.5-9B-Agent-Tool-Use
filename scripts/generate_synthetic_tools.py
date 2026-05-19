"""Generate synthetic tool trajectory data.

Usage:
    python scripts/generate_synthetic_tools.py
    python scripts/generate_synthetic_tools.py --env order --num-samples 500
    python scripts/generate_synthetic_tools.py --num-samples 100 --output-dir data/synthetic_test
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic_envs import ALL_ENVS

# Default sample counts per env (total = 15k)
DEFAULT_COUNTS = {
    "order": 3000,
    "calendar": 2500,
    "inventory": 2000,
    "calculator": 2000,
    "sql": 2500,
    "mixed": 2000,
    "error": 1000,
}

DEFAULT_SPLIT_RATIO = {"train": 0.9, "validation": 0.05, "eval": 0.05}


def write_jsonl(samples: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"  Written {len(samples)} samples to {path}")


def generate_for_env(env_name: str, num_samples: int, split_ratio: dict) -> dict[str, list[dict]]:
    """Generate samples for a single environment."""
    env_cls = ALL_ENVS[env_name]
    env = env_cls()
    return env.batch_generate(num_samples, split_ratio)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic tool trajectories")
    parser.add_argument("--env", type=str, default=None, help="Specific env to generate (default: all)")
    parser.add_argument("--num-samples", type=int, default=None, help="Total samples (default: 15000)")
    parser.add_argument("--output-dir", type=str, default="data/synthetic", help="Output directory")
    parser.add_argument("--split-ratio", type=str, default="0.9,0.05,0.05", help="train,val,eval ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    import random
    random.seed(args.seed)

    ratio_parts = [float(x) for x in args.split_ratio.split(",")]
    split_ratio = {"train": ratio_parts[0], "validation": ratio_parts[1], "eval": ratio_parts[2]}

    output_dir = Path(PROJECT_ROOT) / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which envs and counts
    if args.env:
        if args.env not in ALL_ENVS:
            print(f"Error: unknown env '{args.env}'. Available: {list(ALL_ENVS.keys())}")
            sys.exit(1)
        envs_to_run = {args.env: args.num_samples or DEFAULT_COUNTS.get(args.env, 1000)}
    else:
        if args.num_samples:
            # Scale proportionally
            total_default = sum(DEFAULT_COUNTS.values())
            scale = args.num_samples / total_default
            envs_to_run = {k: max(1, int(v * scale)) for k, v in DEFAULT_COUNTS.items()}
        else:
            envs_to_run = dict(DEFAULT_COUNTS)

    # Collect all samples by split
    all_splits = {"train": [], "validation": [], "eval": []}
    total_generated = 0
    validation_errors = 0

    for env_name, count in envs_to_run.items():
        print(f"\nGenerating {count} samples for '{env_name}'...")
        splits = generate_for_env(env_name, count, split_ratio)

        for split_name, samples in splits.items():
            # Validate each sample
            env_instance = ALL_ENVS[env_name]()
            valid_samples = []
            for s in samples:
                errs = env_instance.validate_sample(s)
                if errs:
                    validation_errors += len(errs)
                else:
                    valid_samples.append(s)
            all_splits[split_name].extend(valid_samples)
            total_generated += len(valid_samples)
            print(f"  {split_name}: {len(valid_samples)} valid / {len(samples)} generated")

    # Write output files
    print(f"\nTotal generated: {total_generated}")
    print(f"Validation errors (skipped): {validation_errors}")

    for split_name, samples in all_splits.items():
        out_path = output_dir / f"synthetic_{split_name}.jsonl"
        write_jsonl(samples, str(out_path))

    # Write summary report
    report_path = output_dir / "generation_report.json"
    report = {
        "seed": args.seed,
        "split_ratio": split_ratio,
        "total_samples": total_generated,
        "validation_errors": validation_errors,
        "per_env": {},
        "per_split": {},
    }
    for env_name, count in envs_to_run.items():
        report["per_env"][env_name] = count
    for split_name, samples in all_splits.items():
        report["per_split"][split_name] = len(samples)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
