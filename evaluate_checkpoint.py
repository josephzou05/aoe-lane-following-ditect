"""Measure held-out next-action prediction errors for a trained AoE SmolVLA checkpoint."""
import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

STEERING_TOL = 0.05  # rad; proposed reporting tolerance, not a validated safety limit
SPEED_TOL = 0.10  # m/s; proposed reporting tolerance, not a validated safety limit


class Errors:
    def __init__(self):
        self.n = 0
        self.absolute = [0.0, 0.0]
        self.squared = [0.0, 0.0]
        self.within = [0, 0]
        self.joint = 0

    def add(self, prediction, target):
        if len(prediction) != 2 or len(target) != 2:
            raise ValueError("Expected [steering_rad, speed_mps]")
        if not all(math.isfinite(x) for x in (*prediction, *target)):
            raise ValueError("Non-finite prediction or target")
        delta = [abs(p - t) for p, t in zip(prediction, target)]
        hits = [delta[0] <= STEERING_TOL, delta[1] <= SPEED_TOL]
        self.n += 1
        for i in range(2):
            self.absolute[i] += delta[i]
            self.squared[i] += delta[i] ** 2
            self.within[i] += hits[i]
        self.joint += all(hits)

    def summary(self):
        if not self.n:
            raise ValueError("No evaluation samples")
        return {
            "frames": self.n,
            "steering_mae_rad": self.absolute[0] / self.n,
            "steering_rmse_rad": math.sqrt(self.squared[0] / self.n),
            "speed_mae_mps": self.absolute[1] / self.n,
            "speed_rmse_mps": math.sqrt(self.squared[1] / self.n),
            "steering_within_tolerance_pct": 100 * self.within[0] / self.n,
            "speed_within_tolerance_pct": 100 * self.within[1] / self.n,
            "joint_within_tolerance_pct": 100 * self.joint / self.n,
        }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Full export directory containing runs.json and eval/")
    parser.add_argument("checkpoint", type=Path, help="Local pretrained_model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth held-out frame (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a new file")
    manifest_path = args.dataset / "runs.json"
    manifest = json.loads(manifest_path.read_text())
    train = {r["run"] for r in manifest if r["split"] == "train" and r["frames"] > 0}
    held_out = {r["run"] for r in manifest if r["split"] == "eval" and r["frames"] > 0}
    if not train or not held_out or train & held_out:
        parser.error("A nonempty, disjoint source-run split is required")
    weights = args.checkpoint / "model.safetensors"
    if not weights.is_file():
        parser.error("Checkpoint must contain model.safetensors")

    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if not torch.cuda.is_available():
        parser.error("CUDA is required for this evaluator")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset = LeRobotDataset("local/aoe-eval", root=args.dataset / "eval")
    expected = sum(r["frames"] for r in manifest if r["split"] == "eval")
    if len(dataset) != expected:
        raise ValueError("Evaluation dataset size does not agree with runs.json")
    policy = SmolVLAPolicy.from_pretrained(args.checkpoint, strict=True)
    policy.eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config, pretrained_path=args.checkpoint
    )
    model_errors, state_baseline = Errors(), Errors()
    elapsed = []
    with torch.inference_mode():
        for index in range(0, len(dataset), args.stride):
            sample = dataset[index]
            target = sample["action"].reshape(-1).tolist()
            state = sample["observation.state"].reshape(-1).tolist()
            # Explicitly exclude target action and all future observations.
            inputs = {k: sample[k] for k in (
                "observation.images.camera1", "observation.state", "task"
            )}
            policy.reset()  # fresh action chunk for a one-step, teacher-forced test
            torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = postprocess(policy.select_action(preprocess(inputs)))
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter() - start) * 1000)
            model_errors.add(prediction.detach().cpu().reshape(-1).tolist(), target)
            # State-only baseline: previous steering and currently measured speed.
            state_baseline.add([state[1], state[0]], target)
            if model_errors.n % 100 == 0:
                print(f"Evaluated {model_errors.n} frames", flush=True)
    report = {
        "status": "measured_offline_next_action_only",
        "protocol": "fresh action chunk; recorded observations; no feedback control",
        "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "lerobot_commit": subprocess.check_output(["git", "-C", "lerobot", "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint_sha256": sha256(weights),
        "manifest_sha256": sha256(manifest_path),
        "checkpoint": str(args.checkpoint),
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed,
        "stride": args.stride,
        "train_runs": sorted(train),
        "eval_runs": sorted(held_out),
        "available_eval_frames": len(dataset),
        "tolerances": {"steering_rad": STEERING_TOL, "speed_mps": SPEED_TOL},
        "model": model_errors.summary(),
        "state_only_baseline": state_baseline.summary(),
        "offline_inference_ms": {
            "median": float(np.median(elapsed)),
            "p95": float(np.percentile(elapsed, 95)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
