import argparse
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Count serialized parameters stored in PyTorch checkpoints."
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        help="One or more checkpoint paths to inspect.",
    )
    parser.add_argument(
        "--by-module",
        action="store_true",
        help="Show a breakdown grouped by the top-level module name.",
    )
    return parser.parse_args()


def extract_state_dict(payload):
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint payload is not a mapping.")

    if "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        if not isinstance(state_dict, Mapping):
            raise ValueError("checkpoint['model_state_dict'] is not a mapping.")
        return state_dict, "wrapped-checkpoint"

    if all(torch.is_tensor(value) for value in payload.values()):
        return payload, "state-dict"

    raise ValueError(
        "Unsupported checkpoint format. Expected a raw state_dict or a dict with 'model_state_dict'."
    )


def count_tensors(state_dict):
    total_numel = 0
    tensor_count = 0
    counts_by_module = defaultdict(int)

    for name, value in state_dict.items():
        if not torch.is_tensor(value):
            continue

        tensor_count += 1
        total_numel += value.numel()
        module_name = name.split(".", maxsplit=1)[0]
        counts_by_module[module_name] += value.numel()

    return total_numel, tensor_count, counts_by_module


def print_checkpoint_summary(checkpoint_path, show_breakdown):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict, checkpoint_type = extract_state_dict(payload)
    total_numel, tensor_count, counts_by_module = count_tensors(state_dict)

    print(f"checkpoint: {checkpoint_path}")
    print(f"type: {checkpoint_type}")
    print(f"tensors counted: {tensor_count}")
    print(f"serialized parameters: {total_numel:,}")

    if isinstance(payload, Mapping):
        if "epoch" in payload:
            print(f"epoch: {payload['epoch']}")
        if "threshold" in payload:
            print(f"threshold: {payload['threshold']}")

    if show_breakdown:
        print("module breakdown:")
        for module_name, module_total in sorted(
            counts_by_module.items(), key=lambda item: (-item[1], item[0])
        ):
            print(f"  {module_name}: {module_total:,}")


def main():
    args = parse_args()

    for index, checkpoint in enumerate(args.checkpoints):
        if index > 0:
            print()

        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print_checkpoint_summary(checkpoint_path, args.by_module)


if __name__ == "__main__":
    main()