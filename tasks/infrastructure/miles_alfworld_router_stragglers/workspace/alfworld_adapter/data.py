"""Build explicit, disjoint game manifests for training and both evaluations."""
import argparse
import json
from pathlib import Path

TASKS = {
    "pick_and_place_simple", "look_at_obj_in_light",
    "pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
}
SPLITS = ("train", "valid_seen", "valid_unseen")


def game_files(root, split):
    base = Path(root) / "json_2.1.1" / split
    if not base.is_dir():
        raise FileNotFoundError(base)
    result = []
    for traj in sorted(base.rglob("traj_data.json")):
        game = traj.with_name("game.tw-pddl")
        if "movable" in str(traj.parent) or "Sliced" in str(traj.parent):
            continue
        if not game.is_file() or json.loads(traj.read_text())["task_type"] not in TASKS:
            continue
        if json.loads(game.read_text()).get("solvable"):
            result.append(game.relative_to(Path(root)).as_posix())
    if not result:
        raise ValueError(f"No solvable ALFWorld games in {base}")
    return result


def write_split(root, output, split):
    games = game_files(root, split)
    with (output / f"{split}.jsonl").open("w") as f:
        for game in games:
            row = {"prompt": [{"role": "user", "content": "ALFWorld"}],
                   "label": "", "metadata": {"alfworld_game": game, "alfworld_split": split}}
            f.write(json.dumps(row) + "\n")
    return len(games)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        print(split, write_split(args.data_root, args.output, split))


if __name__ == "__main__":
    main()
