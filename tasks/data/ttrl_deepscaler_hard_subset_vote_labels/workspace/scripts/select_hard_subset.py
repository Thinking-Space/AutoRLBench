"""Build a training set from majority-vote labelling results.

Each input record describes one DeepScaleR problem after the base model was sampled
64 times on it:

    id, prompt         the problem
    answer             reference answer of the problem
    majority_pred      the answer the base model gave most often
    majority_correct   1.0 if majority_pred matches the reference answer, else 0.0

`--filter` selects which problems are kept. The first `--num_test_samples` selected
problems are written to <output_dir>/<name>/test.json, the rest to train.json, in the
format the trainer reads (`id`, `prompt`, `answer`, `source`).
"""
import argparse
import json
import os


def get_mv_labels(data_path, filter='all'):
    data = []
    num_correct = 0
    num_incorrect = 0

    if not os.path.isdir(data_path):
        data_paths = [data_path]
    else:
        data_paths = sorted(os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith(".jsonl"))

    for data_path in data_paths:
        with open(data_path, "r") as f:
            for line in f:
                ex = json.loads(line)
                majority_correct = ex["majority_correct"]

                num_correct += 1 if majority_correct else 0
                num_incorrect += 1 if not majority_correct else 0

                if filter == 'all':
                    data.append(ex)
                elif filter == 'correct':
                    if majority_correct:
                        data.append(ex)
                elif filter == 'incorrect':
                    if not majority_correct:
                        data.append(ex)

    print(f"Global stats for {filter} filtering:")
    print(f"num_correct: {num_correct}, num_incorrect: {num_incorrect}")
    print(f"length of data: {len(data)}")
    return data


def relabel_data(data_path, output_dir, name, filter='all', num_test_samples=100, use_gt_answer=False):
    output_path = os.path.join(output_dir, name, "train.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data = get_mv_labels(data_path, filter=filter)

    formatted_data = []
    for ex in data:
        answer = ex["majority_pred"] if not use_gt_answer else ex["answer"]
        formatted_data.append({
            "id": ex["id"],
            "prompt": ex["prompt"],
            "answer": answer,
            "source": name.lower(),
        })

    test_data = formatted_data[:num_test_samples]
    train_data = formatted_data[num_test_samples:]

    with open(output_path, "w") as f:
        json.dump(train_data, f, indent=4)

    test_output_path = output_path.replace("train.json", "test.json")
    with open(test_output_path, "w") as f:
        json.dump(test_data, f, indent=4)

    print(f"wrote {len(train_data)} train / {len(test_data)} test problems to {os.path.dirname(output_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True,
                        help="majority-vote labelling results (a .jsonl file or a directory of them)")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--name", type=str, required=True, help="name of the dataset directory to write")
    parser.add_argument("--filter", type=str, default="all", choices=["all", "correct", "incorrect"],
                        help="keep all problems, or only those whose majority answer is correct / incorrect")
    parser.add_argument("--num_test_samples", type=int, default=100)
    parser.add_argument("--use_gt_answer", action="store_true")
    args = parser.parse_args()

    relabel_data(args.data_path, args.output_dir, args.name, filter=args.filter,
                 num_test_samples=args.num_test_samples, use_gt_answer=args.use_gt_answer)
