# Third-party notices

This notice describes the bundle; it is not a claim that every component has been cleared for
public redistribution. Preserve upstream notices and file-level licenses. The root MIT grant
covers original task contributions only.

| Material | Source / attribution | Applicable terms and scope |
| --- | --- | --- |
| `workspace/ttrl/`, `workspace/setup.py`, `workspace/requirements.txt`, `workspace/version.txt`, `workspace/scripts/eval_checkpoint.py`, `workspace/scripts/export_checkpoint.py`, `workspace/scripts/select_hard_subset.py` | `ruixin31/Spurious_Rewards`, `code/` at commit `33b9f85d5b099fabade71f562e75db719f5feaf2`: the code released with Shao et al., *Spurious Rewards: Rethinking Training Signals in RLVR* (arXiv 2506.10947). Its README states "Our codebase is based on TTRL" and "built based on TTRL, which is built on top of OpenRLHF". `select_hard_subset.py` is adapted from its `scripts/relabel_data_based_on_mv_labels.py`. | The repository publishes no license. Measured against the OpenRLHF-based snapshot of `PRIME-RL/TTRL` (commit `ad38033`), about 90 % of the Python lines under `ttrl/` are in that snapshot and are under its MIT license, Copyright (c) 2025 PRIME-RL (`LICENSES/MIT-TTRL.txt`). About 10 % (1,108 lines in 18 files, and `ttrl/verifier/repetition_detection.py`), the Python scripts and the launch recipe exist only in `ruixin31/Spurious_Rewards`; no license or permission is established for them and this bundle grants no rights to them. |
| OpenRLHF | The stated base of TTRL (`OpenRLHF/OpenRLHF`) | Apache-2.0 (`LICENSES/Apache-2.0.txt`). No OpenRLHF copyright header survives in the tree; attribution is kept here. |
| File-level headers in `workspace/ttrl/` | HuggingFace (`ttrl/verifier/qwen/qwen_math_parser.py`), Microsoft (`ttrl/helper/deepspeed_utils.py`), NVIDIA (`ttrl/verifier/qwen/grader.py`); Microsoft, OpenAI and Dan Hendrycks (`ttrl/verifier/qwen/grader.py`) | Apache-2.0 and MIT as stated in each header. The headers are unchanged. |
| The submitter's edits to the workspace sources | Single-GPU port (`ttrl/cli/train_ppo_naive.py`, `ttrl/controller/naive_controller.py`, `ttrl/models/vllm_engine.py`), the launch script `workspace/scripts/rlvr_deepscaler_hard_grpo_qwen_math_1.5b.sh` (adapted from the upstream ground-truth recipe), the trimming and documentation of `workspace/scripts/select_hard_subset.py`, and the staged change described in the private oracle | Root MIT grant for the edits themselves; the edited files keep the terms of the first row. |
| Model `Qwen/Qwen2.5-Math-1.5B` | Alibaba Cloud; fetched during prepare at revision `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2` | Apache-2.0 per the model card. Weights are not shipped. |
| Vote records `data/mv_labeled_qwen2.5_math_1.5b/merged.jsonl` and the dataset `data/DeepScaleR_hard_qwen2.5_math_1.5b/` built from them | Problems and reference answers: `agentica-org/DeepScaleR-Preview-Dataset`. Majority-vote answers of Qwen2.5-Math-1.5B: the datasets `DeepScaleR_mv_labeled_qwen2.5_math_1.5b` and `DeepScaleR_mv_labeled_qwen2.5_math_1.5b_incorrect` released in `ruixin31/Spurious_Rewards` at the commit above. Both are fetched during prepare and recombined by `evaluations/issue/verifier/prepare/build_vote_file.py`. | DeepScaleR is MIT per its dataset card. The majority-vote datasets are model outputs published in a repository without a license; no license or permission is established for them. Neither file is shipped. |
| Held-out set `data/MATH-TTT/` | MATH-500 (`HuggingFaceH4/MATH-500`), a subset of the MATH dataset of Hendrycks et al., as redistributed in `ruixin31/Spurious_Rewards`; fetched during prepare | The MATH dataset is published under MIT; the `HuggingFaceH4/MATH-500` card declares no license. Not shipped. |
| `workspace/outputs/` | Training output produced by the submitter: logs, metrics, rollout and evaluation records of six steps. They embed problem statements of the two datasets above, the majority-vote answers of the recorded problems (as `label`), reference answers of MATH-500, and generations of the model above. | Original annotations follow the root MIT grant; embedded upstream content retains its terms. Sanitization changes path labels and a host id only and creates no new rights in embedded material. |
| `evaluations/issue/instruction.md`, `evaluations/issue/verifier/{test.sh,judge.py}`, `environment/autorlbench_fetch.py`, `environment/prepare.sh` | AutoRLBench evaluation scaffolding, copied or adapted from accepted tasks | Apache-2.0 (`LICENSES/Apache-2.0.txt`). |
| Python packages installed during prepare | The pinned source distributions and wheels listed in `environment/python-pins.txt` | Not shipped; each keeps its own license. |

## Packaging changes

The workspace is the upstream `code/` tree reduced to what the launch uses: other recipes,
scripts and data are omitted, the launch is ported to one GPU, and the model, the vote records
and the held-out data are fetched during prepare with SHA-256 and size pins instead of being
included. This does not imply endorsement by the upstream authors or permission to redistribute
an otherwise unlicensed component.
