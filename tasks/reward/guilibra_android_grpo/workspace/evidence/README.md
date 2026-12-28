# Run records

The trainer ran for three updates. Each batch contains eight completions for each of eight prompts. The three JSON batch files preserve the tensors read before the actor update. Each entry gives one completion’s masked token IDs, terminal score and reward, and the advantage on its first response token. Entries with the same `uid` belong to one prompt. The decoded text follows the same order in the corresponding response file.

The train and eval prompt files preserve the input row, text and annotation. Join an observation to its input by `screenshot_sha256`. The annotation's `gt_bbox` contains the left, top, right and bottom edges in thousandths of the screenshot width and height.

The two eval-step files contain one greedy completion per held-out prompt at initialization and after update three. Each uses the same 16 rows. `accepted` records whether the Android agent produced an in-display click, and `target_hit` records whether its point was strictly inside the annotated box. A miss or an unparsed response remains in the denominator. These records grade a single action per screenshot.

See `metrics.jsonl` for the trainer’s internal metrics and validation. `optimizer-calls.jsonl` records each optimizer call after it returned. The parsed command configuration is in `config.json`.

Two held-out inputs include privacy edits. Row 3’s prepared image masks a text region. The runtime_screenshot_sha256 field identifies the distributed PNG. Row 7’s distributed prompt uses placeholders, and both historical response texts and token ID lists are withheld. The saved actions and scores still describe the original evaluations of all 16 prompts. Training examples and training records retain their historical contents.
