# Third-party notices

Original task contributions follow the Apache-2.0 license declared in
`task.toml`. Third-party code, models, datasets and content quoted in evidence
retain their upstream terms. This notice records sources and modifications;
it does not grant additional rights in third-party material.

| Material | Source and applicable terms |
| --- | --- |
| Framework in `workspace/` | Miles v0.1.1; retain `workspace/LICENSE` and existing file-level notices. |
| `environment/megatron_source/` | `radixark/Megatron-LM` at `f148a32b4385b758b66a77c9c3ad1641f1295d4b`; retain its bundled `LICENSE` and file-level notices, including the NVIDIA terms. |
| Evaluation scaffolding and asset fetch helper | AutoRLBench; Apache-2.0. The complete license terms are provided in `LICENSES/Apache-2.0.txt`. |
| Prepared Qwen3-4B model | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`; Apache-2.0 as declared by the model's `LICENSE`, fetched and hash-verified during prepare. Model weights are not included in this task. |
| Prepared DAPO training input and retained question excerpts | Question/answer content matches the DAPO-Math-17k release by `BytedTsinghua-SIA` declared Apache-2.0; the prepared JSONL snapshot is published by `zhuzilin`. Exact sources, scope and conversion differences are documented below. |
| Prepared independent evaluation questions | `openai/gsm8k` at `740312add88f781978c0658806c59bc2815b9866`; the retained dataset card declares MIT. Its card and selected test parquet are fetched and hash-verified during prepare. |
| Recorded outputs | Historical outputs contributed for this task, with selected question excerpts and generated responses. Embedded upstream content retains its applicable terms. Source-path sanitization does not change ownership or license terms. |

## DAPO source attribution and conversion notice

The identified question/answer source is **DAPO-Math-17k**, published under the
`BytedTsinghua-SIA` account:

- Dataset: <https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k>.
- Source revision: `65877096c24ffa7abc4e4fa5edb95cf3413a5674`.
- Source file: `data/dapo-math-17k.parquet`, 299,363,855 bytes,
  SHA256 `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941`.
- The unmodified fixed-revision card is retained in
  [LICENSES/DAPO-UPSTREAM-CARD.md](LICENSES/DAPO-UPSTREAM-CARD.md). It explicitly
  declares `license: apache-2.0`. The complete Apache License 2.0 terms are in
  [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

The experiment prepares the existing converted snapshot from
<https://huggingface.co/datasets/zhuzilin/dapo-math-17k>, revision
`2e65612930298bde4c5d58fd97b3f23a483aaff9`. Its `dapo-math-17k.jsonl` is
10,490,834 bytes with SHA256
`cc9c39c2aa19177abe9464741e121cf4cac90fd25484ef3cdf86535101e3a5b6`.
This snapshot has no separate license declaration in the inspected metadata or
file list. The license basis recorded here is the identified source content's
Apache-2.0 declaration, not an independent grant attributed to `zhuzilin`.

**Conversion differences:** a full content comparison found that all 17,398
distinct question/answer pairs in the prepared JSONL occur among the source's
17,405 distinct pairs. The source contains 1,791,700 rows with repetitions; the
JSONL contains one row per retained pair and omits seven source pairs. For each
retained pair, the fixed instruction prefix replaces `$Answer (without quotes)`
with `\boxed{$Answer}`. The remaining decoded prompt content, user role and
answer string match exactly, without whitespace or answer normalization. The
JSONL maps `reward_model.ground_truth` to `label` and omits upstream
`data_source`, `ability`, `extra_info` and `reward_model.style`. This comparison
does not claim identical row order or file encoding.

These are observed differences between the two published snapshots; the task
authors do not claim to have authored the existing conversion. Prepare verifies
and uses the pinned JSONL bytes unchanged. Neither the source parquet nor the
training JSONL is included in the submitted task. Training pins, retained
evidence and prompt content have not been rewritten to address attribution.

The pinned source file list contains the card, `.gitattributes` and the parquet;
it has no separate `LICENSE` or `NOTICE`. The source card's declaration is
preserved verbatim. Repository names above provide source attribution and imply
no endorsement. Content matching establishes the recorded correspondence, not
the historical copying process or a new license grant. See
[LICENSES/DAPO-PROVENANCE.json](LICENSES/DAPO-PROVENANCE.json) for hashes,
fixed-revision card/tree evidence and comparison scope.
