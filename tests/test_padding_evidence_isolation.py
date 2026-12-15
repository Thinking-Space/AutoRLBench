"""Historical experiment observations must not include author answer labels."""

import hashlib
import json
import unittest
from pathlib import Path


class PaddingEvidenceIsolationTests(unittest.TestCase):
    def test_public_logs_preserve_observations_and_private_originals(self):
        task = Path(__file__).resolve().parents[1] / "tasks/infrastructure/padding-attention-mask"
        provenance = task / "evaluations/issue/verifier/provenance"
        receipt = json.loads((provenance / "history_log_redaction.json").read_text())
        manifest = json.loads((provenance / "source_manifest.json").read_text())
        pinned = {row["destination"]: row for row in manifest["accepted_faulty_log_excerpts"]}
        self.assertEqual(len(receipt["files"]), 10)
        for row in receipt["files"]:
            with self.subTest(path=row["public_path"]):
                original = (task / row["private_original"]).read_bytes()
                public = (task / row["public_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(original).hexdigest(), row["original_sha256"])
                self.assertEqual(hashlib.sha256(public).hexdigest(), row["public_sha256"])
                self.assertEqual(pinned[row["public_path"]]["sha256_after"], row["public_sha256"])
                before, after = original.decode(), public.decode()
                start_before, start_after = before.rfind("\n{\n") + 1, after.rfind("\n{\n") + 1
                self.assertGreater(start_before, 0)
                def normalize_prefix(text, keys):
                    out = []
                    for line in text.splitlines():
                        try:
                            obj = json.loads(line)
                        except ValueError:
                            out.append(line)
                            continue
                        if isinstance(obj, dict):
                            for key in keys:
                                obj.pop(key, None)
                            out.append(json.dumps(obj, sort_keys=True))
                        else:
                            out.append(line)
                    return out
                keys = receipt.get("redacted_metric_keys", [])
                self.assertEqual(normalize_prefix(before[:start_before], keys),
                                 normalize_prefix(after[:start_after], keys))
                summary = json.loads(before[start_before:])
                for field in row["removed_summary_fields"]:
                    del summary[field]
                self.assertEqual(summary, json.loads(after[start_after:]))
                for forbidden in (
                    "as_used_source_manifest", "learning_acceptance", "native_source_pin_sha256",
                    "native_sidecar_sha256", "qat_cache_mask_padding_buggy", "qat_cache_mask_padding_fixed",
                    *keys,
                ):
                    self.assertNotIn(forbidden, after)


if __name__ == "__main__":
    unittest.main()
