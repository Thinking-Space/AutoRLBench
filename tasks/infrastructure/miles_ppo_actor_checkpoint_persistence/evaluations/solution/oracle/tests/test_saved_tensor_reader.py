"""Real CPU tensor I/O checks; these are not GPU qualification evidence."""
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[7]
PATH = ROOT / "tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/evaluations/solution/verifier/resources/saved_tensor_reader.py"
SPEC = importlib.util.spec_from_file_location("saved_reader", PATH)
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


class TensorReaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_real_dcp_roundtrip_and_critic_bias(self):
        expected = {"embedding.word_embeddings.weight": torch.arange(24).reshape(6, 4).float(),
                    "decoder.layers.mlp.linear_fc2.weight": torch.arange(32).reshape(2, 4, 4).float(),
                    "output_layer.bias": torch.tensor([1.0])}
        dcp.save(expected, checkpoint_id=self.root / "checkpoint")
        actual = dict(READER._native_tensors(self.root / "checkpoint"))
        self.assertEqual(actual.keys(), expected.keys())
        for name in expected:
            self.assertTrue(torch.equal(expected[name], actual[name]))

    def test_native_comparison_uses_trained_value(self):
        trained = torch.arange(12).reshape(3, 4).to(torch.bfloat16)
        checkpoint = self.root / "checkpoint"
        dcp.save({"embedding.word_embeddings.weight": trained}, checkpoint_id=checkpoint)
        capture = {"num_layers": 36, "parameters": {"embedding": {
            "native_key": "embedding.word_embeddings.weight", "native_layer_index": None,
            "value": READER._fingerprint(trained)}}}
        result = READER._native_compare(checkpoint, [capture])
        self.assertEqual(result["mismatches"], 0)
        capture["parameters"]["embedding"]["value"] = READER._fingerprint(torch.zeros_like(trained))
        self.assertEqual(READER._native_compare(checkpoint, [capture])["mismatches"], 1)

    def test_missing_model_group_fails(self):
        checkpoint = self.root / "checkpoint"
        dcp.save({"embedding.word_embeddings.weight": torch.ones(2)}, checkpoint_id=checkpoint)
        with self.assertRaises(ValueError):
            READER._native_compare(checkpoint, [{"parameters": {}, "num_layers": 36}])

    def test_extra_stacked_layer_cannot_be_unobserved(self):
        key = "decoder.layers.mlp.linear_fc2.weight"
        value = torch.ones(3, 2, 2)
        capture = {"num_layers": 2, "parameters": {str(i): {
            "native_key": key, "native_layer_index": i,
            "value": READER._fingerprint(value[i])} for i in range(2)}}
        with patch.object(READER, "_native_tensors", return_value=iter([(key, value)])):
            with self.assertRaises(ValueError):
                READER._native_compare(self.root, [capture])

    def test_tied_hf_reference_and_bad_saved_value(self):
        value = torch.arange(12).reshape(3, 4).float()
        save_file({"model.embed_tokens.weight": value}, self.root / "model.safetensors")
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            "model.embed_tokens.weight": "model.safetensors"}}))
        expected = {key: READER._fingerprint(value) for key in ("model.embed_tokens.weight", "lm_head.weight")}
        self.assertEqual(READER._hf_compare(self.root, expected, tied=True)["mismatches"], 0)
        expected["lm_head.weight"] = READER._fingerprint(torch.zeros_like(value))
        self.assertEqual(READER._hf_compare(self.root, expected, tied=True)["mismatches"], 1)

    def test_metadata_rejects_arbitrary_pickle_class(self):
        (self.root / ".metadata").write_bytes(pickle.dumps(ValueError("not metadata")))
        with self.assertRaises(pickle.UnpicklingError):
            READER._metadata(self.root)

    def test_unsafe_shard_paths_fail(self):
        with self.assertRaises(ValueError):
            READER._contained(self.root, "../other")
        outside = self.root / "outside"
        outside.write_bytes(b"x")
        (self.root / "link").symlink_to(outside)
        with self.assertRaises(ValueError):
            READER._contained(self.root, "link")

    def test_hf_shard_cannot_hide_unindexed_tensor(self):
        value = torch.ones(2)
        save_file({"visible": value, "extra": value.clone()}, self.root / "model.safetensors")
        (self.root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"visible": "model.safetensors"}}))
        with self.assertRaises(ValueError):
            READER._hf_compare(self.root, {"visible": READER._fingerprint(value)})

    def test_fresh_load_success_keeps_process_receipt(self):
        command = [sys.executable, "-I", "-u", "-c", "print('probe completed')"]
        READER._run_fresh_load(command, env=dict(os.environ), run_dir=self.root, timeout=5)
        self.assertEqual((self.root / "fresh_load.stdout").read_text(), "probe completed\n")
        self.assertEqual((self.root / "fresh_load.stderr").read_bytes(), b"")
        receipt = json.loads((self.root / "fresh_load_process.json").read_text())
        self.assertEqual(receipt["argv"], command)
        self.assertEqual(receipt["returncode"], 0)
        self.assertFalse(receipt["timed_out"])
        self.assertIsNone(receipt["error"])

    def test_failed_fresh_load_keeps_complete_stdout_and_stderr(self):
        command = [sys.executable, "-I", "-u", "-c",
                   "import sys; print('before failure'); sys.stderr.write('x' * 8192); sys.exit(7)"]
        with self.assertRaisesRegex(RuntimeError, "Independent fresh-load process failed"):
            READER._run_fresh_load(command, env=dict(os.environ), run_dir=self.root, timeout=5)
        self.assertEqual((self.root / "fresh_load.stdout").read_text(), "before failure\n")
        self.assertEqual((self.root / "fresh_load.stderr").read_text(), "x" * 8192)
        receipt = json.loads((self.root / "fresh_load_process.json").read_text())
        self.assertEqual(receipt["argv"], command)
        self.assertEqual(receipt["returncode"], 7)
        self.assertFalse(receipt["timed_out"])

    def test_timed_out_fresh_load_keeps_logs_and_exit_status(self):
        command = [sys.executable, "-I", "-u", "-c",
                   "import sys, time; print('before timeout'); print('waiting', file=sys.stderr); time.sleep(30)"]
        with self.assertRaises(subprocess.TimeoutExpired):
            READER._run_fresh_load(command, env=dict(os.environ), run_dir=self.root, timeout=0.5)
        self.assertEqual((self.root / "fresh_load.stdout").read_text(), "before timeout\n")
        self.assertEqual((self.root / "fresh_load.stderr").read_text(), "waiting\n")
        receipt = json.loads((self.root / "fresh_load_process.json").read_text())
        self.assertEqual(receipt["argv"], command)
        self.assertTrue(receipt["timed_out"])
        self.assertLess(receipt["returncode"], 0)
        self.assertIn("TimeoutExpired", receipt["error"])
        self.assertGreater(receipt["duration_s"], 0)
        self.assertLess(receipt["duration_s"], 5)


if __name__ == "__main__":
    unittest.main()
