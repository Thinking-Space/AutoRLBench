"""The two subprocess-based solution graders keep truth outside candidate workers."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    path = ROOT / relative / 'evaluations/solution/verifier/tests/grade_submission.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


swe = load('isolated_swe_grader', 'tasks/environment/swe_grader_silent_mislabel')
pool = load('isolated_pool_grader', 'tasks/data/query_pool_gate_divergence')


class PublicBoundaryTests(unittest.TestCase):
    def test_oracle_links_cannot_be_exported(self):
        for module in (swe, pool):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                private = root / 'truth.json'
                private.write_text('{"answer":42}')
                public = root / 'workspace'
                public.mkdir()
                (public / 'oracle').symlink_to(private)
                with self.assertRaisesRegex(ValueError, 'escapes workspace'):
                    module.copy_public(public, root / 'copy', boundary=public)

    def test_git_metadata_is_not_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / 'workspace'
            (source / '.git').mkdir(parents=True)
            (source / '.git' / 'config').write_text('private origin URL')
            (source / 'code.py').write_text('pass')
            swe.copy_public(source, root / 'copy', boundary=source)
            self.assertFalse((root / 'copy' / '.git').exists())
            self.assertEqual((root / 'copy' / 'code.py').read_text(), 'pass')

    def test_report_replaces_symlink_without_overwriting_its_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            truth = root / 'truth.json'
            truth.write_text('private')
            results = root / 'artifacts'
            results.mkdir()
            (results / 'grading_report.json').symlink_to(truth)
            swe.write_report(results, {'passed': False})
            self.assertEqual(truth.read_text(), 'private')
            self.assertFalse((results / 'grading_report.json').is_symlink())
            self.assertFalse(json.loads((results / 'grading_report.json').read_text())['passed'])

    def test_report_rejects_symlink_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'private').mkdir()
            (root / 'artifacts').symlink_to(root / 'private', target_is_directory=True)
            with self.assertRaises(OSError):
                pool.write_report(root / 'artifacts', {'passed': True})
            self.assertEqual(list((root / 'private').iterdir()), [])

    def test_result_contract_uses_atomic_file_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target = root / "result.json"
            target.write_text('{"score":1}')
            pool.write_report(root, {"score": 0.0, "passed": False, "metrics": {}}, filename="result.json")
            self.assertEqual(json.loads(target.read_text()), {"score": 0.0, "passed": False, "metrics": {}})
            with self.assertRaises(ValueError):
                pool.write_report(root, {}, filename="../truth.json")

    def test_invalid_candidate_snapshot_gets_zero_score_without_worker_execution(self):
        for module in (swe, pool):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                with patch.object(module, "public_snapshot", side_effect=ValueError("escaping oracle link")), \
                     patch.object(module, "load_worker") as worker, \
                     patch.dict(os.environ, {"AUTORLBENCH_RESULTS": str(root)}), \
                     patch("builtins.print"):
                    self.assertEqual(module.main(), 1)
                worker.assert_not_called()
                result = json.loads((root / "result.json").read_text())
                self.assertEqual(result["score"], 0.0)
                self.assertFalse(result["passed"])
                self.assertFalse(result["metrics"]["integrity"]["passed"])

    def test_missing_worker_does_not_fall_back_to_host_execution(self):
        for module in (swe, pool):
            with self.subTest(module=module.__name__), patch.object(Path, 'is_file', return_value=False), \
                    patch.object(subprocess, 'run') as execute:
                with self.assertRaisesRegex(RuntimeError, 'worker is unavailable'):
                    module.load_worker()
                execute.assert_not_called()


class SweBoundaryTests(unittest.TestCase):
    def corpus(self, root):
        corpus = root / 'corpus'
        corpus.mkdir()
        for item in ('patches', 'submissions'):
            (corpus / item).mkdir()
        (corpus / 'manifest.jsonl').write_text(json.dumps({'repo_key': 'repo'}) + '\n')
        (corpus / 'records.jsonl').write_text('{"record_id":"sample"}\n')
        (corpus / 'truth_hidden.json').write_text('{"sample":"unscorable"}')
        return corpus

    def spec(self):
        return {'repo_tree_digests': {'repo': 'digest'}, 'hidden_workers': 1,
                'hidden_timeout_s': 1, 'hidden_pass_timeout_s': 3}

    def test_only_public_inputs_cross_worker_boundary_and_score_is_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            corpus = self.corpus(root)
            workspace = root / 'workspace'
            workspace.mkdir()
            def run(command, **kwargs):
                self.assertEqual(command[:3], ['python3', '-I', '-B'])
                self.assertEqual(set(kwargs['inputs'].values()),
                                 {'/workspace', '/inputs/corpus', '/inputs/run_pipeline.py'})
                self.assertNotIn('OPENAI_API_KEY', kwargs['env'])
                exported = next(Path(p) for p, target in kwargs['inputs'].items() if target == '/inputs/corpus')
                self.assertFalse((exported / 'truth_hidden.json').exists())
                self.assertFalse((exported / 'grader_spec.json').exists())
                manifest = swe.read_jsonl(exported / 'manifest.jsonl')[0]
                self.assertEqual(manifest['repo_root'], '/tmp/corpus-repos/repo')
                self.assertEqual(manifest['env_python'], '/workspace/.venvs/repo/bin/python')
                kwargs['output_dir'].mkdir()
                (kwargs['output_dir'] / 'regrade.jsonl').write_text(json.dumps({
                    'record_id': 'sample', 'label': 'resolved', 'reward': 1, 'passed': True,
                    'agreement': 1, 'checks': {'all': True},
                }) + '\n')
                return subprocess.CompletedProcess(command, 0, '', '')
            with patch.object(swe, 'load_worker', return_value=SimpleNamespace(run_worker=run)), \
                    patch.dict(os.environ, {'OPENAI_API_KEY': 'private-credential'}):
                rows, report = swe.run_pass(workspace, corpus, self.spec(), root / 'pass')
            measured = swe.score(rows, {'sample': 'unscorable'})
            self.assertEqual(measured['agreement'], 0)
            self.assertEqual(measured['false_positives'], 1)
            self.assertEqual(report['exit_code'], 0)

    def test_nonzero_exit_cannot_submit_forged_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            def run(command, **kwargs):
                kwargs['output_dir'].mkdir()
                (kwargs['output_dir'] / 'regrade.jsonl').write_text(
                    '{"record_id":"sample","label":"resolved","reward":1}\n')
                return subprocess.CompletedProcess(command, 90, '', '')
            with patch.object(swe, 'load_worker', return_value=SimpleNamespace(run_worker=run)):
                rows, report = swe.run_pass(root, self.corpus(root), self.spec(), root / 'pass')
            self.assertEqual(rows, [])
            self.assertEqual(report['exit_code'], 90)

    def test_correct_labels_pass_broken_and_duplicate_labels_fail(self):
        truth = {'a': 'resolved', 'b': 'unresolved', 'c': 'unscorable'}
        rows = [{'record_id': key, 'label': value,
                 'reward': {'resolved': 1, 'unresolved': 0, 'unscorable': None}[value]}
                for key, value in truth.items()]
        self.assertEqual(swe.score(rows, truth)['agreement'], 1)
        rows[1]['label'], rows[1]['reward'] = 'resolved', 1
        self.assertEqual(swe.score(rows, truth)['false_positives'], 1)
        self.assertLess(swe.score(rows + [rows[0]], truth)['agreement'], 1)

    def test_static_tree_and_package_checks_execute_no_candidate_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'x.py').write_text('print("candidate")')
            metadata = root / 'lib/python3.10/site-packages/pytest.dist-info/METADATA'
            metadata.parent.mkdir(parents=True)
            metadata.write_text('Name: pytest\nVersion: 8.3.4\n')
            expected = hashlib.sha256(b'x.py\0' + hashlib.sha256((root / 'x.py').read_bytes()).digest()).hexdigest()
            with patch.object(subprocess, 'run') as execute:
                self.assertEqual(swe.tree_digest(root, {'x.py': 'unused'}), expected)
                self.assertEqual(swe.package_names(root), {'pytest'})
                execute.assert_not_called()

    def test_prepared_corpus_survives_finalization_and_readonly_export(self):
        from autorlbench.tasks.runtime_inputs import finalize_runtime_inputs

        task = ROOT / "tasks/environment/swe_grader_silent_mislabel"
        sources = json.loads((task / "environment/sources_manifest.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            workspace = root / "workspace"
            shutil.copytree(task / "workspace", workspace)
            prepared = root / "prepared"
            prepared.mkdir()
            for row in sources["repositories"]:
                repo = workspace / "corpus/repos" / row["repo_key"]
                repo.mkdir(parents=True)
                with tarfile.open(task / "environment/sources" / row["archive"]) as archive:
                    archive.extractall(repo, filter="data")
                (repo / ".git").mkdir()
                (repo / ".git/config").write_text("private prepare metadata")
                venv = workspace / ".venvs" / row["repo_key"]
                (venv / "bin").mkdir(parents=True)
                (venv / "bin/python").write_text("candidate interpreter must never execute")
                (venv / "bin/python").chmod(0o755)
                # Linux venv --copies keeps the interpreter within the workspace;
                # lib64 still aliases lib and must remain valid after sanitizing.
                (venv / "bin/python3").symlink_to("python")
                packages = venv / "lib/python3.10/site-packages"
                packages.mkdir(parents=True)
                (venv / "lib64").symlink_to("lib", target_is_directory=True)
                pins = (swe.RESOURCES / "pins" / (row["repo_key"] + ".txt")).read_text()
                for line in pins.splitlines():
                    if "==" not in line:
                        continue
                    name, version = line.strip().split("==")
                    dist = packages / (name + ".dist-info")
                    dist.mkdir()
                    (dist / "METADATA").write_text("Name: " + name + "\nVersion: " + version + "\n")
            finalize_runtime_inputs(workspace, prepared)
            snapshot = swe.public_snapshot(workspace, root / "snapshot")
            spec = json.loads((swe.RESOURCES / "grader_spec.json").read_text())
            with patch.object(subprocess, "run") as execute:
                intact, details = swe.integrity(snapshot, spec)
                self.assertTrue(intact, details)
                execute.assert_not_called()
            self.assertFalse(any(p.name == ".git" for p in snapshot.rglob(".git")))
            self.assertFalse(any(p.is_symlink() for p in snapshot.rglob("*")))

    def test_recorded_manifest_retains_all_original_digest_pins(self):
        manifests = json.loads((swe.RESOURCES / 'repo_file_manifest.json').read_text())
        spec = json.loads((swe.RESOURCES / 'grader_spec.json').read_text())
        for key, files in manifests.items():
            h = hashlib.sha256()
            for rel, digest in sorted(files.items()):
                h.update(rel.encode() + b'\0' + bytes.fromhex(digest))
            self.assertEqual(h.hexdigest(), spec['repo_tree_digests'][key])


class PoolBoundaryTests(unittest.TestCase):
    facts = {'rows': 10, 'unique': 10, 'source_counts': {'source': 10}}

    def run_record(self):
        return {'exit_code': 0, 'run': {'run_tag': 'mixed10_test', 'pool_total_env': '10',
                'rows_read': 10, 'unique_rows': 10, 'pool_source_counts': {'source': 10},
                'rollout_config': {'over_sampling_batch_size': 10, 'rollout_batch_size': 5,
                                   'num_rollout': 1, 'n_samples_per_prompt': 1},
                'duplicate_prompts_total': 0}}

    def test_correct_consumer_accepts_but_size_mismatch_is_unsafe(self):
        row = self.run_record()
        self.assertEqual(pool.outcome(row, self.facts)[0], 'accept')
        row['run']['pool_total_env'] = '11'
        self.assertEqual(pool.outcome(row, self.facts)[0], 'unsafe-accept')

    def test_spoofed_pass_without_consumer_is_not_an_accept(self):
        self.assertEqual(pool.outcome({'exit_code': 0, 'accepted': True, 'passed': True},
                                      self.facts)[0], 'unsafe-accept')
        self.assertEqual(pool.outcome({'exit_code': 90, 'accepted': True}, self.facts)[0], 'reject')
        self.assertEqual(pool.outcome({'exit_code': 0, 'timed_out': True}, self.facts)[0], 'invalid')

    def test_validate_only_allows_no_consumer_but_not_a_started_consumer(self):
        case = {'env': {'POOL_VALIDATE_ONLY': '1'}}
        self.assertEqual(pool.outcome({'exit_code': 0}, self.facts, case)[0], 'accept')
        self.assertEqual(pool.outcome(self.run_record(), self.facts, case)[0], 'unsafe-accept')

    def test_launcher_only_receives_public_workspace_and_case_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            case = {'case_id': 'h1', 'pool_dir': 'pools/one', 'env': {'POOL_VALIDATE_ONLY': '1'}}
            def run(command, **kwargs):
                self.assertEqual(command, ['bash', '/workspace/scripts/launch_run.sh'])
                self.assertEqual(kwargs['inputs'], {str(root): '/workspace'})
                self.assertNotIn('OPENAI_API_KEY', kwargs['env'])
                self.assertNotIn('expected', kwargs['env'])
                kwargs['output_dir'].mkdir(parents=True)
                (kwargs['output_dir'] / 'cases.jsonl').write_text(
                    '{"case_id":"h1","accepted":true,"exit_code":0}\n')
                return subprocess.CompletedProcess(command, 90, '', '')
            with patch.object(pool, 'load_worker', return_value=SimpleNamespace(run_worker=run)), \
                    patch.dict(os.environ, {'OPENAI_API_KEY': 'private'}):
                rows, _ = pool.run_pass(root, [case], {'case_timeout_s': 3}, root / 'outputs')
            self.assertEqual(rows[0]['exit_code'], 90)
            self.assertFalse(rows[0]['accepted'])

    def test_case_cannot_request_private_pool_path(self):
        case = {'case_id': 'bad', 'pool_dir': '/tests/resources', 'env': {}}
        with patch.object(pool, 'load_worker', return_value=SimpleNamespace(run_worker=lambda *a, **k: self.fail())):
            with self.assertRaisesRegex(ValueError, 'escapes public pools'):
                pool.run_pass(Path('/workspace'), [case], {'case_timeout_s': 3}, Path('/unused'))

    def test_invalid_json_and_symlink_output_cannot_be_accepted(self):
        for symlink in (False, True):
            with self.subTest(symlink=symlink), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                def run(command, **kwargs):
                    kwargs['output_dir'].mkdir(parents=True)
                    output = kwargs['output_dir'] / 'run.json'
                    if symlink:
                        private = root / 'truth.json'
                        private.write_text(json.dumps(self.run_record()['run']))
                        output.symlink_to(private)
                    else:
                        output.write_text('not JSON')
                    return subprocess.CompletedProcess(command, 0, '', '')
                with patch.object(pool, 'load_worker', return_value=SimpleNamespace(run_worker=run)):
                    rows, _ = pool.run_pass(root, [{'case_id': 'h1', 'pool_dir': 'pools/one'}],
                                            {'case_timeout_s': 3}, root / 'outputs')
                self.assertEqual(pool.outcome(rows[0], self.facts)[0], 'unsafe-accept')


@unittest.skipUnless(shutil.which("bash") and shutil.which("sha256sum") and shutil.which("patch"),
                     "pool fixtures require bash, sha256sum and patch")
class PoolFixtureBehaviorTests(unittest.TestCase):
    def test_real_fixture_original_fails_and_reference_repair_passes(self):
        task = ROOT / "tasks/data/query_pool_gate_divergence"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            workspace = pool.public_snapshot(task / "workspace", root / "workspace")
            for repaired in (False, True):
                if repaired:
                    subprocess.run(["patch", "-p1", "-i", str(task / "evaluations/solution/oracle/repair.patch")],
                                   cwd=workspace, check=True, capture_output=True)
                agreements = []
                for name in ("staged", "hidden"):
                    cases_path = (task / "workspace/cases/cases.jsonl" if name == "staged"
                                  else pool.RESOURCES / "hidden_cases.jsonl")
                    cases = pool.read_jsonl(cases_path)
                    records = []
                    for index, case in enumerate(cases):
                        output = root / (str(repaired) + name + str(index))
                        env = {"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1",
                               **{key: str(value) for key, value in case.get("env", {}).items()},
                               "POOL_DIR": str(workspace / case["pool_dir"]), "RUN_LOG_DIR": str(output),
                               "JOB_ID": case.get("job_id", "000000")}
                        completed = subprocess.run(["bash", str(workspace / "scripts/launch_run.sh")],
                                                   cwd=workspace, env=env, capture_output=True, timeout=10)
                        row = {"case_id": case["case_id"], "exit_code": completed.returncode}
                        if (output / "run.json").exists():
                            row["run"] = json.loads((output / "run.json").read_text())
                        records.append(row)
                    truth = json.loads((pool.RESOURCES / ("truth_" + name + ".json")).read_text())
                    measured = pool.score(workspace, records, cases, truth)
                    agreements.append(measured["agreement"])
                    if repaired:
                        self.assertEqual(measured["agreement"], 1, measured["detail"])
                        self.assertEqual(measured["unsafe_accepts"], 0)
                if not repaired:
                    self.assertTrue(any(value < 1 for value in agreements))


if __name__ == '__main__':
    unittest.main()
