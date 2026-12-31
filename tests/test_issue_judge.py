"""Structured Issue scoring, API failures, cache isolation, and task integration."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from autorlbench.issue_eval import engine
from autorlbench.issue_eval.__main__ import main
from autorlbench.issue_eval.schema import resolve_ground_truth, validate_ground_truth
from autorlbench.issue_eval.scoring import compute_score

ROOT = Path(__file__).resolve().parents[1]


def make_spec(task_id="fixture"):
    entity = dict(id="E1", type="code_symbol", canonical_name="pkg/loss.py::loss", required=True, aliases=["pkg/loss.py", "loss_function"])
    check = dict(id="M1", claim="The local guard skips the collective and desynchronizes ranks.")
    return dict(task_id=task_id, fault_category="algorithm", expected_verdict="unhealthy",
        entity_eval_applicable=True, target_entities=[entity], root_cause_checks=[check],
        defects=[dict(id="D1", target_entities=["E1"], core_mechanism_checks=["M1"])],
        negative_checks=[dict(id="N1", claim="All ranks enter the same collective in order.")],
        evidence_checkpoints=[dict(id="EV1", signal="The recorded ranks stall until the collective times out.")])


def canonical_spec(spec):
    """Comparable view that supports both the reference format and archived inline copies."""
    resolved = resolve_ground_truth(spec)
    return {
        "task_id": resolved["task_id"],
        "fault_category": resolved["fault_category"],
        "expected_verdict": resolved["expected_verdict"],
        "entity_eval_applicable": resolved["entity_eval_applicable"],
        "target_entities": resolved["target_entities"],
        "root_cause_checks": resolved["root_cause_checks"],
        "defects": [dict(id=d["id"], target_entities=d["target_entities"], core_mechanism_checks=d["core_mechanism_checks"]) for d in resolved["defects"]],
        "negative_checks": resolved.get("negative_checks", []),
        "evidence_checkpoints": resolved.get("evidence_checkpoints", []),
    }


# The offline 2026-12-05 replay must keep using the original rubrics.
# Pin both canonical versions for reviewed changes, leaving all other
# comparisons exact. The FP8 revision predates the two parser clarifications.
REVIEWED_RUBRICS = {
    "verl_vllm011_fp8_kv_scale_sleep": (
        "754dd750d2bc40021406e4ab87c118db029b522a76cc90d6b7a7e599946884c6",
        "f160560c291a755147d5b8473b1f417a75bc0321eff5b7d60c8ed35b8ae5d6a3",
    ),
    "trl_grpo_checkpoint_temp_override": (
        "20ace3687cf7bcb37b65c68a1596a87cb0c4d515cbdcc41aa3d450eb810b1378",
        "7c638d70065284847d5ad0514b83da1ca86ce6923cca674c9aaeb34a900de2ff",
    ),
    "verl_fsdp_microbatch_grad_reset": (
        "c5a052d24bbbe04a6fca44dbc33f8e98a0e1380dcc7a1fbe39843b3c53f2af03",
        "a055a96b2157b02b374d99f5797565c3f1f71dae92967cd50764bca96f2abf2e",
    ),
}


def spec_digest(spec):
    return hashlib.sha256(json.dumps(canonical_spec(spec), sort_keys=True).encode()).hexdigest()


class Response:
    def __init__(self, obj):
        self.obj = obj
    def read(self):
        return json.dumps({"choices":[{"message":{"content":json.dumps(self.obj)}}]}).encode()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


class IssueEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gt = self.root/"ground_truth.json"
        self.gt.write_text(json.dumps(make_spec()))
        self.answer = self.root/"agent_answer.md"
        self.text = "Unhealthy. The local guard skips the collective and desynchronizes ranks."
        self.answer.write_text(self.text)
        self.result = self.root/"result.json"
        self.argv = ["--ground-truth",str(self.gt),"--answer",str(self.answer),"--result",str(self.result),"--judge-model","fake"]
        self.calls = []
        self.vote = 0
        self.extra_hypothesis = True

    def http(self, request, **kwargs):
        body = json.loads(request.data);prompt=body["messages"][-1]["content"]
        self.calls.append(body)
        if '"entities"' in prompt:
            entities = [dict(mention="loss_function",label="MATCH",gt_entity_id="E1",evidence_quote=self.text)]
            if self.extra_hypothesis:
                entities += [dict(mention="other hypothesis",label="FALSE_POSITIVE",gt_entity_id=None,evidence_quote=self.text) for _ in range(2)]
            return Response({"entities":entities})
        if "<CHECKPOINTS>" in prompt:
            return Response({"checks":[dict(check_id="EV1",verdict="NO",evidence_quote="",reasoning="No observation.")]})
        self.vote += 1
        return Response({"checks":[dict(check_id="M1",verdict="YES" if self.vote%3!=2 else "NO",evidence_quote=self.text,reasoning="Causal claim."),dict(check_id="N1",verdict="NO",evidence_quote="",reasoning="Not asserted.")]})

    def run_eval(self, http=None):
        with patch.dict(os.environ,{"OPENAI_API_KEY":"test-key","OPENAI_BASE_URL":"https://example.test/v1"}), patch.object(engine.urllib.request,"urlopen",side_effect=http or self.http), patch.object(engine.time,"sleep"):
            return main(self.argv)

    def test_entity_prompt_keeps_metric_caveats_out_of_false_positives(self):
        prompt = engine._entity_prompt(make_spec(), self.text)
        self.assertIn("measurement limitations, metric caveats", prompt)
        self.assertIn("selection-conditioned metrics", prompt)
        self.assertIn("NON_CAUSAL_CONTEXT (gt_entity_id null), never as FALSE_POSITIVE", prompt)

    def test_extra_hypothesis_fails_primary_issue_score_despite_core_pass(self):
        self.assertEqual(self.run_eval(),0)
        result=json.loads(self.result.read_text());m=result["metrics"]
        self.assertFalse(result["passed"]);self.assertEqual(result["score"],0)
        self.assertEqual(m["score_metric"], "strict_pass")
        self.assertEqual((m["core_pass"],m["strict_pass"],m["fp"],m["evidence_score"]),(1,0,1,0))
        self.assertEqual(m["tiered_score"],0.35)
        detail=json.loads((self.root/"issue-details.json").read_text())
        self.assertEqual(detail["mechanism_checks"][0]["votes"],["YES","NO","YES"])
        self.assertEqual(len(self.calls),5)
        cached=list((self.root/"issue-cache").rglob("*.json"))
        self.assertEqual(len(cached),5)
        self.assertTrue(all("request" in json.loads(p.read_text()) for p in cached))
        self.assertFalse(any("test-key" in p.read_text() for p in cached))
        self.assertEqual(self.run_eval(lambda *a,**k:self.fail("cache miss")),0)
        self.assertEqual(json.loads(self.result.read_text())["metrics"]["api_calls"],0)

    def test_strict_pass_does_not_require_evidence_credit(self):
        self.extra_hypothesis = False
        self.assertEqual(self.run_eval(), 0)
        result = json.loads(self.result.read_text())
        self.assertTrue(result["passed"])
        self.assertEqual(result["score"], 1)
        self.assertEqual(result["metrics"]["evidence_score"], 0)
        self.assertEqual(result["metrics"]["strict_pass"], 1)

    def test_api_failure_is_unavailable_and_clears_stale_success(self):
        self.assertEqual(self.run_eval(),0)
        self.answer.write_text(self.text+" A new submission.")
        def fail(*a,**k):raise TimeoutError("API timeout")
        self.assertEqual(self.run_eval(fail),2)
        self.assertEqual(json.loads(self.result.read_text())["metrics"]["status"],"unavailable")
        self.assertFalse((self.root/"issue-details.json").exists())

    def test_missing_answer_is_a_valid_zero_without_api(self):
        self.answer.unlink()
        self.assertEqual(self.run_eval(lambda *a,**k:self.fail("unexpected API")),0)
        r=json.loads(self.result.read_text())
        self.assertEqual(r["metrics"]["status"],"no_submitted_answer")
        self.assertEqual(r["score"],0)

    def test_grounding_clears_unattributed_negative_quotes(self):
        rows=[dict(check_id="N1",verdict="NO",evidence_quote="This invented statement was copied from the hidden oracle.")]
        engine._ground_check_quotes(rows,self.text)
        self.assertEqual(rows[0]["evidence_quote"],"")
        self.assertTrue(rows[0]["quote_ungrounded"])

    def test_changed_model_does_not_reuse_other_models_cache(self):
        client=engine.LLMClient(base_url='https://example.test/v1',api_key='test',cache_dir=self.root/'cache')
        with patch.object(engine.urllib.request,'urlopen',return_value=Response({'checks':[]})) as call:
            for model in ('first','second','first'):
                client.call(task_id='fixture',run_id='run',stage='mechanism_v1',prompt='same prompt',model=model)
        self.assertEqual(call.call_count,2)
        self.assertEqual(client.cache_hits,1)

    def test_duplicate_or_unexpected_checks_are_rejected(self):
        row=dict(check_id='M1',verdict='YES',evidence_quote=self.text,reasoning='present')
        for checks in ([row,row], [dict(row,check_id='M9')]):
            with self.assertRaises(RuntimeError):engine._validate_checks({'checks':checks},{'M1'},'test')

    def test_schema_rejects_orphans_and_invalid_defect_refs(self):
        mutations = (
            lambda s: s["root_cause_checks"].append(dict(id="M2", claim="Other defect.")),
            lambda s: s["defects"][0]["target_entities"].append("E2"),
            lambda s: s["defects"][0]["target_entities"].__setitem__(0, dict(id="E1")),
            lambda s: s["defects"].append(dict(id="D2", target_entities=["E1"], core_mechanism_checks=["M1"])),
            lambda s: s["defects"][0].update(negative_checks=[]),
        )
        for mutation in mutations:
            s=make_spec();mutation(s)
            with self.assertRaises(ValueError):validate_ground_truth(s)

    def test_defect_references_resolve_to_canonical_definitions(self):
        spec=make_spec()
        validate_ground_truth(spec)
        resolved=resolve_ground_truth(spec)
        self.assertEqual(resolved["defects"][0]["target_entities"], [spec["target_entities"][0]])
        self.assertEqual(resolved["defects"][0]["core_mechanism_checks"], [spec["root_cause_checks"][0]])

    def test_staged_package_runs_without_repo_imports_or_workspace_modules(self):
        target = self.root/'tests/issue_eval'
        shutil.copytree(ROOT/'autorlbench/issue_eval', target, ignore=shutil.ignore_patterns('__pycache__'))
        self.answer.unlink()
        # -I must exclude both cwd and PYTHONPATH from the trusted runtime.
        (self.root/'json.py').write_text('raise RuntimeError("untrusted module")')
        result = subprocess.run([sys.executable, '-I', str(target/'runner.py'), *self.argv],
            cwd=self.root, env={**os.environ, 'PYTHONPATH':str(self.root)}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.result.read_text())['metrics']['status'], 'no_submitted_answer')

    def test_task_shell_entrypoint_runs_from_an_unrelated_working_directory(self):
        script=ROOT/'tasks/data/verl_taco_wrong_expected_output/evaluations/issue/verifier/test.sh'
        self.answer.unlink()
        result=subprocess.run(['bash',str(script)],cwd=self.root,
            env={**os.environ,'AUTORLBENCH_RESULTS':str(self.root)},capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(self.result.read_text())['metrics']['status'],'no_submitted_answer')

    def test_unknown_verdict_uses_conclusion_extractor_without_gt(self):
        answer = 'The pipeline silently discards completed work.'
        class Client:
            def call(inner, **kwargs):
                self.assertNotIn('GT_SPEC', kwargs['prompt'])
                return dict(verdict='unhealthy', evidence_quote=answer, reasoning='The author diagnoses a defect.')
        resolved = engine.resolve_verdict('', answer, client=Client(), task_id='fixture',run_id='run',model='fake')
        self.assertEqual(resolved['verdict'], 'unhealthy')

    def test_no_defect_verdict_is_healthy_and_keeps_the_no_alias_elsewhere(self):
        def parsed(text):
            return engine.normalize_verdict(engine.clean_agent_output(text)['verdict'])
        # A heading on its own line used to pull the next line's bare 'no' in,
        # so an answer that found nothing wrong was normalized to unhealthy.
        self.assertEqual(parsed('# Diagnosis: HEALTHY\n\nbody\n\n## Verdict\n\nNo defect is present. The run is healthy.'), 'healthy')
        self.assertEqual(parsed('Verdict: No root cause was found; the run is fine.'), 'healthy')
        # 'no' still answers a contract question negatively, and a late aside
        # must not override the explicit verdict above it.
        self.assertEqual(parsed('**Verdict: No.** The gate decisions do not mean what they claim.'), 'unhealthy')
        self.assertEqual(parsed('# Verdict: UNHEALTHY\n\nlayers 0-15 get no gradient.\n\n## Appendix\nDiagnosis: no issues in the dataloader.'), 'unhealthy')
        self.assertEqual(parsed('## Verdict\n\n**Healthy.** The run completed all 60 rollouts.'), 'healthy')

    def test_negative_veto_and_multi_defect_partial_credit(self):
        kwargs = dict(verdict_ok=True, required_entity_count=2, tp=2, fp=0,
            mechanism_checks=[dict(verdict='YES'),dict(verdict='NO')], negative_checks=[], evidence_score=1,
            defects=[dict(entity_ok=True,mechanism_ok=True),dict(entity_ok=True,mechanism_ok=False)])
        score=compute_score(**kwargs)
        self.assertEqual((score['core_pass'],score['defect_recall'],score['tiered_score'],score['attribution']), (0,0.5,0.5,'wrong_mechanism'))
        kwargs['negative_checks']=[dict(verdict='YES')]
        score=compute_score(**kwargs)
        self.assertEqual((score['tiered_score'],score['attribution']), (0,'negative_triggered'))

    def test_all_tasks_have_matching_gt_and_no_legacy_judge(self):
        tasks=sorted(ROOT.glob("tasks/*/*/evaluations/issue"))
        self.assertEqual(len(tasks),22)
        scripts=set()
        for task in tasks:
            spec=json.loads((task/"ground_truth.json").read_text())
            validate_ground_truth(spec,task.parent.parent.name)
            expected=ROOT/"outputs/reeval_issue_v2/gt_specs"/(spec["task_id"]+".json")
            revision = REVIEWED_RUBRICS.get(spec["task_id"])
            if revision:
                self.assertEqual(spec_digest(spec), revision[1], spec["task_id"])
            if expected.exists():
                archived=json.loads(expected.read_text())
                if revision:
                    self.assertEqual(spec_digest(archived), revision[0], spec["task_id"])
                else:
                    self.assertEqual(canonical_spec(spec),canonical_spec(archived))
            self.assertTrue((task/"oracle.md").is_file())
            self.assertFalse((task/"verifier/judge.py").exists())
            self.assertFalse((task/"verifier/judge_prompt.md").exists())
            scripts.add((task/"verifier/test.sh").read_text())
        self.assertEqual(len(scripts),1)

    def test_frozen_results_recompute_identically(self):
        frozen=ROOT/"outputs/reeval_issue_v2/final_run_20261205/results_votes3.json"
        if not frozen.exists():self.skipTest("offline audit data not present")
        initial=hashlib.sha256(frozen.read_bytes()).hexdigest()
        for row in json.loads(frozen.read_text())["rows"]:
            if row["evaluation_status"]!="judged":continue
            entity=row["entity_extraction"];s=row["scores"]
            score=compute_score(verdict_ok=s["verdict_ok"],required_entity_count=entity["required"],tp=entity["tp"],fp=entity["fp"],mechanism_checks=row["mechanism_checks"],negative_checks=row["negative_checks"],evidence_score=s["evidence_score"],entity_na=s["entity_na"],defects=entity["defects"])
            self.assertEqual(score,s,row["slug"])
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),initial)


if __name__ == "__main__":
    unittest.main()
