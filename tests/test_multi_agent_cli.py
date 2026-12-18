import json
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from devagent.coding import repair_cli
from devagent.coding.benchmark import BENCHMARK_TASKS
from devagent.coding.repair import RepairResult, RepairStatus
from devagent.orchestration import AgentRole, ModelCallBudgetExceeded, RoleMeter, WorkflowStatus
from devagent.orchestration.benchmark import ReferenceMultiRoleProvider
from devagent.orchestration.coding_workflow import MultiAgentRepairResult, ProposalAttempt
import devagent.orchestration.coding_workflow as workflow


@pytest.fixture
def workspace(tmp_path):
    task = BENCHMARK_TASKS[0]
    (tmp_path / 'solution.py').write_text(task.buggy_source, encoding='utf-8')
    (tmp_path / 'test_public.py').write_text(task.public_tests, encoding='utf-8')
    return tmp_path


@pytest.fixture
def interactive(monkeypatch):
    monkeypatch.setattr(repair_cli, '_is_interactive', lambda: True)
    monkeypatch.setattr(repair_cli, '_confirm', lambda prompt: True)


def args(workspace, *extra):
    return ['Fix addition', '--workspace', str(workspace), '--editable', 'solution.py', '--json', *extra]


def result(status=RepairStatus.NO_PATCH):
    return RepairResult(status, '', None, None, None, 0, 0, False)


def forbidden_provider():
    pytest.fail('provider should not be initialized')


def test_default_single_dispatch(workspace, interactive, monkeypatch, capsys):
    called = []
    class Loop:
        def __init__(self, actions, proposer, reviewer, **kwargs):
            called.append((proposer, kwargs))
        def run(self, task):
            return result()
    monkeypatch.setattr(repair_cli, 'RepairLoop', Loop)
    assert repair_cli.main(args(workspace), provider_factory=forbidden_provider) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload['strategy'] == 'single'
    assert payload['model_call_limit'] == 3
    assert 'multi_agent' not in payload
    assert isinstance(called[0][0], repair_cli.StructuredModelPatchProposer)
    assert called[0][1]['max_attempts'] == 3


@pytest.mark.parametrize('extra,expected', [([], 10), (['--max-attempts', '1'], 4), (['--max-model-calls', '2'], 2)])
def test_multi_dispatch_and_json_metadata(workspace, interactive, monkeypatch, capsys, extra, expected):
    seen = []
    attempt = ProposalAttempt(1, uuid4(), WorkflowStatus.COMPLETED, ('plan', 'propose', 'review'), 3, 2)
    object.__setattr__(attempt, 'raw_role_message', 'private role message')
    def fake_run(**kwargs):
        seen.append(kwargs)
        return MultiAgentRepairResult(result(), (attempt,), 'completed', 'private tester note', {'total': {'known_total_tokens': None}}, 1, 0)
    monkeypatch.setattr(workflow, 'run_multi_agent_repair', fake_run)
    assert repair_cli.main(args(workspace, '--strategy', 'multi', *extra), provider_factory=forbidden_provider) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload['strategy'] == 'multi'
    assert payload['model_call_limit'] == expected == seen[0]['max_model_calls']
    assert seen[0]['editable_files'] == ('solution.py',)
    assert seen[0]['task'] == 'Fix addition'
    assert callable(seen[0]['human_reviewer'])
    multi = payload['multi_agent']
    assert set(multi) == {'proposal_attempts', 'review_rejections', 'budget_denials', 'tester_status', 'role_usage'}
    assert set(multi['proposal_attempts'][0]) == {'attempt', 'workflow_id', 'status', 'dispatch_order', 'message_count', 'artifact_count'}
    assert multi['proposal_attempts'][0]['workflow_id'] == str(attempt.workflow_id)
    assert 'private tester note' not in captured.out + captured.err
    assert 'private role message' not in captured.out + captured.err


@pytest.mark.parametrize('extra', [
    ['--strategy', 'multi', '--proposal-format', 'diff'],
    ['--strategy', 'single', '--max-model-calls', '1'],
    ['--strategy', 'invalid'], ['--strategy', 'multi', '--max-model-calls', '0'],
    ['--strategy', 'multi', '--max-model-calls', '17'],
    ['--strategy', 'multi', '--max-model-calls', 'abc'],
])
def test_invalid_strategy_or_budget_rejected(workspace, interactive, extra):
    with pytest.raises(SystemExit) as exc:
        repair_cli.main(args(workspace, *extra), provider_factory=forbidden_provider)
    assert exc.value.code == 2


def test_start_denied_no_repair(workspace, monkeypatch):
    monkeypatch.setattr(repair_cli, '_is_interactive', lambda: True)
    monkeypatch.setattr(repair_cli, '_confirm', lambda prompt: False)
    monkeypatch.setattr(workflow, 'run_multi_agent_repair', lambda **kwargs: pytest.fail('repair executed'))
    before = (workspace / 'solution.py').read_bytes()
    assert repair_cli.main(args(workspace, '--strategy', 'multi'), provider_factory=forbidden_provider) == 1
    assert (workspace / 'solution.py').read_bytes() == before


def test_noninteractive_rejected(workspace, monkeypatch):
    monkeypatch.setattr(repair_cli, '_is_interactive', lambda: False)
    with pytest.raises(SystemExit) as exc:
        repair_cli.main(args(workspace, '--strategy', 'multi'), provider_factory=forbidden_provider)
    assert exc.value.code == 2


def test_metered_usage_forwarded_to_role_meter():
    valid = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12)
    invalid = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=99)
    class Provider:
        last_usage = None
        count = 0
        def complete(self, messages, **kwargs):
            self.count += 1
            if self.count == 1: self.last_usage = valid
            if self.count == 3: self.last_usage = invalid
            if self.count == 4: self.last_usage = None
            return {'role': 'assistant', 'content': 'ok'}
    metered = repair_cli.MeteredProvider(Provider)
    meter = RoleMeter(metered)
    for _ in range(4):
        meter.complete(AgentRole.PLANNER, [{'role': 'user', 'content': 'task'}])
    summary = meter.summary()['total']
    assert summary['attempted_calls'] == 4
    assert summary['usage_covered_calls'] == 1
    assert summary['known_total_tokens'] == 12
    assert summary['actual_total_tokens'] is None
    assert metered.summary()['complete'] == 1
    assert metered.last_usage is None


def test_cli_passes_limit_to_real_shared_budget(workspace, interactive, monkeypatch, capsys):
    calls = []
    class Provider:
        last_usage = None
        def complete(self, messages, **kwargs):
            calls.append(messages)
            return {'role': 'assistant', 'content': 'ok'}
    class Loop:
        def __init__(self, actions, proposer, human_reviewer, **kwargs):
            self.meter = proposer.meter
        def run(self, task):
            self.meter.complete(AgentRole.PLANNER, [{'role': 'user', 'content': task}])
            with pytest.raises(ModelCallBudgetExceeded):
                self.meter.complete(AgentRole.CODER, [{'role': 'user', 'content': task}])
            return result()
    monkeypatch.setattr(workflow, 'RepairLoop', Loop)
    assert repair_cli.main(args(workspace, '--strategy', 'multi', '--max-model-calls', '1'), provider_factory=Provider) == 1
    payload = json.loads(capsys.readouterr().out)
    assert len(calls) == 1
    assert payload['multi_agent']['budget_denials'] == 1
    assert payload['multi_agent']['role_usage']['budget']['attempted_model_calls'] == 1


@pytest.mark.skipif(os.environ.get('DEVAGENT_DOCKER_INTEGRATION') != '1', reason='requires local docker integration')
def test_reference_provider_real_docker_repair(workspace, interactive, capsys):
    provider = ReferenceMultiRoleProvider(BENCHMARK_TASKS[0])
    assert repair_cli.main(args(workspace, '--strategy', 'multi', '--max-attempts', '1', '--max-model-calls', '4'), provider_factory=lambda: provider) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['repair_verified'] is True
    assert (workspace / 'solution.py').read_text(encoding='utf-8') == BENCHMARK_TASKS[0].reference_source
    assert payload['multi_agent']['role_usage']['budget']['attempted_model_calls'] <= 4


def test_dictionary_usage_forwarding_and_stale_protection():
    valid = {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}
    invalid = {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 99}
    class Provider:
        last_usage = None
        count = 0
        def complete(self, messages, **kwargs):
            self.count += 1
            if self.count == 1:
                self.last_usage = valid
            elif self.count == 3:
                self.last_usage = invalid
            return {'role': 'assistant', 'content': 'ok'}
    metered = repair_cli.MeteredProvider(Provider)
    meter = RoleMeter(metered)
    for _ in range(3):
        meter.complete(AgentRole.PLANNER, [{'role': 'user', 'content': 'task'}])
    assert meter.summary()['total']['usage_covered_calls'] == 1
    assert meter.summary()['total']['known_total_tokens'] == 12
    assert meter.summary()['total']['actual_total_tokens'] is None
    assert metered.summary()['complete'] == 1
    assert metered.last_usage is None


@pytest.mark.parametrize('json_output', [False, True])
def test_smoke_script_uses_reference_provider_and_cleans_workspace(monkeypatch, capsys, json_output):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'smoke_multi_agent_cli.py'
    spec = importlib.util.spec_from_file_location('smoke_multi_agent_cli_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []
    def fake_repair(arguments, *, provider_factory):
        assert isinstance(provider_factory(), ReferenceMultiRoleProvider)
        assert arguments[arguments.index('--strategy') + 1] == 'multi'
        assert arguments[arguments.index('--max-attempts') + 1] == '1'
        assert arguments[arguments.index('--max-model-calls') + 1] == '4'
        assert ('--json' in arguments) == json_output
        workspace = Path(arguments[arguments.index('--workspace') + 1])
        seen.append(workspace)
        (workspace / 'solution.py').write_text(BENCHMARK_TASKS[0].reference_source, encoding='utf-8')
        if json_output:
            print(json.dumps({'status': 'verified'}))
        return 0
    monkeypatch.setattr(module, 'repair_main', fake_repair)
    assert module.main(['--json'] if json_output else []) == 0
    output = capsys.readouterr()
    assert not seen[0].exists()
    if json_output:
        assert json.loads(output.out)['status'] == 'verified'
    else:
        assert not output.out
