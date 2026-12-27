from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from opd_sql.dataset import get_tasks
from opd_sql.db import build_database
from opd_sql.multi_db import MultiDBVerifier, SEEDS
from opd_sql.ood_db import OOD_TASKS
from opd_sql.rescore import replay, replay_rollouts
from opd_sql.verifier import verify_completion


def test_reference_answers_and_protocol():
    assert not (set(SEEDS['train']) & (set(SEEDS['saas']) | set(SEEDS['health'])))
    for suite, tasks, count in [('train', get_tasks('train'), 8),
                                ('saas', get_tasks('eval'), 51), ('health', OOD_TASKS, 51)]:
        with MultiDBVerifier(suite) as verifier:
            for task in tasks:
                result = verifier.score(task, task.reference_completion())
                assert result.exact_match and result.reward == 1, (task.task_id, result)
            assert len(verifier.connections) == len(set(verifier.seeds)) == count
            db = next(iter(verifier.connections.values()))
            assert db.execute('PRAGMA query_only').fetchone() == (1,)
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute('SELECT 1')


def test_known_zero_error_false_positive():
    task = next(t for t in get_tasks('eval') if t.task_id == 'sql_154')
    path = Path(__file__).resolve().parents[1] / 'results/family_v2/opd_3b_dora.json'
    answer = next(r['completion'] for r in json.loads(path.read_text())['results']
                  if r['task_id'] == task.task_id)
    with closing(build_database()) as db:
        assert verify_completion(db, task, answer).exact_match
    with MultiDBVerifier('saas') as verifier:
        score = verifier.score(task, answer)
        assert not score.exact_match and score.failed_seed == 0
        assert score.reward == 0.4 and score.error == 'result_mismatch'
        assert len(verifier.connections) == 2
        equivalent = task.reference_completion().replace('FROM', '  FROM')
        assert verifier.score(task, equivalent).exact_match


def test_wrong_domain_and_rollout_inputs():
    with MultiDBVerifier('train') as verifier:
        with pytest.raises(ValueError, match='Wrong fixture'):
            verifier.score(OOD_TASKS[0], '{}')
        task = get_tasks('train')[0]
        row = dict(task_id=task.task_id, tier=task.tier, completions=['bad'], exact=[True])
        data = dict(samples=1, rows=[row])
        assert replay_rollouts(data, verifier)[0]['exact'] == [False]
        assert row['exact'] == [True]
        data['samples'] = 2
        with pytest.raises(ValueError, match='Invalid training'):
            replay_rollouts(data, verifier)


def test_replay_nested_arms_and_duplicate_ids(tmp_path):
    def arm(task):
        return {'results': [dict(task_id=task.task_id, tier=task.tier,
                                 completion=task.reference_completion(), exact_match=False)]}
    obj = {'id': arm(get_tasks('eval')[0]), 'ood': arm(OOD_TASKS[0])}
    path = tmp_path / 'arms.json'
    path.write_text(json.dumps(obj))
    rows = list(replay(tmp_path))
    assert [(r[1], r[4], r[5]) for r in rows] == [('saas', False, True), ('health', False, True)]
    obj['id']['results'] *= 2
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='Duplicate|Invalid task'):
        list(replay(tmp_path))


def test_evaluation_entrypoint_uses_multi_db(monkeypatch):
    """Run the Modal evaluation helper locally with a fixed decoded response."""
    import ast
    import sys
    import time
    from contextlib import nullcontext
    from types import SimpleNamespace

    script = Path(__file__).resolve().parents[1] / 'modal_app.py'
    module = ast.parse(script.read_text())
    module.body = [n for n in module.body if getattr(n, 'name', '') == '_evaluate_model']
    env = dict(time=time, MODAL_RATES_PER_HR={})
    exec(compile(module, str(script), 'exec'), env)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(no_grad=nullcontext))

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            return 'prompt'

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(to=lambda device: {'input_ids': SimpleNamespace(shape=(1, 1))})

        def decode(self, *args, **kwargs):
            return answer

    class Output:
        def __getitem__(self, index):
            return []

    model = SimpleNamespace(eval=lambda: None, device='cpu', generate=lambda **kwargs: Output())
    task = next(t for t in get_tasks('eval') if t.task_id == 'sql_154')
    answer = json.dumps(dict(tool='run_sql', sql=task.reference_sql + ' AND error_count > 0'))
    result = env['_evaluate_model'](model, Tokenizer(), [task], 'test', 'mock', 'cpu')
    assert result['verification']['seeds'] == list(SEEDS['saas'])
    assert result['results'][0]['failed_seed'] == 0
    assert result['results'][0]['exact_match'] is False
    answer = OOD_TASKS[0].reference_completion()
    result = env['_evaluate_model'](model, Tokenizer(), OOD_TASKS[:1], 'test', 'mock', 'cpu', suite='health')
    assert result['results'][0]['exact_match'] is True
