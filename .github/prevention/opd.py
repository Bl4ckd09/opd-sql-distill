"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
from pathlib import Path
import sqlite3


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


import ast
import hashlib


def families():
    source = Path('src/opd_sql/dataset.py').read_text()
    return {n.lineno: hashlib.sha256(ast.get_source_segment(source, n).encode()).hexdigest()
            for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name) and n.func.id == 'add'}


def opd():
    family = families()
    sys.path.insert(0, str(Path('src').resolve()))
    sites = {}

    def trace(frame, event, arg):
        if (event == 'return' and frame.f_code.co_name == 'add'
                and frame.f_globals.get('__name__') == 'opd_sql.dataset'):
            task = frame.f_locals['tasks'][-1]
            sites[task.task_id] = frame.f_back.f_lineno

    sys.setprofile(trace)
    from opd_sql.dataset import Task, get_tasks
    sys.setprofile(None)
    from opd_sql.verifier import verify_completion
    tasks = [t for t in get_tasks() if t.expected_tool == 'run_sql']
    train, test = [{sites[t.task_id] for t in tasks if t.split == split}
                   for split in ('train', 'eval')]
    if not train or not test or len(sites) != len(get_tasks()):
        raise RuntimeError('incomplete add trace')
    evaluation = [t for t in tasks if t.split == 'eval']
    questions = {t.question for t in tasks if t.split == 'train'}
    db = sqlite3.connect(':memory:')
    db.executescript("""
        CREATE TABLE usage_events(event_month, api_calls, error_count);
        INSERT INTO usage_events VALUES ('2026-12', 4, 2), ('2026-12', 6, 0);
        CREATE TABLE invoice(total, tax);
        INSERT INTO invoice VALUES (100, 10);
    """)
    pair = Task('fixture', 'eval', 'filter', 'Return total and tax', 'run_sql',
                'SELECT total, tax FROM invoice')
    rate, = [t for t in tasks if t.question.startswith('What was the overall API error')
             and '2026-12' in t.question]
    refusal = next(t for t in get_tasks() if t.expected_tool == 'unanswerable')

    def score(task, sql=None):
        completion = task.reference_completion() if sql is None else json.dumps(
            dict(tool='run_sql', sql=sql))
        result = verify_completion(db, task, completion)
        return [result.exact_match, result.sql_executed]

    return dict(matching=score(pair, 'SELECT 0, 0' if mutant else None), swapped=score(pair, 'SELECT tax,total FROM invoice'),
                full_rate=score(rate, 'SELECT 20.0'),
                omit_zero_errors=score(rate, rate.reference_sql + ' AND error_count > 0'),
                fourth_decimal=score(rate, 'SELECT 20.0001'), refusal=score(refusal),
                answerable_eval=len(evaluation),
                overlapping_eval=sum(sites[t.task_id] in train for t in evaluation),
                exact_question_duplicates=sum(t.question in questions for t in evaluation),
                shared_templates=sorted(family[line] for line in train & test), train_sites=len(train), eval_sites=len(test))


result = opd()
result = {k: v for k, v in result.items() if k in ['matching', 'swapped', 'full_rate', 'omit_zero_errors', 'fourth_decimal', 'refusal', 'shared_templates']}
print(json.dumps(result, allow_nan=False))
