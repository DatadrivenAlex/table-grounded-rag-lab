import json
from pathlib import Path

import pytest

from table_rag import Table, TableRag


@pytest.fixture(scope='module')
def rag():
    return TableRag({
        key: Table(**value)
        for key, value in json.loads(Path('tables.json').read_text()).items()
    })


def test_retrieval_returns_ranked_candidates(rag):
    assert rag.suggest('support costs', limit=1) == ['support_costs']
    assert rag.suggest('staff training budget', limit=1) == ['training_budget']


def test_exact_cents_and_citations(rag):
    result = rag.sum_cells('support_costs', ['north', 'south'], 'q1')
    assert (result.total, result.currency) == ('30.30', 'EUR')
    assert result.cells == {
        '/support_costs/rows/north/q1': '10.10', '/support_costs/rows/south/q1': '20.20'
    }


@pytest.mark.parametrize('table,rows,column', [
    ('unknown', ['north'], 'q1'), ('support_costs', ['north', 'north'], 'q1'),
    ('support_costs', ['north', 'south'], 'q2'), ('support_costs', [], 'q1'),
])
def test_abstain_without_partial_evidence(rag, table, rows, column):
    answer = rag.sum_cells(table, rows, column)
    assert answer.total is None and answer.reason and not answer.cells


def test_escape_pointer_and_negative_amount():
    rag = TableRag({'alpha': Table('title', 'description', 'EUR', {'n/s~': {'q': '-1.01'}})})
    answer = rag.sum_cells('alpha', ['n/s~'], 'q')
    assert answer.total == '-1.01' and answer.cells == {'/alpha/rows/n~1s~0/q': '-1.01'}


def test_invalid_currency_amount_abstains():
    rag = TableRag({'alpha': Table('title', 'description', 'EUR', {'n': {'q': '1e900'}})})
    assert rag.sum_cells('alpha', ['n'], 'q').total is None
