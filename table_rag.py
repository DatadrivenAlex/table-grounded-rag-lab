"""Retrieve table descriptions, then answer with exact formulas and cell IDs."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from hashlib import blake2s
from pathlib import Path
from uuid import uuid4

import chromadb
from chromadb.config import Settings


def embed(text: str) -> list[float]:
    """Deterministic lexical hashing without external models."""
    vector = [0.0] * 512
    for token in re.findall(r"\w+", text.casefold()):
        bucket = int.from_bytes(blake2s(token.encode(), digest_size=4).digest(), "big") % 512
        vector[bucket] += 1.0
    return vector


@dataclass(frozen=True)
class Table:
    title: str
    description: str
    currency: str
    rows: dict[str, dict[str, str]]


@dataclass(frozen=True)
class Answer:
    total: str | None
    currency: str | None
    cells: dict[str, str]
    reason: str | None


class TableRag:
    def __init__(self, tables: dict[str, Table]):
        self.tables = tables
        # A fresh in-memory catalog per run; no default model download or API call.
        self.client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        self.catalog = self.client.create_collection(
            name=f'table_catalog_{uuid4().hex}',
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        if tables:
            documents = [f'{tables[k].title}: {tables[k].description}' for k in sorted(tables)]
            self.catalog.add(
                ids=sorted(tables),
                documents=documents,
                embeddings=[embed(doc) for doc in documents],
            )

    def suggest(self, question: str, limit: int = 3) -> list[str]:
        """Rank candidate tables only; a human/application selects the evidence scope."""
        if limit <= 0 or not self.tables or not re.search(r"\w", question):
            return []
        return self.catalog.query(
            query_embeddings=[embed(question)], n_results=min(limit, len(self.tables)), include=[]
        )['ids'][0]

    def sum_cells(self, table_id: str, rows: list[str], column: str) -> Answer:
        if table_id not in self.tables:
            return Answer(None, None, {}, 'unknown table')
        if not rows or len(rows) != len(set(rows)):
            return Answer(None, None, {}, 'rows must be nonempty and distinct')
        table = self.tables[table_id]
        cells = {}
        cents = 0
        for row in rows:
            value = table.rows.get(row, {}).get(column)
            if not isinstance(value, str) or not re.fullmatch(r'-?[0-9]{1,12}\.[0-9]{2}', value):
                return Answer(None, None, {}, f'missing or invalid cell: {row}/{column}')
            cents += int(value.replace('.', ''))
            # JSON pointer segments use RFC 6901 escaping.
            pointer = '/'.join(part.replace('~', '~0').replace('/', '~1') for part in [
                table_id, 'rows', row, column
            ])
            cells[f'/{pointer}'] = value
        sign = '-' if cents < 0 else ''
        total = f'{sign}{abs(cents) // 100}.{abs(cents) % 100:02d}'
        return Answer(total, table.currency, cells, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('--table')
    parser.add_argument('--rows', nargs='+', default=[])
    parser.add_argument('--column', default='q1')
    parser.add_argument('--fixture', type=Path, default=Path(__file__).with_name('tables.json'))
    args = parser.parse_args()
    tables = {key: Table(**value) for key, value in json.loads(args.fixture.read_text()).items()}
    rag = TableRag(tables)
    result = {'candidates': rag.suggest(args.question)}
    if args.table:
        result['answer'] = asdict(rag.sum_cells(args.table, args.rows, args.column))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
