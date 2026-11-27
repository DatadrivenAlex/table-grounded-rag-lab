# Table-Grounded RAG Lab

A portfolio demo for answering questions about small financial tables without letting a text generator invent numbers. Chroma ranks table descriptions; an explicit selection then constrains exact integer-cent arithmetic to the cited cells of one table.

```mermaid
flowchart LR
    Q[Question] --> C[Chroma: ranked table descriptions]
    C --> S[Explicit table and cell selection]
    S --> A[Exact sum or abstention]
    A --> E[Total and JSON pointer citations]
```

## Try it

Requires Python 3.11+ and `uv`:

```sh
uv run --with-requirements requirements-dev.txt python table_rag.py 'support costs by region'
uv run --with-requirements requirements-dev.txt python table_rag.py 'support costs by region' --table support_costs --rows north south
uv run --with-requirements requirements-dev.txt pytest -q
```

The second command returns `30.30 EUR`, with pointers to the two original Q1 cells. Add `--column q2` to see an abstention: a missing cell is not treated as zero. JSON input is synthetic and bundled. Run from the repository root.

The query ranks tables, not cells. The caller must supply explicit selection; no automatic natural-language parsing, model-generated prose, PDF/OCR support or cross-currency arithmetic is implemented. Hash embeddings are an offline baseline, not evidence of semantic retrieval quality. The tests verify plumbing, exact arithmetic and refusal of incomplete evidence, not real-world retrieval accuracy.
