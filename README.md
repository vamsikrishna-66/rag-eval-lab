# RAG retrieval and evaluation

Search a fictional support knowledge base, measure retrieval against labeled queries, and optionally generate a cited answer through a local Ollama model.

Requires Python 3.10+. Retrieval and evaluation use the standard library.

```sh
python rag.py --query "How long does express shipping take?"
python rag.py --eval -k 1
python rag.py --eval -k 3
python rag.py --query "How long does express shipping take?" --model YOUR_INSTALLED_MODEL
```

The corpus contains passage IDs and text. Evaluation cases contain a query and a list of relevant IDs. Pass `--corpus` and `--cases` to evaluate your own JSON files in the same format.

BM25 ranks matching passages. Recall is the mean fraction of labeled passages retrieved, and MRR is the mean reciprocal rank of the first relevant result. The no-match rate measures how often queries with no labeled answer return zero passages. The sample corpus is illustrative and its scores apply only to these cases.

Generation sends the retrieved passages to Ollama on localhost and checks that returned citation IDs exist in context. Citation checks verify references at the ID level. Review the passage text to verify that it supports each claim.

## Tests

Run `python -m unittest -v` to check ranking, retrieval metrics, citation validation, and no-match behavior. The generation tests use mocked responses and run without an Ollama installation.
