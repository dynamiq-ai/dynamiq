# Filtering

Retrievers, writers' deletes and the `VectorStoreRetriever` tool take metadata filters in one format for every
vector store. A filter is a **comparison**, a **group** of filters, or a shorthand map of `{"field": value}` pairs.

## Comparison

```python
{"field": "year", "operator": ">=", "value": 2024}
```

- `field` is a metadata key, such as `year`. Milvus needs it as `year`; the other stores also take `metadata.year`.
- `operator` is one of `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `not in` and `contains_any`; Weaviate and
  Turbopuffer also take `contains_all`.
- `value` is a single value, or a list for `in`, `not in`, `contains_any` and `contains_all`.

Metadata text compares as whole values: `team == "eng"` does not match `"eng-leads"`. On a Weaviate property that
Weaviate tokenized into words, `!=` and `not in` can still leave out values that share words with the filter. On
Elasticsearch and OpenSearch, a text value longer than 256 characters compares by all its words, and a string compared
with a date field must be a date. A filter on the document content matches words or contained text on some stores.

## Group

```python
{
    "operator": "AND",
    "conditions": [
        {"field": "year", "operator": "==", "value": 2024},
        {"field": "companies", "operator": "in", "value": ["BMW", "Mercedes"]},
    ],
}
```

`operator` is `AND`, `OR` or `NOT`, and `conditions` holds comparisons, groups or shorthand maps.

- An `AND` group without conditions constrains nothing, so `{"operator": "AND", "conditions": []}` is the same as no
  filter. An `OR` group without conditions raises an error.
- `NOT` is supported by Qdrant, Weaviate, Milvus, Turbopuffer, Elasticsearch and OpenSearch, not by pgvector,
  Pinecone or Chroma. With one condition it means the same on every store. With several, Qdrant, Elasticsearch and
  OpenSearch exclude documents that match any of them, while Weaviate, Milvus and Turbopuffer exclude documents that
  match all of them.
- Elasticsearch and OpenSearch take groups only on the first two levels.

## Shorthand

```python
{"file_type": "report", "tags": ["q3", "q4"]}
```

Each pair is an equality, or `in` for a list, and the pairs are combined with `AND`. A store's own syntax, such as
`{"year": {"$gte": 2024}}`, is not accepted: write it as a comparison.

## Filters on a node and filters at run time

A retriever's `filters` apply to every search. Filters given at run time, by a workflow input or by an agent calling a
retriever tool, are combined with them with `AND`, so they can narrow the configured scope but never widen it. Use
the configured filters for anything a caller must not get past, such as a tenant or access filter.

## Deleting by filters

`delete_documents_by_filters` refuses filters that select every document, such as an `AND` group without conditions,
so that an empty selection built in code does not empty the collection. Call `delete_documents(delete_all=True)` to
delete everything.

## Example

```
python examples/components/rag/vector_stores/filters/filtering_example.py
```
