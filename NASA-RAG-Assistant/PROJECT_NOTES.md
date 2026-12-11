# Project Notes

## RAG data flow

1. Read the Markdown corpus from `data/`.
2. Normalize Unicode and whitespace while preserving numbers and wording.
3. Create LangChain `Document` objects with source metadata.
4. Split documents into chunks (850 characters, 140-character overlap).
5. Generate embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
6. Store chunks and metadata in a persistent Chroma collection.
7. Retrieve the top-k chunks and apply the relevance threshold.
8. Build a prompt with retrieved excerpts and recent session history.
9. Call Groq first; call Gemini only if the primary request fails.
10. Return a structured dictionary containing the answer and source metadata.

## Response schema

```python
{
    "answer": str,
    "sources": [
        {
            "title": str,
            "organization": str,
            "url": str,
            "file": str,
            "excerpt": str
        }
    ],
    "model": str | None,
    "used_fallback": bool,
    "grounded": bool
}
```
