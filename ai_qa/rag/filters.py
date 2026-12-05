"""
Retrieval filters for RAG: keep outdated document versions out of the search,
so an old policy can never reach the prompt.
"""
OUTDATED_VERSIONS = {"3.1"}


def is_current(chunk):
    return chunk.metadata.get("version") not in OUTDATED_VERSIONS