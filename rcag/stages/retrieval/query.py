"""Query transformation contracts."""
import re
import unicodedata


class NormalizeQueryTransformer:
    """Normalize Unicode compatibility forms and collapse whitespace."""
    capabilities = frozenset({"query_transformation", "deterministic", "local"})

    def transform(self, query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", query)).strip()
