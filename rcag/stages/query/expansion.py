"""Explicit, deterministic query transforms; no hidden model calls."""
from __future__ import annotations
import re
import unicodedata
from rcag.core import ConfigurationError

class ExplicitSynonymExpander:
    """Expand exact terms using config grammar: term=alt1,alt2;other=alt."""
    def __init__(self, rules: str, max_expansions_per_term: int = 3):
        if not isinstance(rules, str) or len(rules) > 8000:
            raise ConfigurationError("synonym rules must be a string no longer than 8000 characters")
        if type(max_expansions_per_term) is not int or not 1 <= max_expansions_per_term <= 10:
            raise ConfigurationError("max_expansions_per_term must be in 1..10")
        parsed = {}
        for rule in filter(None, (part.strip() for part in rules.split(";"))):
            if "=" not in rule: raise ConfigurationError("Each synonym rule must use term=alternative1,alternative2")
            term, alternatives = rule.split("=", 1)
            term = term.strip().casefold()
            values = [v.strip() for v in alternatives.split(",") if v.strip()]
            if not term or not values or len(values) > max_expansions_per_term or any(len(v) > 100 for v in values):
                raise ConfigurationError("Invalid or oversized synonym rule")
            parsed[term] = tuple(dict.fromkeys(values))
        self.rules = parsed

    def transform(self, query: str) -> str:
        if not isinstance(query, str): raise ConfigurationError("query must be text")
        normalized = unicodedata.normalize("NFKC", query)
        additions = []
        for term, values in self.rules.items():
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", normalized, flags=re.I):
                additions.extend(v for v in values if not re.search(rf"(?<!\w){re.escape(v)}(?!\w)", normalized, flags=re.I))
        return normalized if not additions else normalized + " " + " ".join(dict.fromkeys(additions))

class KeywordQueryTransformer:
    """Extract a deterministic lexical query; not a semantic query planner."""
    _STOP = frozenset("a an the and or but if then of to in on at for from by is are was were be with as this that what which who how why when where le la les un une des et ou de du en pour dans est sont que qui comment pourquoi quand où".split())
    def transform(self, query: str, max_terms: int = 12) -> str:
        if not isinstance(query, str) or type(max_terms) is not int or not 1 <= max_terms <= 100:
            raise ConfigurationError("query must be text and max_terms must be in 1..100")
        terms = []
        for term in re.findall(r"\w+", unicodedata.normalize("NFKC", query).casefold(), flags=re.UNICODE):
            if len(term) > 1 and term not in self._STOP and term not in terms: terms.append(term)
            if len(terms) >= max_terms: break
        return " ".join(terms)
