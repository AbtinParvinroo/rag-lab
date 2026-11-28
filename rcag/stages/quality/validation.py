import json
from rcag.core import ComponentError, ConfigurationError

class StructuredOutputValidator:
    """Validates JSON outputs against a deliberately small, explicit schema subset."""
    def __init__(self, required_fields=None, field_types=None):
        self.required_fields = set(required_fields or ())
        self.field_types = dict(field_types or {})
        if self.required_fields - set(self.field_types):
            raise ConfigurationError("Every required field must have a declared type.")

    def validate_json(self, text):
        try:
            value = json.loads(text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ComponentError("Model output is not valid JSON.") from exc
        if not isinstance(value, dict):
            raise ComponentError("Structured model output must be a JSON object.")
        missing = self.required_fields - set(value)
        if missing:
            raise ComponentError(f"Structured output is missing required fields: {', '.join(sorted(missing))}.")
        for key, expected in self.field_types.items():
            if key not in value:
                continue
            accepted = expected if isinstance(expected, tuple) else (expected,)
            invalid_boolean_number = isinstance(value[key], bool) and (int in accepted or float in accepted) and bool not in accepted
            if not isinstance(value[key], expected) or invalid_boolean_number:
                raise ComponentError(f"Structured output field '{key}' has an invalid type.")
        return value

class CitationValidator:
    """Checks explicit source IDs against sources retrieved for the current answer."""
    def validate(self, cited_chunk_ids, source_records):
        if not isinstance(cited_chunk_ids, (list, tuple)) or not all(isinstance(value, str) for value in cited_chunk_ids):
            raise ComponentError("Citations must be a list of chunk ID strings.")
        allowed = {record.get("chunk_id") for record in source_records}
        unknown = set(cited_chunk_ids) - allowed
        if unknown:
            raise ComponentError("Output contains citations that were not present in retrieved sources.")
        return list(dict.fromkeys(cited_chunk_ids))
