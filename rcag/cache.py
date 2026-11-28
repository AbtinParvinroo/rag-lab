import hashlib
import json
import threading
from collections import OrderedDict

class BoundedCache:
    """Thread-safe bounded LRU cache; callers provide complete configuration identity."""
    def __init__(self, max_entries: int = 512):
        if max_entries < 1:
            raise ValueError("max_entries must be positive.")
        self.max_entries = max_entries
        self._items = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def make_key(stage: str, input_value, config: dict):
        canonical = json.dumps({"stage": stage, "input": input_value, "config": config}, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key, default=None):
        with self._lock:
            if key not in self._items:
                return default
            self._items.move_to_end(key)
            return self._items[key]

    def set(self, key, value):
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self):
        with self._lock:
            self._items.clear()
