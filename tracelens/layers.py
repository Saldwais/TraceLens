import json
from pathlib import Path

def load_layer_thresholds(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate threshold key: {key}")
            result[key] = value
        return result
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if value is None:
        raise ValueError("layer thresholds must be a nonempty object")
    return value
