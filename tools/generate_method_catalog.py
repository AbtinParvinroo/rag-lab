from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rcag.stage_catalog import standard_catalog
catalog = standard_catalog()
lines = [
    '# RCAG 2.12.0 — Stage/Method Catalog',
    '',
    'The Catalog contains 76 trusted methods: 67 existing methods plus nine typed external-input adapters added for classic ordered composition.',
    '',
    '| Stage/Method | Input ports | Output ports | Required config | Optional dependency |',
    '|---|---|---|---|---|',
]
for spec in catalog.methods():
    inputs = ', '.join(f'`{name}: {contract.kind}`' for name, contract in spec.inputs.items()) or '—'
    outputs = ', '.join(f'`{name}: {contract.kind}`' for name, contract in spec.outputs.items())
    required = ', '.join(f'`{key}`' for key in sorted(spec.required_config)) or '—'
    optional = f'`{spec.optional_dependency}`' if spec.optional_dependency else '—'
    lines.append(f'| `{spec.stage_type}/{spec.method}` | {inputs} | {outputs} | {required} | {optional} |')
lines += [
    '',
    '## Added typed external inputs',
    '',
    'The following nine methods provide typed values from named runtime inputs. Their processor returns the supplied value and the declared output contract validates its type at runtime.',
    '',
    '- `input/typed-evidence` → `Evidence`',
    '- `input/typed-context` → `Context`',
    '- `input/typed-agent-result` → `AgentResult`',
    '- `input/typed-document-batch` → `DocumentBatch`',
    '- `input/typed-chunk-batch` → `ChunkBatch`',
    '- `input/typed-vector-batch` → `VectorBatch`',
    '- `input/typed-retrieval-batch` → `RetrievalBatch`',
    '- `input/typed-generation-input` → `GenerationInput`',
    '- `input/typed-generation-output` → `GenerationOutput`',
    '',
    'Existing source methods cover `Text` (`input/external`), `JsonObject` (`input/json`), `QueryInput` (`input/query`), and `IndexHandle` (`input/index-handle`).',
    '',
    'The Catalog lists trusted implementations and contracts; it does not by itself prove semantic quality. See `RCAG_2.12.0_TEST_REPORT.md` for per-method test scope and optional dependency limitations.',
]
(ROOT / 'RCAG_2.12.0_METHOD_CATALOG.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('catalog rows', len(catalog.methods()))
