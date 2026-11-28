from __future__ import annotations
import argparse, hashlib, json, tempfile, zipfile, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rcag.stage_catalog import standard_catalog
from rcag.source_export import export_source

parser = argparse.ArgumentParser(description='Validate one source ZIP per registered RCAG Stage/Method.')
parser.add_argument('--output', default='RCAG_SOURCE_EXPORT_MATRIX.json')
parser.add_argument('--output-dir', default=None, help='Optional directory to retain individual ZIPs; otherwise use a temporary directory.')
args = parser.parse_args()
methods = [f'{spec.stage_type}/{spec.method}' for spec in standard_catalog().methods()]
rows = []
with tempfile.TemporaryDirectory(prefix='rcag-source-export-validation-') as temp_dir:
    export_dir = Path(args.output_dir).resolve() if args.output_dir else Path(temp_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    for method_id in methods:
        filename = method_id.replace('/', '__') + '.zip'
        archive_path = export_dir / filename
        try:
            manifest = export_source([method_id], archive_path)
            with zipfile.ZipFile(archive_path) as archive:
                corrupt = archive.testzip()
                if corrupt:
                    raise RuntimeError(f'corrupt archive member {corrupt}')
                payload = json.loads(archive.read('export_manifest.json'))
                if payload.get('stage_methods') != [method_id]:
                    raise RuntimeError('manifest Stage/Method identity mismatch')
                for name, digest in payload.get('files', {}).items():
                    if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                        raise RuntimeError(f'SHA-256 mismatch: {name}')
                if 'pyproject.toml' not in archive.namelist() or 'tests/test_export_contracts.py' not in archive.namelist():
                    raise RuntimeError('required editable-project files missing')
            rows.append({'method': method_id, 'status': 'PASS', 'files': len(payload.get('files', {})),
                         'sha256_verified': True, 'editable_project_files': True})
        except Exception as exc:
            rows.append({'method': method_id, 'status': 'FAIL', 'detail': f'{type(exc).__name__}: {exc}'})
        finally:
            if not args.output_dir:
                archive_path.unlink(missing_ok=True)
out = Path(args.output).resolve()
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
from collections import Counter
print('SUMMARY', dict(Counter(row['status'] for row in rows)))
print('REPORT', out)
