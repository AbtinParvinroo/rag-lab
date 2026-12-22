"""Dependency-closed, editable source-project exporter for selected built-in processors.

The export is editable Python source, NOT a complete environment or a verified
end-to-end hosted service. No dependencies or hidden package installs are bundled.
"""
from __future__ import annotations
import ast
import hashlib
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from .core import ConfigurationError
from .registry import registry as default_registry


def _imports_of(module: str, source: str) -> set[str]:
    """Resolve static intra-package imports including imports inside functions."""
    found = set()
    tree = ast.parse(source, filename=module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name.startswith("rcag."):
                    found.add(name.name)
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = module.split(".")
                root = parts[:-node.level]
                target = ".".join(root + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if target.startswith("rcag."):
                found.add(target)
    return found


_EXPORT_ALIASES = {
    "rcag.chunking": "rcag.stages.chunking.recursive",
    "rcag.embedding": "rcag.stages.embedding.models",
    "rcag.ingestion": "rcag.stages.ingestion.local_files",
    "rcag.parsing": "rcag.stages.ingestion.parsers",
    "rcag.cleaning": "rcag.stages.processing.cleaning",
    "rcag.metadata": "rcag.stages.processing.metadata",
    "rcag.retrieval": "rcag.stages.retrieval.strategies",
    "rcag.sparse": "rcag.stages.retrieval.sparse",
    "rcag.evidence": "rcag.stages.retrieval.evidence",
    "rcag.knowledge_graph": "rcag.stages.retrieval.knowledge_graph",
    "rcag.query": "rcag.stages.retrieval.query",
    "rcag.vector_store": "rcag.stages.indexing.vector_store",
    "rcag.index_handles": "rcag.stages.indexing.handles",
    "rcag.generation": "rcag.stages.generation.providers",
    "rcag.grounding": "rcag.stages.quality.grounding",
    "rcag.nli_adapters": "rcag.stages.quality.nli",
    "rcag.validation": "rcag.stages.quality.validation",
    "rcag.agent": "rcag.stages.agent.runtime",
    "rcag.tools": "rcag.stages.agent.tools",
    "rcag.memory": "rcag.stages.agent.memory",
    "rcag.stage_adapters": "rcag.stages.adapters",
    "rcag.stage_catalog": "rcag.stages.catalog",
    "rcag.stage_processors": "rcag.stages.builtin_processors",
    "rcag.graph": "rcag.execution.scheduler",
    "rcag.evaluation": "rcag.quality.evaluation",
    "rcag.evaluation_suite": "rcag.quality.evaluation_suite",
}
_EXPORT_REVERSE = {value: key for key, value in _EXPORT_ALIASES.items()}

# The Oracle and its scoring data are proprietary and never leave the internal
# package through a customer source export.
_PROPRIETARY_EXPORT_PREFIXES = ("oracle",)


def _is_proprietary_export_path(relative: str) -> bool:
    """Return True for internal Oracle source or policy files."""
    parts = Path(relative).parts
    if not parts or parts[0] != "rcag":
        return False
    for part in parts[1:]:
        stem = part.rsplit(".", 1)[0]
        if any(stem.startswith(prefix) for prefix in _PROPRIETARY_EXPORT_PREFIXES):
            return True
    return False


def _module_path(module: str, source_root: Path) -> Path | None:
    # Source exports retain legacy flat import paths while embedding the new
    # organized implementation source, not the one-line compatibility shims.
    actual_module = _EXPORT_ALIASES.get(module, module)
    candidate = source_root / (actual_module.replace(".", "/") + ".py")
    if candidate.is_file():
        return candidate
    package = source_root / actual_module.replace(".", "/") / "__init__.py"
    return package if package.is_file() else None


def _archive_path(module: str, source_path: Path, source_root: Path) -> str:
    if module in _EXPORT_ALIASES:
        return module.replace(".", "/") + ".py"
    return source_path.relative_to(source_root).as_posix()


def _stage_definition(spec) -> dict:
    """Serialize a StageMethod into the declarative schema.json shape."""
    def type_name(typ):
        if isinstance(typ, tuple) and set(typ) == {int, float}:
            return "number"
        return typ.__name__
    return {
        "inputs": {name: port.kind for name, port in spec.inputs.items()},
        "outputs": {name: port.kind for name, port in spec.outputs.items()},
        "config": {name: type_name(typ) for name, typ in spec.config_schema.items()},
        "required": sorted(spec.required_config),
        "concurrent": bool(spec.safe_concurrent),
        "optional_dependency": spec.optional_dependency,
        "metadata": {
            "capabilities": sorted(spec.capabilities),
            "complexity_class": spec.complexity_class,
            "cost_model": spec.cost_model,
            "data_kinds": sorted(spec.data_kinds),
            "quality_metrics": sorted(spec.quality_metrics),
        },
    }


def export_source(method_ids, output_zip: str | Path, *, source_root: str | Path | None = None,
                  custom_root: str | Path | None = None, custom_sources: dict | None = None,
                  stage_registrars: dict[str, str] | None = None):
    """Create source-only ZIP of trusted registered built-ins and static dependencies.

    No arbitrary import path from user text is executed. Custom processors are
    exported by their owners, not by serializing runtime callables into code.
    ``stage_registrars`` opts exported source into trusted in-package stage
    families that are not part of the built-in catalog; each value is an
    explicit ``rcag.module:function`` reference whose function registers the
    family on a passed ``StageCatalog``.
    """
    if not isinstance(method_ids, (list, tuple, set, frozenset)) or (not method_ids and not custom_sources):
        raise ConfigurationError("Select at least one built-in or custom method")
    if any(not isinstance(value, str) or not value.strip() for value in method_ids):
        raise ConfigurationError("Method IDs must be non-empty strings")
    requested = sorted(method_ids)
    if len(requested) != len(set(requested)):
        raise ConfigurationError("Method IDs must be unique strings")
    source_root = Path(source_root) if source_root else Path(__file__).resolve().parent.parent
    if not (source_root / "rcag" / "core.py").is_file():
        raise ConfigurationError("An intact RCAG source tree is required for source export")
    registrar_refs: dict[str, tuple[str, str]] = {}
    if stage_registrars is not None:
        if not isinstance(stage_registrars, dict) or not stage_registrars:
            raise ConfigurationError("stage_registrars must be a non-empty mapping of stage type to rcag.module:function")
        for stage_type, reference in stage_registrars.items():
            if not isinstance(stage_type, str) or not stage_type.isidentifier():
                raise ConfigurationError("Stage registrar keys must be valid stage type identifiers")
            if not isinstance(reference, str) or reference.count(":") != 1:
                raise ConfigurationError(f"Stage registrar for '{stage_type}' must be 'rcag.module:function'")
            module, function = reference.split(":")
            if not module.startswith("rcag.") or not function.isidentifier():
                raise ConfigurationError(f"Stage registrar for '{stage_type}' must reference a trusted rcag module")
            if _is_proprietary_export_path(module.replace(".", "/") + ".py"):
                raise ConfigurationError(f"Stage registrar for '{stage_type}' references proprietary code")
            if _module_path(module, source_root) is None:
                raise ConfigurationError(f"Stage registrar module '{module}' is missing from the source tree")
            registrar_refs[stage_type] = (module, function)
    selected = []
    selected_stages = []
    stage_catalog = None
    for method in requested:
        if "/" in method:
            if stage_catalog is None:
                from .stage_catalog import standard_catalog
                stage_catalog = standard_catalog()
                for stage_type, (module, function) in sorted(registrar_refs.items()):
                    registrar = getattr(importlib.import_module(module), function, None)
                    if not callable(registrar):
                        raise ConfigurationError(f"Stage registrar '{module}:{function}' is not callable")
                    updated = registrar(stage_catalog)
                    if updated is not None:
                        if not hasattr(updated, "get") or not hasattr(updated, "methods"):
                            raise ConfigurationError(f"Stage registrar '{module}:{function}' must return a StageCatalog or None")
                        stage_catalog = updated
            stage_type, stage_method = method.split("/", 1)
            spec = stage_catalog.get((stage_type, stage_method))
            if not callable(spec.processor):
                raise ConfigurationError(f"Stage method '{method}' is not a trusted processor")
            if not spec.built_in and stage_type not in registrar_refs:
                raise ConfigurationError(
                    f"Stage method '{method}' is not a trusted built-in processor; "
                    "declare stage_registrars for its opt-in stage family")
            selected_stages.append((method, spec))
            continue
        spec = default_registry.spec(method)
        if not spec.built_in:
            raise ConfigurationError(f"Method '{method}' is not a trusted built-in source implementation")
        factory = spec.factory
        module = getattr(factory, "__module__", "")
        module = _EXPORT_REVERSE.get(module, module)
        name = getattr(factory, "__name__", "")
        if not module.startswith("rcag.") or not name.isidentifier() or _module_path(module, source_root) is None:
            raise ConfigurationError(f"Method '{method}' has no portable Python source factory")
        selected.append((method, spec, module, name))
    modules = {"rcag.core", "rcag.observability", "rcag.contracts.stage_io", "rcag.stage_adapters"}
    pending = modules | {item[2] for item in selected}
    while pending:
        module = pending.pop()
        if module in modules and module not in {item[2] for item in selected}:
            # Still need to scan preseeded modules on the first iteration.
            pass
        path = _module_path(module, source_root)
        if path is None:
            continue
        for dependency in _imports_of(module, path.read_text(encoding="utf-8")):
            if dependency != "rcag" and dependency not in modules and _module_path(dependency, source_root):
                modules.add(dependency)
                pending.add(dependency)
        modules.add(module)
    # A dependency may reference a subpackage's __init__; never import the full
    # original rcag/__init__ since that eagerly imports unrelated components.
    files = {}
    for module in sorted(modules):
        path = _module_path(module, source_root)
        if path:
            files[_archive_path(module, path, source_root)] = path.read_bytes()
    from . import __version__ as version
    files["rcag/__init__.py"] = (f'"""Selected RCAG source components."""\n__version__ = "{version}"\n').encode()
    if any(name.startswith("rcag.contracts.") for name in modules):
        files["rcag/contracts/__init__.py"] = b'"""Contract types for exported methods."""\n'
    if selected_stages:
        # Stage processors are trusted registered functions, but their lazy
        # dependencies span the package. Include the complete editable source
        # package for stage exports rather than producing a deceptively partial
        # ZIP that imports successfully but fails when a stage is invoked.
        for path in sorted((source_root / "rcag").rglob("*")):
            if not path.is_file() or path.suffix not in {".py", ".json"}:
                continue
            relative = path.relative_to(source_root).as_posix()
            if "__pycache__" in path.parts or path.name.endswith(".pyc"):
                continue
            if relative == "rcag/__init__.py":
                continue
            files[relative] = path.read_bytes()
        files["rcag/__init__.py"] = (f'"""Selected RCAG source components."""\n__version__ = "{version}"\n').encode()
    lines = ['"""Source-export factory bindings for selected real processor implementations."""',
             'from rcag.observability import MultiFileExecutionLogger, NullExecutionLogger, InstrumentedMethod',
             'from rcag.core import ConfigurationError, ComponentError',
             'from rcag.stage_adapters import ContractProcessor']
    for i, (_, _, module, name) in enumerate(selected):
        lines.append(f'from {module} import {name} as _Method_{i}')
    lines.append('METHOD_FACTORIES = {')
    for i, (method, _, _, _) in enumerate(selected):
        lines.append(f'    {method!r}: _Method_{i},')
    lines += ['}', 'METHOD_TYPES = {']
    for method, spec, _, _ in selected:
        lines.append(f'    {method!r}: {spec.component_type!r},')
    lines += ['}',
              'CENTRAL_LOGGER = MultiFileExecutionLogger("rcag_execution.jsonl", "rcag_logs")',
              'NULL_LOGGER = NullExecutionLogger()',
              'def _select_logger(logger, monitoring_enabled):',
              '    if type(monitoring_enabled) is not bool:',
              '        raise ConfigurationError("monitoring_enabled must be a boolean")',
              '    if logger is not None:',
              '        return logger',
              '    return CENTRAL_LOGGER if monitoring_enabled else NULL_LOGGER',
              'def create_method(method_id, *, logger=None, trace_id=None, user_id=None, stage_id=None, monitoring_enabled=False, **config):',
              '    """Create a method; monitoring is off unless explicitly enabled or a logger is supplied."""',
              '    if method_id not in METHOD_FACTORIES:',
              '        raise ConfigurationError(f"Method not included in this export: {method_id}")',
              '    instance = METHOD_FACTORIES[method_id](**config)',
              '    return InstrumentedMethod(instance, logger=_select_logger(logger, monitoring_enabled),',
              '                              stage_id=stage_id or method_id, method_id=method_id,',
              '                              trace_id=trace_id, user_id=user_id)',
              'def create_processor(method_id, *, logger=None, trace_id=None, user_id=None, stage_id=None, monitoring_enabled=False, **config):',
              '    """Uniform StageInput to StageOutput adapter; opt in to local JSONL monitoring."""',
              '    if method_id not in METHOD_TYPES:',
              '        raise ConfigurationError(f"Method not included: {method_id}")',
              '    instance = METHOD_FACTORIES[method_id](**config)',
              '    adapter = ContractProcessor(METHOD_TYPES[method_id], instance)',
              '    return InstrumentedMethod(adapter, logger=_select_logger(logger, monitoring_enabled),',
              '                              stage_id=stage_id or method_id, method_id=method_id,',
              '                              trace_id=trace_id, user_id=user_id)', '']
    if selected_stages:
        registrar_items = sorted(registrar_refs.items())
        registrar_imports = [
            f'from {module} import {function} as _register_stage_extension_{index}'
            for index, (_, (module, function)) in enumerate(registrar_items)
        ]
        registrar_calls = [
            f'    catalog = _register_stage_extension_{index}(catalog) or catalog'
            for index in range(len(registrar_items))
        ]
        stage_method_ids = [method for method, _ in selected_stages]
        lines.extend([
            'import uuid as _uuid',
            'from types import SimpleNamespace as _SimpleNamespace',
            'from rcag.stage_catalog import standard_catalog as _standard_catalog',
            f'STAGE_METHOD_IDS = frozenset({stage_method_ids!r})',
            *registrar_imports,
            'def export_stage_catalog():',
            '    """Standard catalog plus the opt-in stage families declared by this export."""',
            '    catalog = _standard_catalog()',
            *registrar_calls,
            '    return catalog',
            'class _StageMethodRunner:',
            '    def __init__(self, spec, config, context):',
            '        self.spec, self.config, self.context = spec, dict(config), context',
            '    def process(self, ports):',
            '        if not isinstance(ports, dict) or set(ports) != set(self.spec.inputs):',
            '            raise ConfigurationError("Stage ports must exactly match the declared input contract")',
            '        for name, contract in self.spec.inputs.items():',
            '            contract.validate(ports[name], stage=self.context.stage_id, port=name)',
            '        result = self.spec.processor(ports, self.config, self.context)',
            '        if not isinstance(result, dict) or set(result) != set(self.spec.outputs):',
            '            raise ComponentError("Stage processor returned ports that differ from its output contract")',
            '        for name, contract in self.spec.outputs.items():',
            '            contract.validate(result[name], stage=self.context.stage_id, port=name)',
            '        return result',
            'def create_stage_processor(stage_method_id, *, logger=None, trace_id=None, user_id=None, stage_id=None, monitoring_enabled=False, rag=None, inputs=None, index_registry=None, owner_id=None, agent=None, cancel_event=None, **config):',
            '    """Create a trusted registered Stage/Method processor from this source export."""',
            '    if stage_method_id not in STAGE_METHOD_IDS:',
            '        raise ConfigurationError(f"Stage method not included in this export: {stage_method_id}")',
            '    stage_type, method_name = stage_method_id.split("/", 1)',
            '    catalog = export_stage_catalog()',
            '    spec = catalog.get((stage_type, method_name))',
            '    actual_stage_id = stage_id or stage_method_id',
            '    catalog.validate_config(spec, config, actual_stage_id)',
            '    execution_id = trace_id or _uuid.uuid4().hex',
            '    context = _SimpleNamespace(execution_id=execution_id, stage_id=actual_stage_id, rag=rag,',
            '        inputs=inputs or {}, index_registry=index_registry, owner_id=owner_id, agent=agent, cancel_event=cancel_event)',
            '    runner = _StageMethodRunner(spec, config, context)',
            '    return InstrumentedMethod(runner, logger=_select_logger(logger, monitoring_enabled),',
            '        stage_id=actual_stage_id, method_id=stage_method_id, trace_id=execution_id, user_id=user_id)',
        ])
    files["wiring.py"] = "\n".join(lines).encode("utf-8")
    METHOD_IDS_FORBIDDEN = set(requested)
    contracts = {}
    for method, spec, _, _ in selected:
        contracts[method] = {"stage": spec.stage_id, "method": method,
            "contract_version": spec.version, "input_contract": spec.input_contract,
            "output_contract": spec.output_contract,
            "config_parameters": sorted(spec.config_schema)}
    for method, spec in selected_stages:
        contracts[method] = {"stage": spec.stage_type, "method": spec.method,
            "contract_version": spec.version,
            "input_contract": {name: port.kind for name, port in spec.inputs.items()},
            "output_contract": {name: port.kind for name, port in spec.outputs.items()},
            "config_parameters": sorted(spec.config_schema)}
    if custom_sources:
        # No import/eval/exec of supplied code during export. Only approved files
        # under an explicitly specified source directory can enter the archive.
        if custom_root is None or not isinstance(custom_sources, dict):
            raise ConfigurationError("Custom sources require an explicit custom_root")
        root = Path(custom_root).resolve(strict=True)
        if not root.is_dir():
            raise ConfigurationError("custom_root must be a directory")
        files["customer_modules/__init__.py"] = b'"""User-provided custom processors."""\n'
        for method_id, item in sorted(custom_sources.items()):
            if not isinstance(method_id, str) or not method_id.isidentifier() or method_id in METHOD_IDS_FORBIDDEN or not isinstance(item, dict):
                raise ConfigurationError("Custom method IDs must be safe unique Python identifiers")
            if set(item) != {"file", "factory", "input_contract", "output_contract"}:
                raise ConfigurationError("Custom method requires file, factory and explicit input/output contracts")
            relative, factory = item["file"], item["factory"]
            if not isinstance(relative, str) or not relative.endswith('.py') or not isinstance(factory, str) or not factory.isidentifier():
                raise ConfigurationError("Invalid custom module path or factory")
            rawpath = Path(relative)
            if rawpath.is_absolute() or any(p in {'..', '.'} for p in rawpath.parts) or any(not part.replace('.py', '').isidentifier() for part in rawpath.parts):
                raise ConfigurationError("Unsafe custom module name")
            target_path = root / rawpath
            if target_path.is_symlink() or not target_path.is_file() or not target_path.resolve().is_relative_to(root):
                raise ConfigurationError("Custom module must be a regular file inside custom_root")
            content = target_path.read_bytes()
            if len(content) > 1_000_000:
                raise ConfigurationError("Custom processor source exceeds 1 MB")
            try:
                tree = ast.parse(content, filename=str(target_path))
            except (SyntaxError, ValueError) as exc:
                raise ConfigurationError("Invalid custom Python source") from exc
            if not any(isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == factory for node in tree.body):
                raise ConfigurationError(f"Factory {factory!r} not defined at module top level")
            for contract in ('input_contract', 'output_contract'):
                if not isinstance(item[contract], str) or not item[contract].strip():
                    raise ConfigurationError("Custom contracts must have stable identifiers")
            zip_path = 'customer_modules/' + rawpath.as_posix()
            files[zip_path] = content
            # Include statically imported sibling modules. Never execute them;
            # external packages still belong to the customer's environment.
            waiting = [(rawpath, tree)]
            inspected = set()
            while waiting:
                local_path, local_tree = waiting.pop()
                if local_path in inspected:
                    continue
                inspected.add(local_path)
                for node in ast.walk(local_tree):
                    if not isinstance(node, ast.ImportFrom) or node.level < 1:
                        continue
                    parents = list(local_path.parts[:-1])
                    for _ in range(node.level - 1):
                        if not parents:
                            raise ConfigurationError('Custom relative import escapes custom_root')
                        parents.pop()
                    if node.module:
                        parts = node.module.split('.')
                        if not all(part.isidentifier() for part in parts):
                            raise ConfigurationError('Unsafe relative module import')
                        imports = [Path(*parents, *parts).with_suffix('.py')]
                    else:
                        imports = [Path(*parents, name.name).with_suffix('.py')
                                   for name in node.names if name.name.isidentifier()]
                    for dependency in imports:
                        dep = root / dependency
                        if dep.is_symlink() or not dep.is_file() or not dep.resolve().is_relative_to(root):
                            raise ConfigurationError(f'Custom relative dependency missing or unsafe: {dependency}')
                        data = dep.read_bytes()
                        if len(data) > 1_000_000:
                            raise ConfigurationError('Custom dependency source exceeds 1 MB')
                        try:
                            tree2 = ast.parse(data, filename=str(dep))
                        except SyntaxError as exc:
                            raise ConfigurationError('Custom dependency source syntax error') from exc
                        files['customer_modules/' + dependency.as_posix()] = data
                        waiting.append((dependency,tree2))
                        for level in range(1, len(dependency.parts)):
                            init = 'customer_modules/' + '/'.join(dependency.parts[:level]) + '/__init__.py'
                            files.setdefault(init,b'"""Exported customer package."""\n')
            package_segments = rawpath.parts[:-1]
            for depth in range(1, len(package_segments) + 1):
                init_file = 'customer_modules/' + '/'.join(package_segments[:depth]) + '/__init__.py'
                if init_file not in files:
                    files[init_file] = b'"""Package of exported custom code."""\n'
            module = 'customer_modules.' + rawpath.with_suffix('').as_posix().replace('/', '.')
            lines.insert(4, f'from {module} import {factory} as _Custom_{method_id}')
            # Original wiring is regenerated below for builtins + custom.
            contracts[method_id] = {'stage': 'custom', 'method': method_id, 'contract_version': '1',
                'input_contract': item['input_contract'], 'output_contract': item['output_contract'], 'config_parameters': []}
        # Generate wiring after verified custom files have been assembled.
        added = []
        added.append('CUSTOM_FACTORIES = {')
        for method_id in sorted(custom_sources):
            added.append(f'    {method_id!r}: _Custom_{method_id},')
        added.extend(['}', 'METHOD_FACTORIES.update(CUSTOM_FACTORIES)',
                      'METHOD_TYPES.update({method_id: "custom" for method_id in CUSTOM_FACTORIES})'])
        added.append('_original_create_processor = create_processor')
        added.extend(['def create_processor(method_id, *, logger=None, trace_id=None, user_id=None, stage_id=None, monitoring_enabled=False, **config):',
                      '    if method_id in CUSTOM_FACTORIES:',
                      '        instance = CUSTOM_FACTORIES[method_id](**config)',
                      '        if not callable(getattr(instance, "process", None)):',
                      '            raise ConfigurationError("Custom processor must implement process(StageInput)")',
                      '        return InstrumentedMethod(instance, logger=_select_logger(logger, monitoring_enabled),',
                      '                                  stage_id=stage_id or method_id, method_id=method_id,',
                      '                                  trace_id=trace_id, user_id=user_id)',
                      '    return _original_create_processor(method_id, logger=logger, trace_id=trace_id,',
                      '                                      user_id=user_id, stage_id=stage_id,',
                      '                                      monitoring_enabled=monitoring_enabled, **config)'])
        lines.extend(added)
        files['wiring.py'] = '\n'.join(lines).encode('utf-8')
    from .stage_catalog import load_builtin_definitions
    # The project has ports for all stage categories; only selected algorithm
    # implementation source modules are copied into the exported package.
    available_ports = load_builtin_definitions()
    for _, spec in selected_stages:
        if not spec.built_in:
            available_ports[f"{spec.stage_type}/{spec.method}"] = _stage_definition(spec)
    files["schemas/available_stage_ports.json"] = (json.dumps(available_ports, sort_keys=True,
            ensure_ascii=False, indent=2) + "\n").encode()
    files["schemas/stage_contracts.json"] = (json.dumps({"schema_version": "1", "methods": contracts},
                                                    ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    stage_types = sorted({spec.stage_id for _, spec, _, _ in selected} | {spec.stage_type for _, spec in selected_stages})
    for stage_type in stage_types:
        schema_path = source_root / "rcag" / "stages" / stage_type / "schema.json"
        if schema_path.is_file():
            files[f"schemas/stages/{stage_type}.json"] = schema_path.read_bytes()
    files["schemas/monitoring_policy.json"] = (json.dumps({
        "schema_version": "1", "monitoring_enabled_by_default": False,
        "opt_in_parameter": "monitoring_enabled",
        "explicit_logger_also_enables_monitoring": True,
        "central_log": "rcag_execution.jsonl",
        "stage_log_pattern": "rcag_logs/stages/{stage_id}.jsonl",
        "algorithm_log_pattern": "rcag_logs/algorithms/{method_id}.jsonl",
        "content_policy": "approved structured metadata only; document and prompt bodies are not logged",
        "operational_limit": "local JSONL files only; cross-process aggregation, rotation and remote export require a deployment logging collector"
    }, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    # A source export is an editable Python project, not only a bag of importable files.
    # Optional integrations are declared as extras instead of silently pretending to
    # be bundled or available in the user's environment.
    from . import __version__ as _export_version
    registrar_note = ""
    if registrar_refs:
        registrar_note = (
            "\n## Opt-in stage extensions\n\n"
            "The selected stage methods below belong to opt-in stage families. Call\n"
            "`wiring.export_stage_catalog()` (used by `create_stage_processor`) to register them\n"
            "on top of the standard catalog; the built-in catalog itself is unchanged.\n\n"
            + "\n".join(f"- `{stage_type}` via `{module}:{function}`"
                        for stage_type, (module, function) in sorted(registrar_refs.items()))
            + "\n"
        )
    usage_note = (
        "`wiring.py` is the entry point for this archive. It exposes `METHOD_FACTORIES`,\n"
        "`METHOD_TYPES`, and the factory functions for the selected methods.\n\n"
    )
    if selected:
        usage_note += (
            "- Classic component methods: `wiring.create_method(method_id, **config)`.\n"
        )
    if selected_stages:
        usage_note += (
            "- Catalog stage methods: `wiring.create_stage_processor(stage_method_id, **config)`\n"
            "  validates the declared ports and config, then returns the processor.\n"
        )
    if custom_sources:
        usage_note += (
            "- Custom processors: `wiring.create_processor(method_id, **config)`.\n"
        )
    if not usage_note.endswith("\n\n"):
        usage_note += "\n"
    files["README.md"] = (f"""# RCAG Stage Source Export

Version: {_export_version}

This archive contains editable source for the selected trusted RCAG methods. It is a
source distribution, not a sandbox. Review the code before running it.

## Install

```bash
python -m venv .venv
# activate the environment, then:
python -m pip install --upgrade pip
python -m pip install .
```

Install optional features only when used, for example `python -m pip install '.[neural]'`,
`'.[rerank]'`, `'.[tokenizer]'`, `'.[faiss]'`, `'.[qdrant]'`, `'.[documents]'`, `'.[redis]'`,
`'.[yaml]'`, `'.[ocr]'`, or `'.[image]'`.
Provider API credentials and model endpoints remain external configuration and are not
embedded in this archive.

## Selected methods

{chr(10).join('- `' + method + '`' for method in requested + sorted(custom_sources or {}))}
{registrar_note}
## Usage

{usage_note}
## Contracts and monitoring

See `schemas/stage_contracts.json` and `schemas/available_stage_ports.json` for IO contracts.
Monitoring is disabled by default; opt in explicitly with `monitoring_enabled=True` or supply
a logger. Local JSONL logs are not a remote monitoring service.

## Verify and test

```bash
python -m pip install '.[test]'
python -m pytest -q
```

## License

This export is governed by `License.md` (LicenseRef-Proprietary). It is not a grant of
additional rights beyond that license.

Generated Python and third-party dependencies must be reviewed and trusted before execution.
""").encode("utf-8")
    files["pyproject.toml"] = f'''[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "rcag-stage-source-export"
version = "{_export_version}"
description = "Editable RCAG source export for selected trusted stage methods"
readme = "README.md"
requires-python = ">=3.10"
license = {{ text = "LicenseRef-Proprietary" }}
dependencies = []

[project.optional-dependencies]
neural = ["sentence-transformers>=2.7"]
rerank = ["sentence-transformers>=2.7"]
tokenizer = ["tiktoken>=0.7"]
faiss = ["faiss-cpu>=1.8"]
qdrant = ["qdrant-client>=1.10"]
documents = ["pypdf>=4.2", "python-docx>=1.1", "beautifulsoup4>=4.12"]
redis = ["redis>=5.0"]
yaml = ["PyYAML>=6.0"]
ocr = ["pytesseract>=0.3.10", "Pillow>=10.0"]
image = ["sentence-transformers>=2.7", "Pillow>=10.0"]
test = ["pytest>=8"]

[tool.setuptools.packages.find]
include = ["rcag*"]

[tool.setuptools.package-data]
rcag = ["contracts/*.json", "stages/*/schema.json"]

[tool.setuptools]
py-modules = ["wiring"]
'''.encode("utf-8")
    files["requirements.txt"] = b"# Base source project has no mandatory third-party runtime dependencies.\n# Install the editable project with: python -m pip install .\n# Optional dependency groups are declared in pyproject.toml.\n"
    files["requirements-optional.txt"] = b"# Install only the groups required by selected methods.\n# pip install '.[neural]' '.[rerank]' '.[tokenizer]' '.[faiss]' '.[qdrant]' '.[documents]' '.[redis]' '.[yaml]' '.[ocr]' '.[image]'\n"
    license_path = source_root / "License.md"
    if not license_path.is_file():
        raise ConfigurationError("An intact RCAG source tree requires License.md for export")
    files["License.md"] = license_path.read_bytes()
    from .deploy_assets import deployment_assets, deployment_readme_section
    files["README.md"] = files["README.md"].decode("utf-8").replace(
        "## License\n", deployment_readme_section("source") + "\n## License\n", 1
    ).encode("utf-8")
    files.update(deployment_assets("source", _export_version))
    test_sources = ['''from wiring import METHOD_FACTORIES, METHOD_TYPES

def test_wiring_exposes_selected_method_factories():
    assert set(METHOD_FACTORIES) == set(METHOD_TYPES)
    assert all(callable(factory) for factory in METHOD_FACTORIES.values())
''']
    if selected_stages:
        test_sources.append('''from wiring import STAGE_METHOD_IDS, export_stage_catalog

def test_selected_methods_have_valid_declared_io():
    catalog = export_stage_catalog()
    assert STAGE_METHOD_IDS
    for method_id in STAGE_METHOD_IDS:
        stage_type, method = method_id.split("/", 1)
        spec = catalog.get((stage_type, method))
        assert callable(spec.processor)
        assert spec.outputs
        assert all(contract.kind for contract in spec.inputs.values())
        assert all(contract.kind for contract in spec.outputs.values())
''')
    files["tests/test_export_contracts.py"] = ("\n".join(test_sources)).encode("utf-8")
    files = {name: payload for name, payload in files.items() if not _is_proprietary_export_path(name)}
    files["export_manifest.json"] = (json.dumps({
        "schema_version": "1", "package_version": _export_version,
        "selected_methods": requested + sorted(custom_sources or {}),
        "stage_methods": sorted(method for method, _ in selected_stages),
        "stage_registrars": {stage_type: f"{module}:{function}"
                             for stage_type, (module, function) in sorted(registrar_refs.items())},
        "classic_methods": sorted(method for method, _, _, _ in selected),
        "monitoring_enabled_by_default": False,
        "files": {name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(files.items())}
    }, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    target = Path(output_zip)
    if target.suffix.lower() != ".zip":
        raise ConfigurationError("Source export must have a .zip filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for filename, payload in sorted(files.items()):
            archive.writestr(filename, payload)
    # Verify content hashes by re-reading the actual deliverable.
    with ZipFile(target) as archive:
        assert set(archive.namelist()) == set(files)
        for filename, payload in files.items():
            if hashlib.sha256(archive.read(filename)).digest() != hashlib.sha256(payload).digest():
                raise ConfigurationError(f"Export ZIP checksum mismatch: {filename}")
    return {"zip": str(target), "method_ids": requested + sorted(custom_sources or {}), "python_files": sum(f.endswith(".py") for f in files),
            "files": sorted(files)}
