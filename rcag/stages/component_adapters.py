"""Adapters from the legacy component registry to the Stage IO contract."""
from __future__ import annotations
from rcag.core import ComponentError

def make_component_adapter(component_id, component_type, input_port, output_port):
    def execute(ports, config, ctx):
        from rcag.registry import registry
        from rcag.stage_adapters import ContractProcessor
        from rcag.contracts.stage_io import StageContext, StageInput
        implementation = registry.create(component_id, component_type, **config)
        processor = ContractProcessor(component_type, implementation)
        input_value = ports[input_port]
        # Query transformers consume QueryInput contracts while their focused
        # implementation transforms only the query string. Preserve top_k and
        # metadata filters at this adapter boundary.
        if component_type == "query_transformer":
            from dataclasses import replace
            from rcag.contracts.stage_io import QueryInput
            if not isinstance(input_value, QueryInput):
                raise ComponentError(f"Stage '{ctx.stage_id}' query transformer expected QueryInput")
            transformed = implementation.transform(input_value.query)
            return {output_port: replace(input_value, query=transformed)}
        request = StageInput(input_value, StageContext('graph', ctx.execution_id, ctx.stage_id, config))
        output = processor.process(request)
        return {output_port: output.value}
    return execute
