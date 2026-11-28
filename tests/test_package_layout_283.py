"""The reorganized package is the implementation source; old imports remain aliases."""
from rcag.chunking import RecursiveChunker as LegacyChunker
from rcag.embedding import TfidfEmbedder as LegacyEmbedder
from rcag.generation import OpenAICompatibleGenerator as LegacyGenerator
from rcag.retrieval import ContextAssembler as LegacyAssembler
from rcag.stages.chunking import RecursiveChunker
from rcag.stages.embedding import TfidfEmbedder
from rcag.stages.generation import OpenAICompatibleGenerator
from rcag.stages.retrieval import ContextAssembler


def test_legacy_module_paths_are_compatible_aliases():
    assert LegacyChunker is RecursiveChunker
    assert LegacyEmbedder is TfidfEmbedder
    assert LegacyGenerator is OpenAICompatibleGenerator
    assert LegacyAssembler is ContextAssembler


def test_new_stage_packages_have_expected_domain_layout():
    import rcag.stages.chunking.recursive as chunking
    import rcag.stages.embedding.models as embedding
    import rcag.stages.ingestion.local_files as ingestion
    import rcag.stages.retrieval.strategies as retrieval
    import rcag.stages.generation.providers as generation
    assert chunking.__name__ == 'rcag.stages.chunking.recursive'
    assert embedding.__name__ == 'rcag.stages.embedding.models'
    assert ingestion.__name__ == 'rcag.stages.ingestion.local_files'
    assert retrieval.__name__ == 'rcag.stages.retrieval.strategies'
    assert generation.__name__ == 'rcag.stages.generation.providers'
