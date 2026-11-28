from __future__ import annotations
import argparse, json, tempfile, os, sys, types, traceback, zipfile
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(description='Run direct or exported Source ZIP Stage/Method smoke checks.')
parser.add_argument('--mode', choices=['direct', 'exported'], default='direct')
parser.add_argument('--source-zip', help='Source ZIP to extract when --mode exported is selected')
parser.add_argument('--output', default='RCAG_METHOD_SMOKE_RESULTS.json')
args = parser.parse_args()
OUTPUT_PATH = Path(args.output).resolve()
MODE = args.mode
_export_tmp = None
if MODE == 'exported' and args.source_zip:
    _export_tmp = tempfile.TemporaryDirectory(prefix='rcag-exported-stage-source-')
    with zipfile.ZipFile(args.source_zip) as _archive:
        _archive.extractall(_export_tmp.name)
    ROOT = Path(_export_tmp.name)
else:
    ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from rcag.stage_catalog import standard_catalog
from rcag.core import Document, Chunk, RetrievedChunk, ComponentError, ConfigurationError
from rcag.contracts.stage_io import DocumentBatch, ChunkBatch, VectorBatch, QueryInput, RetrievalBatch, GenerationInput, GenerationOutput
from rcag.index_handles import IndexRegistry
from rcag.stages.agent.runtime import AgentResult
from rcag.knowledge_graph import KnowledgeGraph
from rcag.stages.builtin_processors import BUILTIN_PROCESSORS

EVIDENCE = [
    RetrievedChunk('c1','d1','Ada created the Analytical Engine. Paris is the capital of France.',0.95,'source-a.md', {'source':'source-a.md'}),
    RetrievedChunk('c2','d1','Vector retrieval ranks relevant chunks for a query.',0.75,'source-b.md', {'source':'source-b.md'}),
]
TEXT = 'Ada created the Analytical Engine. Paris is the capital of France. Vector retrieval ranks relevant chunks for a query.\n\nAda | created | Analytical Engine\n\nAdditional source details about systems and retrieval.'
DOCS = DocumentBatch((Document('d1', TEXT, 'source-a.md', {'tenant':'test','language':'en'}),))
CHUNKS = ChunkBatch((
    Chunk('c1','d1','Ada created the Analytical Engine.',0,34,{'source':'source-a.md','tenant':'test'}),
    Chunk('c2','d1','Paris is the capital of France.',35,66,{'source':'source-a.md','tenant':'test'}),
))
GRAPH = KnowledgeGraph()
a = GRAPH.add_node('Ada'); b = GRAPH.add_node('Analytical Engine'); GRAPH.add_edge(a.node_id,b.node_id,'created',provenance=['d1'])
GRAPH_JSON = GRAPH.to_dict()
GRAPH_JSON['extraction'] = {'method':'fixture','accepted_triples':1,'edges_are_verified_facts':False}

class FakeEmbedder:
    model_name = 'fixture-embedder'
    def fit(self, texts): self.texts=list(texts)
    def embed_batch(self, texts):
        out=[]
        for text in texts:
            t=str(text).casefold()
            out.append([float(any(w in t for w in ('ada','analytical','engine'))), float(any(w in t for w in ('paris','france','capital'))), float(any(w in t for w in ('vector','retrieval','query'))), 0.1])
        return out
class FakeGenerator:
    model='fixture-generator'
    def generate_prompt(self, prompt):
        p=prompt.casefold()
        if 'triples' in p and ('extract' in p or 'return only a json' in p):
            return json.dumps({'triples':[{'subject':'Ada','predicate':'created','object':'Analytical Engine'}], 'queries':['what did ada create?','analytical engine']})
        if 'queries' in p and ('decompos' in p or 'sub-question' in p or 'query' in p):
            return json.dumps({'queries':['what did Ada create?','Analytical Engine']})
        if 'json' in p or 'object' in p:
            return json.dumps({'answer':'The evidence says Ada created the Analytical Engine.'})
        if 'summarize' in p:
            return 'Ada created the Analytical Engine. Paris is the capital of France.'
        return json.dumps({'answer':'Ada created the Analytical Engine.'})
    def generate(self, query, context): return 'Ada created the Analytical Engine.'
    async def agenerate(self, query, context): return self.generate(query, context)
class FakeSparse:
    def search(self, query, top_k=10, metadata_filter=None): return EVIDENCE[:top_k]
class FakeContextAssembler:
    def assemble(self, evidence):
        items=list(evidence)
        return ('\n'.join(x.text for x in items), items)
class FakeRag:
    def __init__(self):
        self.embedder=FakeEmbedder(); self.generator=FakeGenerator(); self.sparse_index=FakeSparse(); self.context_assembler=FakeContextAssembler()
        self.config=SimpleNamespace(vector_store_id='sqlite', metadata_filter=None)
        self._active_generation='fixture-generation'
    def retrieve(self, query): return EVIDENCE
    def index(self, path): self._active_generation='fixture-generation'
class FakeAgent:
    def run(self, task, cancel_event=None): return AgentResult('succeeded','done',[],0,0.001)

# Use a real temporary corpus directory for ingestion/indexing paths.
tmp = tempfile.TemporaryDirectory(prefix='rcag-method-validation-')
root = Path(tmp.name); corpus=root/'corpus'; corpus.mkdir(); (corpus/'source.md').write_text(TEXT, encoding='utf-8')

# Registry adapter fakes let us validate control flow without making external network/model claims.
import importlib
registry_module = importlib.import_module("rcag.registry")
real_create = registry_module.registry.create

def patched_create(component_id, component_type, **config):
    if component_id in ('openai-compatible-embeddings','sentence-transformers') and component_type=='embedder': return FakeEmbedder()
    if component_id=='openai-compatible' and component_type=='generator': return FakeGenerator()
    if component_id=='cross-encoder' and component_type=='reranker':
        class FakeReranker:
            def rerank(self, query, items): return items
            def score(self, query, texts): return [0.5 for _ in texts]
        return FakeReranker()
    return real_create(component_id, component_type, **config)
registry_module.registry.create = patched_create

catalog=standard_catalog()
if MODE == 'exported':
    from wiring import create_stage_processor
rows=[]

def config_for(spec):
    out={}
    for key, typ in spec.config_schema.items():
        if key in ('value',): val='fixture value'
        elif key in ('key',): val='question' if (spec.stage_type=='input' and spec.method in ('external','query')) else ('handle' if (spec.stage_type=='input' and spec.method=='index-handle') else 'payload')
        elif key in ('path',): val=str(root/'index.sqlite3') if (spec.stage_type=='indexing' and spec.method=='vector-batch') else str(corpus)
        elif key in ('embedding_method',): val='feature-hashing'
        elif key in ('base_url',): val='http://127.0.0.1:12345/v1'
        elif key in ('model','model_name'): val='fixture-model'
        elif key in ('api_key_env',): val='RCAG_TEST_API_KEY'
        elif key in ('device',): val='cpu'
        elif key in ('unicode_form',): val='NFKC'
        elif key in ('replacement',): val='[REDACTED]'
        elif key in ('separator',): val='\n'
        elif key in ('prefix',): val='P: '
        elif key in ('rules',): val='rcag=framework,system'
        elif key in ('direction',): val='both'
        elif key in ('tokenizer_encoding',): val='cl100k_base'
        elif key in ('on_conflict',): val='right'
        elif key in ('message',): val='Insufficient evidence.'
        elif key in ('template',): val='Question: {query}\nContext: {context}'
        elif key in ('max_tokens',): val=64
        elif key in ('dimensions',): val=16
        elif key in ('max_features',): val=64
        elif key in ('chunk_size',): val=100
        elif key in ('parent_chunk_size',): val=160
        elif key in ('child_chunk_size',): val=80
        elif key in ('overlap',): val=0
        elif key in ('overlap_sentences',): val=0
        elif key in ('max_chars','max_document_chars','max_prefix_chars','max_hypothetical_chars'): val=1000
        elif key in ('summary_max_chars',): val=120
        elif key in ('max_cluster_size',): val=2
        elif key in ('max_depth',): val=2
        elif key in ('max_branching',): val=5
        elif key in ('max_paths',): val=5
        elif key in ('max_documents',): val=5
        elif key in ('max_triples',): val=10
        elif key in ('max_queries',): val=3
        elif key in ('max_query_chars',): val=200
        elif key in ('max_expansions_per_term',): val=2
        elif key in ('max_terms',): val=5
        elif key in ('top_k',): val=3
        elif key in ('rrf_k',): val=60
        elif key in ('batch_size',): val=2
        elif key in ('k',): val=3
        elif key in ('max_file_bytes',): val=100000
        elif key in ('timeout',): val=1.0
        elif key in ('temperature',): val=0.0
        elif key in ('min_similarity','min_overlap','min_score'): val=0.1
        elif key in ('query_weight','relevance_weight'): val=0.5
        elif key in ('require_abstractive','include_original','mask_emails','mask_phones','remove_boilerplate'): val=False
        elif typ is bool: val=False
        elif typ is str: val='fixture'
        elif typ is int: val=2
        elif typ is float or (isinstance(typ, tuple) and float in typ): val=0.5
        else: val='fixture'
        out[key]=val
    return out

def value_for(kind, port_name, config, registry):
    if kind=='Text':
        if port_name=='path': return str(corpus)
        return 'What did Ada create?'
    if kind=='DocumentBatch': return DOCS
    if kind=='ChunkBatch': return CHUNKS
    if kind=='VectorBatch': return VectorBatch(('c1','c2'),(tuple([1.0]+[0.0]*15),tuple([0.0,1.0]+[0.0]*14)),({'source':'source-a.md','text':CHUNKS.chunks[0].text,'doc_id':'d1'},{'source':'source-a.md','text':CHUNKS.chunks[1].text,'doc_id':'d1'}))
    if kind=='Evidence': return list(EVIDENCE)
    if kind=='Context': return {'text':'Ada created the Analytical Engine. Paris is the capital of France.','evidence':list(EVIDENCE)}
    if kind=='AgentResult': return AgentResult('succeeded','done',[],0,0.001)
    if kind=='JsonObject':
        if port_name=='queries': return {'queries':['What did Ada create?','Analytical Engine']}
        if port_name=='graph': return GRAPH_JSON
        if port_name=='result': return {'retrieved_ids':['c1','c2'],'relevant_ids':['c1']}
        if port_name=='assessment': return {'status':'unverified','has_citations':False}
        if port_name in ('left','right'): return {'key':port_name,'fixture':True}
        if port_name=='value': return {'fixture':True}
        return {'fixture':True}
    if kind=='QueryInput': return QueryInput('What did Ada create?', top_k=3, metadata_filter={'tenant':'test'})
    if kind=='RetrievalBatch': return RetrievalBatch('What did Ada create?', tuple(EVIDENCE))
    if kind=='GenerationInput': return GenerationInput('What did Ada create?','Ada created the Analytical Engine.',({'chunk_id':'c1','source':'source-a.md'},))
    if kind=='GenerationOutput': return GenerationOutput('Ada created the Analytical Engine.', {'total_tokens':5})
    if kind=='IndexHandle': return registry.register(owner='fixture-owner',backend='sqlite',generation='fixture-generation',accessor=FakeRag())
    if kind=='Any': return 'fixture'
    raise RuntimeError(f'no fixture for {kind} {port_name}')

def assert_fixture_output_sanity(kind, value, method_id, port_name):
    """Reject empty/structurally vacuous outputs for this known-positive fixture."""
    where = f"{method_id}.{port_name}"
    if kind == 'Text':
        assert isinstance(value, str) and value.strip(), f"{where}: expected non-empty text"
    elif kind == 'DocumentBatch':
        items = getattr(value, 'documents', value)
        assert len(items) > 0, f"{where}: expected at least one document"
    elif kind == 'ChunkBatch':
        items = getattr(value, 'chunks', value)
        assert len(items) > 0, f"{where}: expected at least one chunk"
    elif kind == 'VectorBatch':
        ids = getattr(value, 'ids', ())
        vectors = getattr(value, 'vectors', ())
        assert len(ids) > 0 and len(vectors) == len(ids), f"{where}: expected aligned non-empty ids/vectors"
        assert all(len(v) > 0 for v in vectors), f"{where}: empty embedding vector"
    elif kind == 'Evidence':
        assert len(value) > 0, f"{where}: expected evidence for the known-positive fixture"
    elif kind == 'Context':
        if isinstance(value, dict):
            text_value = value.get('text', value.get('context', ''))
        else:
            text_value = getattr(value, 'text', value)
        assert isinstance(text_value, str) and text_value.strip(), f"{where}: expected non-empty context text"
    elif kind == 'QueryInput':
        query_value = getattr(value, 'query', '')
        assert isinstance(query_value, str) and query_value.strip(), f"{where}: expected non-empty normalized query"
    elif kind == 'RetrievalBatch':
        items = getattr(value, 'chunks', getattr(value, 'items', getattr(value, 'evidence', ())))
        assert len(items) > 0, f"{where}: expected at least one retrieval item"
    elif kind == 'GenerationInput':
        assert str(getattr(value, 'query', '')).strip(), f"{where}: empty generation query"
        assert str(getattr(value, 'context', '')).strip(), f"{where}: empty generation context"
    elif kind == 'GenerationOutput':
        answer = getattr(value, 'text', getattr(value, 'answer', ''))
        assert isinstance(answer, str) and answer.strip(), f"{where}: expected non-empty generated answer"
    elif kind == 'IndexHandle':
        assert value is not None, f"{where}: missing index handle"
    elif kind == 'JsonObject':
        assert isinstance(value, dict) and bool(value), f"{where}: expected non-empty JSON object for known-positive fixture"
    elif kind == 'AgentResult':
        assert getattr(value, 'status', None) == 'succeeded', f"{where}: agent fixture did not succeed"

for spec in catalog.methods():
    method_id=f'{spec.stage_type}/{spec.method}'
    cfg=config_for(spec)
    reg=IndexRegistry()
    rag=FakeRag()
    # Make per-method index handle resolve to the fake RAG object.
    inputs={}
    for name, contract in spec.inputs.items():
        inputs[name]=value_for(contract.kind, name, cfg, reg)
    ctx=SimpleNamespace(execution_id='validation-run',stage_id=method_id,rag=rag,inputs={'question':'What did Ada create?','payload':{'fixture':True},'handle':value_for('IndexHandle','handle',cfg,reg)},index_registry=reg,owner_id='fixture-owner',agent=FakeAgent(),cancel_event=None)
    if spec.stage_type == 'input' and spec.method.startswith('typed-'):
        output_kind = next(iter(spec.outputs.values())).kind
        ctx.inputs['payload'] = value_for(output_kind, 'value', cfg, reg)
    # Methods whose dependency cannot be exercised without the actual optional library are environment-blocked.
    missing = None
    if spec.optional_dependency:
        import importlib.util
        if importlib.util.find_spec(spec.optional_dependency) is None:
            missing=spec.optional_dependency
    if missing:
        # still ensure processor is registered and callable, but do not claim runtime passed
        rows.append({'method':method_id,'status':'BLOCKED_OPTIONAL_DEP','detail':missing})
        reg.close()
        continue
    try:
        catalog.validate_config(spec,cfg,method_id)
        if MODE == 'exported':
            runner=create_stage_processor(method_id, rag=rag, inputs=ctx.inputs, index_registry=reg, owner_id='fixture-owner', agent=FakeAgent(), stage_id=method_id, trace_id='validation-run', **cfg)
            result=runner.process(inputs)
        else:
            result=spec.processor(inputs,cfg,ctx)
        if not isinstance(result,dict) or set(result)!=set(spec.outputs):
            raise AssertionError(f'wrong output ports: {list(result) if isinstance(result,dict) else type(result).__name__}; expected {list(spec.outputs)}')
        for name, contract in spec.outputs.items():
            contract.validate(result[name],stage=method_id,port=name)
            assert_fixture_output_sanity(contract.kind, result[name], method_id, name)
        rows.append({'method':method_id,'status':'PASS','detail':'processor executed; output ports/contracts and fixture sanity assertions validated'})
    except Exception as exc:
        rows.append({'method':method_id,'status':'FAIL','detail':f'{type(exc).__name__}: {exc}'})
    finally:
        reg.close()

registry_module.registry.create=real_create
tmp.cleanup()
out=OUTPUT_PATH; out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
for r in rows: print(f"{r['status']:>22} {r['method']}: {r['detail']}")
print('\nSUMMARY', {s:sum(1 for r in rows if r['status']==s) for s in sorted(set(r['status'] for r in rows))})
print('REPORT',out)
