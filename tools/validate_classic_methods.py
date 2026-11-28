from __future__ import annotations
import argparse, json, tempfile, os, sys, types, traceback, zipfile, importlib.util, importlib.machinery
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(description='Run classic ordered-pipeline smoke checks for every registered RCAG Stage/Method.')
parser.add_argument('--output', default='RCAG_CLASSIC_METHOD_RESULTS.json')
args = parser.parse_args()
OUTPUT_PATH = Path(args.output).resolve()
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

# Compile-time dependency discovery is stubbed only for deterministic wiring tests.
# Real optional-library behavior is reported separately from these fixture tests.
_real_find_spec = importlib.util.find_spec
def _fixture_find_spec(name, *args, **kwargs):
    if name in {"sentence_transformers", "tiktoken"}:
        return types.SimpleNamespace(name=name, loader=None, origin="fixture-only")
    return _real_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _fixture_find_spec
_fake_tiktoken = types.ModuleType("tiktoken")
class _FakeEncoding:
    def encode(self, text): return list(str(text))
_fake_tiktoken.get_encoding = lambda name: _FakeEncoding()
sys.modules["tiktoken"] = _fake_tiktoken

catalog=standard_catalog()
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

real_optional_find_spec = _real_find_spec
rows=[]
for spec in catalog.methods():
    method_id=f"{spec.stage_type}/{spec.method}"
    cfg=config_for(spec)
    reg=IndexRegistry()
    rag=FakeRag()
    handle=reg.register(owner="fixture-owner",backend="sqlite",generation="fixture-generation",accessor=rag)
    runtime_inputs={
        "question":"What did Ada create?",
        "payload":{"fixture":True},
        "handle":handle,
    }
    for name, contract in spec.inputs.items():
        runtime_inputs[f"stage.{name}"]=value_for(contract.kind,name,cfg,reg)
    # Input-source methods consume a named runtime value rather than declared ports.
    if spec.stage_type == "input":
        key=cfg.get("key","payload")
        if spec.method in ("external","query"):
            runtime_inputs[key]="What did Ada create?"
        elif spec.method == "index-handle":
            runtime_inputs[key]=handle
        elif spec.method == "json":
            runtime_inputs[key]={"fixture":True}
        else:
            output_kind=next(iter(spec.outputs.values())).kind
            runtime_inputs[key]=value_for(output_kind,"value",cfg,reg)
    real_missing = spec.optional_dependency and importlib.machinery.PathFinder.find_spec(spec.optional_dependency) is None
    try:
        from rcag.classic_methods import ClassicMethodPipeline
        pipeline=ClassicMethodPipeline(
            [{"id":"stage","type":spec.stage_type,"method":spec.method,"config":cfg}],
            outputs={"result":f"stage.{next(iter(spec.outputs))}"},
            name=f"classic_{spec.stage_type.replace('_','')}_{spec.method.replace('-','_')}",
        )
        result=pipeline.run(
            runtime_inputs, rag=rag, agent=FakeAgent(),
            index_registry=reg, user_id="fixture-owner",
        )
        if result.status != "succeeded":
            raise AssertionError(f"runtime status={result.status}; errors={result.diagnostics.get('errors')}")
        if "result" not in result.outputs:
            raise AssertionError("requested output was not materialized")
        status="PASS_FIXTURED_OPTIONAL" if real_missing else "PASS"
        detail="classic API executed; IO contracts and output materialization validated"
        if real_missing:
            detail += f"; optional dependency {spec.optional_dependency} simulated at adapter boundary"
        rows.append({"method":method_id,"status":status,"detail":detail,
                     "real_optional_dependency":"BLOCKED" if real_missing else "AVAILABLE_OR_NOT_REQUIRED"})
    except Exception as exc:
        rows.append({"method":method_id,"status":"FAIL","detail":f"{type(exc).__name__}: {exc}",
                     "real_optional_dependency":"BLOCKED" if real_missing else "AVAILABLE_OR_NOT_REQUIRED"})
    finally:
        reg.close()

registry_module.registry.create=real_create
importlib.util.find_spec = _real_find_spec
tmp.cleanup()
out=OUTPUT_PATH
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
for r in rows: print(f"{r['status']:>24} {r['method']}: {r['detail']}")
print("\\nSUMMARY", {s:sum(1 for r in rows if r["status"]==s) for s in sorted(set(r["status"] for r in rows))})
print("REPORT",out)
