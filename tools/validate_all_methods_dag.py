from __future__ import annotations
import argparse, json, os, sys, tempfile, importlib, importlib.util, types
from pathlib import Path
parser = argparse.ArgumentParser(description='Run deterministic DAG artifact smoke tests for every registered RCAG Stage/Method.')
parser.add_argument('--output', default='RCAG_DAG_METHOD_RESULTS.json')
args = parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); os.chdir(ROOT)
from rcag.stage_catalog import standard_catalog
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.compiler.dag_artifact import build_graph_artifact
from rcag.runtime.pipeline_runner import PipelineRunner
from rcag.core import RetrievedChunk, Document, Chunk
from rcag.contracts.stage_io import DocumentBatch, ChunkBatch, VectorBatch, QueryInput, RetrievalBatch, GenerationInput, GenerationOutput
from rcag.index_handles import IndexRegistry
from rcag.knowledge_graph import KnowledgeGraph
from rcag.stages.agent.runtime import AgentResult

EVIDENCE=[RetrievedChunk('c1','d1','Ada created the Analytical Engine. Paris is the capital of France.',.95,'source-a.md',{'source':'source-a.md'}), RetrievedChunk('c2','d1','Vector retrieval ranks relevant chunks for a query.',.75,'source-b.md',{'source':'source-b.md'})]
TEXT='Ada created the Analytical Engine. Paris is the capital of France. Vector retrieval ranks relevant chunks for a query.\n\nAda | created | Analytical Engine\n\nAdditional source details about systems and retrieval.'
class FakeEmbedder:
 model_name='fixture-embedder'
 def fit(self,texts): self.texts=list(texts); return self
 def embed_batch(self,texts): return [[float('ada' in str(t).casefold()),float('paris' in str(t).casefold()),float('retrieval' in str(t).casefold()),0.1] for t in texts]
class FakeGenerator:
 model='fixture-generator'
 def generate_prompt(self,prompt):
  p=prompt.casefold()
  if 'triples' in p: return json.dumps({'triples':[{'subject':'Ada','predicate':'created','object':'Analytical Engine'}],'queries':['What did Ada create?']})
  if 'queries' in p: return json.dumps({'queries':['What did Ada create?','Analytical Engine']})
  if 'summarize' in p: return 'Ada created the Analytical Engine. Paris is the capital of France.'
  return json.dumps({'answer':'Ada created the Analytical Engine.'})
 def generate(self,q,c): return 'ANSWER: '+c
class FakeSparse:
 def search(self,query,top_k=10,metadata_filter=None): return EVIDENCE[:top_k]
class Assembler:
 def assemble(self,items):
  xs=list(items); return ('\n'.join(x.text for x in xs),xs)
class FakeRag:
 def __init__(self): self.embedder=FakeEmbedder(); self.generator=FakeGenerator(); self.sparse_index=FakeSparse(); self.context_assembler=Assembler(); self.config=types.SimpleNamespace(vector_store_id='sqlite',metadata_filter=None); self._active_generation='g1'
 def retrieve(self,q): return EVIDENCE
 def index(self,path): self._active_generation='g1'
class FakeAgent:
 def run(self,task,cancel_event=None): return AgentResult('succeeded','done',[],0,0.001)

# Deterministic fakes keep the validation about contract wiring, not model quality.
regmod=importlib.import_module('rcag.registry'); real_create=regmod.registry.create
def patched_create(component_id,component_type,**config):
 if component_type=='embedder' and component_id in ('openai-compatible-embeddings','sentence-transformers','tfidf'): return FakeEmbedder()
 if component_type=='generator' and component_id=='openai-compatible': return FakeGenerator()
 if component_type=='reranker' and component_id=='cross-encoder':
  class R:
   def rerank(self,q,items,top_k=None): return list(items)[:top_k] if top_k else list(items)
  return R()
 return real_create(component_id,component_type,**config)
regmod.registry.create=patched_create

# Satisfy compile-time optional dependency checks, but do not claim real library tests.
orig_find_spec=importlib.util.find_spec
def fake_find_spec(name, *args, **kwargs):
 if name in {'sentence_transformers','tiktoken'}: return types.SimpleNamespace(name=name,loader=None,origin='test-fake')
 return orig_find_spec(name,*args,**kwargs)
importlib.util.find_spec=fake_find_spec
fake_tiktoken=types.ModuleType('tiktoken')
class _Encoding:
 def encode(self,text): return list(str(text))
fake_tiktoken.get_encoding=lambda name:_Encoding()
sys.modules['tiktoken']=fake_tiktoken

cat=standard_catalog()
def cfg_for(s, root):
 out={}
 for k,t in s.config_schema.items():
  if k=='value': v='fixture value'
  elif k=='key': v='question' if (s.stage_type=='input' and s.method in ('external','query')) else ('handle' if (s.stage_type=='input' and s.method=='index-handle') else 'payload')
  elif k=='path': v=str(root/'index.sqlite3') if s.stage_type=='indexing' and s.method=='vector-batch' else str(root/'corpus')
  elif k=='embedding_method': v='feature-hashing'
  elif k=='base_url': v='http://127.0.0.1:12345/v1'
  elif k in ('model','model_name'): v='fixture-model'
  elif k=='api_key_env': v='RCAG_TEST_KEY'
  elif k=='device': v='cpu'
  elif k=='unicode_form': v='NFKC'
  elif k=='replacement': v='[REDACTED]'
  elif k=='separator': v='\n'
  elif k=='prefix': v='P: '
  elif k=='rules': v='rcag=framework,system'
  elif k=='direction': v='both'
  elif k=='tokenizer_encoding': v='cl100k_base'
  elif k=='on_conflict': v='right'
  elif k=='message': v='Insufficient evidence.'
  elif k=='template': v='Question: {query}\nContext: {context}'
  elif k=='max_tokens': v=64
  elif k=='dimensions': v=64
  elif k=='max_features': v=64
  elif k=='chunk_size': v=100
  elif k=='parent_chunk_size': v=160
  elif k=='child_chunk_size': v=80
  elif k=='overlap': v=0
  elif k=='overlap_sentences': v=0
  elif k in ('max_chars','max_document_chars','max_prefix_chars','max_hypothetical_chars'): v=1000
  elif k=='summary_max_chars': v=120
  elif k=='max_cluster_size': v=2
  elif k=='max_depth': v=2
  elif k=='max_branching': v=5
  elif k=='max_paths': v=5
  elif k=='max_documents': v=5
  elif k=='max_chunks': v=5
  elif k=='max_triples': v=10
  elif k=='max_queries': v=3
  elif k=='max_query_chars': v=200
  elif k=='max_expansions_per_term': v=2
  elif k=='max_terms': v=5
  elif k=='top_k': v=3
  elif k=='rrf_k': v=60
  elif k=='batch_size': v=2
  elif k=='k': v=3
  elif k=='max_file_bytes': v=100000
  elif k=='timeout': v=1.0
  elif k=='temperature': v=0.0
  elif k in ('min_similarity','min_overlap','min_score'): v=0.0
  elif k in ('query_weight','relevance_weight'): v=0.5
  elif t is bool: v=False
  elif t is str: v='fixture'
  elif t is int: v=2
  elif t is float or (isinstance(t,tuple) and float in t): v=0.5
  else: v='fixture'
  out[k]=v
 return out

graph=KnowledgeGraph(); n1=graph.add_node('Ada'); n2=graph.add_node('Analytical Engine'); graph.add_edge(n1.node_id,n2.node_id,'created',provenance=['d1']); graph_payload=graph.to_dict()
def json_fixture(port):
 if port=='graph': return graph_payload
 if port=='queries': return {'queries':['What did Ada create?','Analytical Engine']}
 if port=='result': return {'retrieved_ids':['c1','c2'],'relevant_ids':['c1']}
 if port=='assessment': return {'status':'unverified','has_citations':False}
 return {'fixture':True}

def typed_input_fixture(kind):
 if kind == 'Text': return 'What did Ada create?'
 if kind == 'JsonObject': return {'fixture': True}
 if kind == 'Evidence': return EVIDENCE
 if kind == 'Context': return {'text': TEXT, 'evidence': EVIDENCE}
 if kind == 'AgentResult': return AgentResult('succeeded','done',[],0,0.001)
 if kind == 'DocumentBatch': return DocumentBatch((Document('d1', TEXT, 'source-a.md', {'tenant':'test'}),))
 if kind == 'ChunkBatch': return ChunkBatch((Chunk('c1','d1','Ada created the Analytical Engine.',0,34,{'source':'source-a.md'}),))
 if kind == 'VectorBatch': return VectorBatch(('c1',), ((1.0,0.0,0.0,0.1),), ({'source':'source-a.md','text':'Ada created the Analytical Engine.','doc_id':'d1'},))
 if kind == 'QueryInput': return QueryInput('What did Ada create?', top_k=3)
 if kind == 'RetrievalBatch': return RetrievalBatch('What did Ada create?', tuple(EVIDENCE))
 if kind == 'GenerationInput': return GenerationInput('What did Ada create?', TEXT, ({'chunk_id':'c1','source':'source-a.md'},))
 if kind == 'GenerationOutput': return GenerationOutput('Ada created the Analytical Engine.', {'total_tokens':5})
 if kind == 'IndexHandle':
  from rcag.index_handles import IndexHandle
  return IndexHandle('a'*48,'sqlite','g1')
 raise ValueError('no typed fixture for '+kind)

with tempfile.TemporaryDirectory(prefix='rcag-dag-validation-211-') as td:
 root=Path(td); corpus=root/'corpus'; corpus.mkdir(); (corpus/'source.md').write_text(TEXT,encoding='utf-8')
 rows=[]
 for spec in cat.methods():
  mid=f'{spec.stage_type}/{spec.method}'; cfg=cfg_for(spec,root)
  stages=[]; connections=[]; runtime_inputs={}
  def add(stage_type,method,config=None):
   sid=f's{len(stages)}'; stages.append({'id':sid,'type':stage_type,'method':method,'config':config or {}}); return sid
  def source_for(kind, port_name, depth=0):
   if depth>10: raise ValueError('producer recursion too deep for '+kind)
   if kind=='Text':
    value=str(corpus) if port_name=='path' else ('What did Ada create?' if port_name in ('query','text','task','prompt','answer') else 'Ada created the Analytical Engine.')
    sid=add('literal','value',{'value':value}); return sid,'value'
   if kind=='QueryInput':
    runtime_inputs['question']='What did Ada create?'; sid=add('input','query',{'key':'question','top_k':3}); return sid,'query'
   if kind=='JsonObject':
    key=f'payload_{len(runtime_inputs)}_{port_name}'; runtime_inputs[key]=json_fixture(port_name); sid=add('input','json',{'key':key}); return sid,'value'
   if kind=='DocumentBatch':
    ps,pp=source_for('Text','path',depth+1); ing=add('ingestion','local-files',{'max_file_bytes':100000}); connections.append({'from':f'{ps}.{pp}','to':f'{ing}.path'}); return ing,'documents'
   if kind=='ChunkBatch':
    ds,dp=source_for('DocumentBatch','documents',depth+1); ch=add('chunking','recursive',{'chunk_size':100,'overlap':0}); connections.append({'from':f'{ds}.{dp}','to':f'{ch}.documents'}); return ch,'chunks'
   if kind=='VectorBatch':
    cs,cp=source_for('ChunkBatch','chunks',depth+1); em=add('embedding','feature-hashing',{'dimensions':64}); connections.append({'from':f'{cs}.{cp}','to':f'{em}.chunks'}); return em,'vectors'
   if kind=='Evidence':
    qs,qp=source_for('Text','query',depth+1); r=add('retrieval','rag',{}); connections.append({'from':f'{qs}.{qp}','to':f'{r}.query'}); return r,'evidence'
   if kind=='Context':
    es,ep=source_for('Evidence','evidence',depth+1); a=add('context_assembly','rag',{}); connections.append({'from':f'{es}.{ep}','to':f'{a}.evidence'}); return a,'context'
   if kind=='IndexHandle':
    cs,cp=source_for('ChunkBatch','chunks',depth+1); vs,vp=source_for('VectorBatch','vectors',depth+1)
    ix=add('indexing','vector-batch',{'path':str(root/'producer-index.sqlite3'),'embedding_method':'feature-hashing','dimensions':64,'top_k':3})
    connections.extend([{'from':f'{cs}.{cp}','to':f'{ix}.chunks'},{'from':f'{vs}.{vp}','to':f'{ix}.vectors'}]); return ix,'handle'
   if kind=='RetrievalBatch':
    qs,qp=source_for('QueryInput','query',depth+1); es,ep=source_for('Evidence','evidence',depth+1)
    rb=add('adapter','retrieval-batch',{}); connections.extend([{'from':f'{qs}.{qp}','to':f'{rb}.query'},{'from':f'{es}.{ep}','to':f'{rb}.evidence'}]); return rb,'items'
   if kind=='GenerationInput':
    rs,rp=source_for('RetrievalBatch','items',depth+1); ca=add('context_assembly','default',{'max_chars':2000,'separator':'\n\n'}); connections.append({'from':f'{rs}.{rp}','to':f'{ca}.items'}); return ca,'input'
   if kind=='GenerationOutput':
    gs,gp=source_for('GenerationInput','input',depth+1); gen=add('generation','openai-compatible',{'base_url':'http://127.0.0.1:12345/v1','model':'fixture-model','timeout':1.0,'max_tokens':64,'temperature':0.0}); connections.append({'from':f'{gs}.{gp}','to':f'{gen}.input'}); return gen,'result'
   if kind=='AgentResult':
    ts,tp=source_for('Text','task',depth+1); ag=add('agent','bounded-tools',{}); connections.append({'from':f'{ts}.{tp}','to':f'{ag}.task'}); return ag,'result'
   raise ValueError('no producer for '+kind)
  runner = None
  try:
   stages.append({'id':'target','type':spec.stage_type,'method':spec.method,'config':cfg})
   for port, contract in spec.inputs.items():
    prod,outport=source_for(contract.kind,port)
    connections.append({'from':f'{prod}.{outport}','to':f'target.{port}'})
   outputs=[{'from':f'target.{name}','name':name} for name in spec.outputs]
   plan={'schema_version':'2','pipeline':{'id':'validate_'+spec.stage_type.replace('_','')+'_'+spec.method.replace('-','_'),'config':{'max_workers':1}},'stages':stages,'connections':connections,'outputs':outputs}
   compiled=compile_graph_definition(plan,stage_catalog=cat)
   runtime_inputs['question']='What did Ada create?'
   if spec.stage_type=='input' and spec.method=='index-handle':
    from rcag.index_handles import IndexHandle
    runtime_inputs[cfg.get('key','handle')]=IndexHandle('a'*48,'sqlite','g1')
   if spec.stage_type=='input' and spec.method=='json': runtime_inputs[cfg.get('key','payload')]=json_fixture('value')
   if spec.stage_type=='input' and spec.method=='external': runtime_inputs[cfg.get('key','question')]='What did Ada create?'
   if spec.stage_type=='input' and spec.method.startswith('typed-'):
    output_kind=next(iter(spec.outputs.values())).kind
    runtime_inputs[cfg.get('key','payload')]=typed_input_fixture(output_kind)
   artifact_dir=root/'artifacts'/mid.replace('/','_')
   build_graph_artifact(compiled,artifact_dir)
   runner=PipelineRunner(artifact_dir)
   outcome=runner.run(runtime_inputs,rag=FakeRag(),agent=FakeAgent())
   if outcome.status!='succeeded': raise RuntimeError(f"artifact runtime status {outcome.status}; errors={outcome.diagnostics.get('errors')}")
   rows.append({'method':mid,'status':'PASS','detail':'typed graph compiled, runnable artifact built and executed with deterministic local fixtures; output contracts validated'})
  except Exception as exc:
   rows.append({'method':mid,'status':'FAIL','detail':f'{type(exc).__name__}: {exc}'})
  finally:
   if runner is not None:
    runner.close()
regmod.registry.create=real_create
importlib.util.find_spec=orig_find_spec
out=Path(args.output).resolve(); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
from collections import Counter
print('SUMMARY',dict(Counter(r['status'] for r in rows)))
for r in rows:
 if r['status']!='PASS': print(r['status'],r['method'],r['detail'])
