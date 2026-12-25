# RCAG — API، اندپوینت‌ها و کاتالوگ کامل Stage / Schema / Method

> این فایل از سورس واقعی ریپو تولید شده است (نسخهٔ `rcag` 2.15.0، کامیت `c7af99a`).
> منابع: `rcag/managed_api.py`، `rcag/transport/remote_stage_server.py`،
> `rcag/stages/*/schema.json`، `rcag/contracts/dynamic.py`، `rcag/contracts/stage_io.py`،
> `rcag/stages/modeling/linear_regression.py` و `rcag/stages/catalog.py`.

**خلاصهٔ اعداد:**

- **Stage typeهای built-in:** 26 (هر کدام یک `schema.json` با `schema_version: "1"`)
- **متدهای built-in:** 86
- **متدهای opt-in modeling:** 3 (جزو ۸۶ متد built-in نیستند)
- **انواع PortContract:** 17 نوع (بخش ۳)
- **HTTP APIها:** ۲ سرویس — Managed API (`rcag serve`) و Remote Stage Server (`/v1/stages/invoke`)

## ۱) API مدیریت‌شده — `rcag serve` (`ManagedRAGService`)

- **Base URL پیش‌فرض:** `http://127.0.0.1:8088`
- **پیاده‌سازی:** `rcag/managed_api.py`
- **درگاه‌های بدون احراز هویت (probe):** `GET /healthz`، `GET /readyz`، `GET /metrics`
- **احراز هویت همهٔ POSTها:** هدر `Authorization: Bearer <token>`
  - توکن‌ها به شناسهٔ tenant (هگز ۳۲ کاراکتری `^[a-f0-9]{32}$`) نگاشت می‌شوند.
  - طول توکن در `development`: حداقل ۲۴ کاراکتر؛ در `production`: حداقل ۳۲ کاراکتر.
  - در حالت production، `RCAG_LLM_BASE_URL` و `RCAG_LLM_MODEL` باید صریحاً تنظیم شده باشند.
  - توکن‌ها از `ManagedSettings.tokens` یا در CLI از `RCAG_SERVE_TOKEN` / `RCAG_SERVE_TENANT` خوانده می‌شوند.
- **قواعد مشترک POST:**
  - `Content-Type` باید `application/json` باشد؛ در غیر این صورت `415 json_required`.
  - هدر `Transfer-Encoding` پشتیبانی نمی‌شود (`400 transfer_encoding_not_supported`).
  - `Content-Length` اجباری و عددی است (`411 content_length_required`)، و باید `0 < length <= 524288` باشد (`413 request_size_invalid`).
  - بدنه باید یک JSON object باشد (`400 invalid_json` / `422 object_required`).
  - سهمیهٔ هر tenant به‌صورت sliding window درون‌پردازه‌ای: پیش‌فرض `120` درخواست در دقیقه (`429 rate_limit_exceeded`).
  - مسیرها و نام فایل‌ها کاملاً توسط سرور انتخاب می‌شوند؛ هیچ مسیر فایل، Python، URL یا YAML از کاربر اجرا نمی‌شود.
  - پاسخ‌های JSON هدرهای `Content-Type: application/json; charset=utf-8`، `Cache-Control: no-store`، `X-Content-Type-Options: nosniff` و `X-Request-ID` دارند.
  - خطای audit sink باعث تبدیل پاسخ JSON به `503 audit_unavailable` می‌شود.

### جدول کامل اندپوینت‌ها

| متد | مسیر | احراز هویت | بدنهٔ درخواست | پاسخ موفق |
|---|---|---|---|---|
| GET | `/metrics` | ندارد | — | `200` متن Prometheus (`text/plain; version=0.0.4; charset=utf-8`) |
| GET | `/healthz` | ندارد | — | `200 {"status":"ok"}` |
| GET | `/readyz` | ندارد | — | `200 {"status":"ready"}` یا `503 {"status":"not_ready"}` |
| POST | `/v1/knowledge-bases` | Bearer | `{}` | `201 {"id":"<kb_id>","status":"created"}` |
| POST | `/v1/knowledge-bases/{kb}/documents` | Bearer | `{"text":"..."}` | `201 {"id":"<doc_id>","characters":N}` |
| POST | `/v1/knowledge-bases/{kb}/index` | Bearer | `{}` | `200 {"status":"indexed","knowledge_base_id":"<kb>","statistics":{...}}` |
| POST | `/v1/knowledge-bases/{kb}/retrieve` | Bearer | `{"query":"..."}` | `200 {"results":[{"doc_id","chunk_id","source","score","text"}]}` |
| POST | `/v1/knowledge-bases/{kb}/query` | Bearer | `{"query":"..."}` | `200 {"answer","sources":[{...}],"trace_id","grounding"}` |

### جزئیات هر اندپوینت

#### `GET /metrics`
- خروجی: رندر متنی Prometheus از `MetricsRegistry`؛ بدون احراز هویت.
- پاسخ JSON نیست؛ هدر `Content-Type: text/plain; version=0.0.4; charset=utf-8` و `Cache-Control: no-store`.

#### `GET /healthz`
- `200 {"status":"ok"}`.

#### `GET /readyz`
- اگر `root` دایرکتوری موجود و قابل خواندن/نوشتن باشد: `200 {"status":"ready"}`.
- در غیر این صورت یا خطای emit لاگ: `503 {"status":"not_ready"}`.

#### `POST /v1/knowledge-bases`
- بدنه باید دقیقاً `{}` باشد.
- یک دانش‌پایه با شناسهٔ هگز ۳۲ کاراکتری می‌سازد؛ حداکثر `max_knowledge_bases_per_tenant` (پیش‌فرض 50) دانش‌پایه در هر tenant (`429 knowledge_base_limit`).
- پاسخ: `201 {"id":"<kb_id>","status":"created"}`.

#### `POST /v1/knowledge-bases/{kb}/documents`
- بدنه باید دقیقاً `{"text": "..."}` باشد.
- `text` باید `str` غیرتهی پس از `strip()`، بدون کاراکتر NUL و با طول حداکثر `max_document_chars` (پیش‌فرض 100000) باشد؛ وگرنه `422 invalid_document`.
- حداکثر `max_documents_per_kb` سند در هر دانش‌پایه (پیش‌فرض 100) (`429 document_limit`).
- سند در `documents/<doc_id>.txt` (UTF-8) ذخیره می‌شود؛ `source` در پاسخ‌های retrieve/query فقط نام فایل است.
- پاسخ: `201 {"id":"<doc_id>","characters":N}`.

#### `POST /v1/knowledge-bases/{kb}/index`
- بدنه باید دقیقاً `{}` باشد.
- اگر سندی در دانش‌پایه نباشد: `409 empty_knowledge_base`.
- ایندکس با `RAGConfig(retrieval_mode='hybrid', database_path=<kb>/index.sqlite3, embedder_path=<kb>/tfidf.json, ...)` ساخته می‌شود.
- پاسخ `200`: `status: indexed`، `knowledge_base_id`، و `statistics` شامل زیرمجموعهٔ کلیدهای `documents`, `chunks`, `vector_dimension`, `generation_id` (در صورت وجود در خروجی index).
- خطای ایندکس ناموجود/آماده‌نبودن در retrieve/query: `409 index_not_ready`.

#### `POST /v1/knowledge-bases/{kb}/retrieve`
- بدنه باید دقیقاً `{"query": "..."}` باشد.
- اعتبارسنجی query: `str` غیرتهی پس از `strip()`، بدون NUL، طول حداکثر 4096 (`422 invalid_query`).
- پاسخ `200`: `{"results": [{"doc_id": str, "chunk_id": str, "source": basename, "score": float, "text": str}]}`.

#### `POST /v1/knowledge-bases/{kb}/query`
- بدنه باید دقیقاً `{"query": "..."}` باشد و همان اعتبارسنجی retrieve را دارد (`422 invalid_query`).
- پاسخ `200`: `answer` (متن پاسخ)، `sources` (لیست `{doc_id, chunk_id, source, score}`)، `trace_id` (از `correlation_id`)، `grounding` (شیء grounding یا `null` بسته به تنظیمات).
- `source` در sources به basename تبدیل می‌شود تا مسیر داخلی افشا نشود.

### کدهای خطای Managed API

| HTTP | کد (`error`) | شرط / محل) |
|---|---|---|
| 400 | `transfer_encoding_not_supported` | هدر Transfer-Encoding ارسال شده باشد |
| 400 | `invalid_json` | بدنه JSON معتبر نباشد |
| 401 | `unauthorized` | توکن نبوده/نامعتبر باشد یا tenant معتبر نباشد |
| 404 | `not_found` | مسیر ناشناخته یا kb نامعتبر/ناموجود |
| 409 | `unsafe_storage` | symlink/نوع نامعتبر در مسیر ذخیره‌سازی یا مرز امنیتی |
| 409 | `empty_knowledge_base` | index روی KB بدون سند |
| 409 | `index_not_ready` | retrieve/query قبل از ایندکس معتبر یا خطای بارگذاری ایندکس |
| 411 | `content_length_required` | Content-Length نبوده یا عددی نباشد |
| 413 | `request_size_invalid` | طول بدنه خارج از بازهٔ (0, 524288] باشد |
| 415 | `json_required` | Content-Type برابر application/json نباشد |
| 422 | `object_required` | بدنهٔ JSON شیء نباشد |
| 422 | `invalid_request` | کلیدها/اکشن درخواست با قرارداد اندپوینت نخواند |
| 422 | `invalid_document` | متن سند خالی/بیش‌ازحد/دارای NUL باشد |
| 422 | `invalid_query` | query خالی/بیش از 4096 کاراکتر/دارای NUL باشد |
| 429 | `rate_limit_exceeded` | عبور از سهمیهٔ درخواست tenant |
| 429 | `knowledge_base_limit` | عبور از سقف تعداد KB در tenant |
| 429 | `document_limit` | عبور از سقف تعداد سند در KB |
| 500 | `storage_permissions` | عدم موفقیت در محدودسازی مجوز فایل/دایرکتوری |
| 500 | `internal_error` | خطای پیش‌بینی‌نشده (متن استثنا افشا نمی‌شود) |
| 503 | `audit_unavailable` | خطای audit sink هنگام ثبت پاسخ JSON |

### تنظیمات و محدودیت‌های پیش‌فرض `ManagedSettings`

| فیلد | پیش‌فرض | توضیح |
|---|---|---|
| `root` | — (الزامی) | ریشهٔ ذخیره‌سازی تحت کنترل سرور؛ نباید symlink باشد |
| `tokens` | — (الزامی) | نگاشت bearer token → tenant hex 32؛ حداکثر 10000 توکن |
| `llm_base_url` | `http://127.0.0.1:8000/v1` | آدرس سرویس LLM سمت سرور |
| `llm_model` | `local-model` | نام مدل |
| `llm_api_key_env` | `None` | نام متغیر محیطی کلید API |
| `grounding_mode` | `exact_quotes` | `exact_quotes` یا `citations` |
| `grounding_policy` | `report` | `report` یا `abstain` |
| `max_documents_per_kb` | `100` | سقف سند در هر KB |
| `max_document_chars` | `100000` | سقف کاراکتر متن هر سند |
| `max_knowledge_bases_per_tenant` | `50` | سقف KB در هر tenant |
| `requests_per_minute` | `120` | سهمیهٔ درخواست هر tenant در دقیقه |
| `environment` | `development` | `development` یا `production` |
| `_MAX_REQUEST` (ثابت ماژول) | `524288` | سقف اندازهٔ بدنهٔ درخواست (512 KiB) |

## ۲) Remote Stage Protocol Server

- **اندپوینت:** فقط `POST /v1/stages/invoke` (`_ROUTE` در `rcag/transport/remote_stage_server.py`)
- **سازنده:** `make_remote_stage_handler(catalog, stage_method_ids=[...], token_env="ENV_NAME", ...)`
- **احراز هویت:** هدر `Authorization: Bearer <token>` که `<token>` در زمان هر درخواست از متغیر محیطی `token_env` خوانده می‌شود.
- **allow-list:** فقط `stage_method_ids` صریح؛ هر متد باید در کاتالوگ و دارای processor قابل فراخوانی باشد.
- **روش‌های دیگر:** `GET` (هر مسیر) → `405 {"error":"method_not_allowed"}`؛ `POST` به مسیر دیگر → `404 {"error":"not_found"}`.

### هدرهای اجباری

- `Authorization: Bearer <token>`
- `Content-Type: application/json` (قبل از `;` مقایسه می‌شود)
- `Idempotency-Key`: باید دقیقاً با `idempotency_key` در بدنه برابر باشد (الگو: `^[A-Za-z0-9_.:-]{1,200}$`)
- `X-RCAG-Protocol-Version`: باید `1` باشد
- `X-RCAG-Trace-ID`: باید دقیقاً با `trace_id` بدنه برابر باشد (الگو: `^[A-Za-z0-9_.:-]{1,128}$`)

### پوشش درخواست (Envelope)

```json
{
  "protocol_version": 1,
  "stage_method_id": "chunking/recursive",
  "trace_id": "trace-...",
  "idempotency_key": "idem-...",
  "inputs": { "documents": { ... } },
  "config": { "chunk_size": 500 }
}
```

- کلیدهای envelope باید دقیقاً همین ۶ کلید باشند؛ کلید اضافه/کم → `400 invalid_request_fields`.
- `inputs` و `config` باید JSON object باشند.
- `inputs` با `SafeJSONCodec` کدگشایی می‌شود (رمزگذاری wire برای tuple/list/dict/bytes/dataclass ها با تگ `__rcag_wire_type__`; جزئیات در `docs/REMOTE_STAGE_PROTOCOL_210.md`).
- برای متدهایی با `stage_type == "input"`، `inputs` به‌صورت آزاد به `StageContext.inputs` داده می‌شود و پورت ورودی ندارند؛ برای بقیه، مجموعهٔ نام پورت‌های ورودی باید دقیقاً با `spec.inputs` برابر باشد (`422 input_ports_mismatch`).

### پاسخ موفق

```json
{ "protocol_version": 1, "trace_id": "trace-...", "outputs": { "...": "..." } }
```

- مجموعهٔ کلیدهای `outputs` باید دقیقاً با `spec.outputs` برابر باشد؛ در غیر این صورت `422 stage_execution_or_contract_error`.
- خروجی‌ها با `SafeJSONCodec` به wire JSON تبدیل و از نظر اندازه بررسی می‌شوند.

### کدهای خطای Remote Stage Server

| HTTP | کد (`error`) | شرط) |
|---|---|---|
| 400 | `invalid_content_length` | Content-Length نامعتبر یا کمتر از 1 |
| 400 | `incomplete_body` | بدنهٔ خوانده‌شده کمتر از Content-Length |
| 400 | `invalid_json` | JSON نامعتبر، کلید تکراری، یا NaN/Infinity |
| 400 | `invalid_protocol_envelope` | کلیدها/نسخهٔ envelope نادرست |
| 400 | `invalid_request_fields` | type/format فیلدها یا هدرهای همگام ناسازگار |
| 400 | `invalid_input_wire_payload` | inputs با SafeJSONCodec قابل decode نیست |
| 400 | `inputs_must_decode_to_object` | inputs پس از decode شیء نیست |
| 401 | `unauthorized` | توکن محیطی تنظیم نشده یا هدر Authorization ناسازگار |
| 404 | `not_found` | POST به مسیری جز /v1/stages/invoke |
| 405 | `method_not_allowed` | GET یا متد غیر POST |
| 409 | `idempotency_key_conflict` | همان کلید idempotency با بدنهٔ متفاوت |
| 413 | `invalid_content_length` | Content-Length بزرگ‌تر از max_request_bytes |
| 415 | `content_type_must_be_json` | Content-Type غیر از application/json |
| 422 | `input_ports_mismatch` | نام پورت‌های inputs با قرارداد متد نمی‌خواند |
| 422 | `stage_configuration_or_contract_error` | config یا validate پورت/خروجی نامعتبر (ConfigurationError/ComponentError) |
| 422 | `stage_execution_or_contract_error` | خطای اجرای processor یا نقض قرارداد خروجی |
| 500 | `stage_execution_failed` | استثنای پیش‌بینی‌نشده در اجرای stage |
| 500 | `response_too_large` | پاسخ نهایی از max_response_bytes بزرگ‌تر است |
| 503 | `idempotency_store_unavailable` | خطای SQLite idempotency store |
| 503 | `idempotency_in_progress` | همان کلید در حال پردازش در store پایدار |
| 503 | `idempotency_capacity_exceeded` | پر بودن ظرفیت cache/lockهای idempotency |

### پیش‌فرض‌های Remote Stage Server

| پارامتر | پیش‌فرض | بازه/سقف |
|---|---|---|
| `max_request_bytes` | `1_048_576` (1 MiB) | تا `64 MiB` |
| `max_response_bytes` | `4_194_304` (4 MiB) | تا `64 MiB` |
| `idempotency_cache_entries` | `1024` | `0..100000` |
| `idempotency_ttl_seconds` | `300` | `1..86400` |
| `idempotency_wait_seconds` | `5.0` | `0..60` |
| `idempotency_db_path` | `None` | در صورت تنظیم، `SQLiteIdempotencyStore` پایدار مشترک بین workerها |

> توجه: تنها HTTP routeهای موجود در مخزن همین دو بخش هستند؛ route دیگری برای compile/run/eval/jobs/oracle وجود ندارد (این قابلیت‌ها فعلاً CLI-only هستند).

## ۳) انواع قرارداد پورت (PortContract)

هر پورت در `inputs`/`outputs` یک `PortContract(kind, version="1", extension=None)` است.
`extension` فقط برای `JsonObject` و `Context` مجاز است و یک JSON Schema شیء با کلیدهای مجاز
`type`, `properties`, `required`, `items`, `additionalProperties` و انواع `string`, `integer`, `number`, `boolean`, `object`, `array`, `null` می‌پذیرد.
سازگاری اتصال: `kind` و `version` برابر باشند و `extension` هدف یا `None` باشد یا دقیقاً برابر `extension` مبدأ.

| Kind | شکل payload / فیلدها | توضیح |
|---|---|---|
| `Text` | `str` | متن ساده |
| `Evidence` | `list[RetrievedChunk]` | RetrievedChunk: `chunk_id`, `doc_id`, `text`, `score`, `source`, `metadata` |
| `Context` | `{"text": str, "evidence": list[RetrievedChunk], ...}` | فیلدهای رزروشده text/evidence؛ extension فقط روی کلیدهای اضافه |
| `AgentResult` | dataclass `AgentResult` | فیلدها: `status`, `answer`, `observations` (AgentObservation: step, tool_id, status, value, error, duration_seconds), `steps`, `elapsed_seconds`, `error` |
| `JsonObject` | `dict` | شیء JSON؛ تنها جایی که extension ساختاری می‌پذیرد |
| `Any` | هر مقداری | wildcard است ولی فقط به Any وصل می‌شود |
| `DocumentBatch` | `DocumentBatch(documents=tuple[Document, ...])` | Document: `doc_id`, `text`, `source`, `metadata`؛ doc_id/source غیرتهی، metadata dict |
| `ChunkBatch` | `ChunkBatch(chunks=tuple[Chunk, ...])` | Chunk: `chunk_id`, `doc_id`, `text`, `start_offset`, `end_offset`, `metadata`؛ offsetها int و end>=start>=0 |
| `VectorBatch` | `VectorBatch(ids, vectors, metadata=())` | ids غیرتهی و یکتا، ابعاد یکسان و غیرصفر، اعداد متناهی |
| `IndexHandle` | `IndexHandle(identifier, backend, generation)` | دستهٔ ایندکس ثبت‌شده؛ از JSON نامعتبر قابل ساخت نیست |
| `QueryInput` | `QueryInput(query, top_k=5, metadata_filter=None)` | query غیرتهی، top_k int>=1 |
| `RetrievalBatch` | `RetrievalBatch(query, chunks=tuple[RetrievedChunk, ...])` | query و chunks حاصل بازیابی |
| `GenerationInput` | `GenerationInput(query, context, sources=())` | query غیرتهی، context str، sources tuple از mappingها |
| `GenerationOutput` | `GenerationOutput(text, usage={})` | text str، usage dict |
| `ImageBatch` | `ImageBatch(images=tuple[ImageRecord, ...])` | ImageRecord: image_id/doc_id/source غیرتهی، data bytes غیرتهی، mime در {png,jpeg,gif,bmp,webp}، width/height>=1، metadata، image_id یکتا |
| `BlobBatch` | `BlobBatch(blobs=tuple[BlobRecord, ...])` | BlobRecord: blob_id/source/filename غیرتهی، mime با الگوی lowercase type/subtype، data bytes غیرتهی، metadata، blob_id یکتا |
| `TableBatch` | `TableBatch(columns, rows, source="", metadata={})` | ستون‌ها غیرتهی/یکتا، عرض ردیف‌ها برابر ستون‌ها، سلول‌ها JSON scalar (None/str/int/float متناهی/bool) |

## ۴) کاتالوگ کامل Stageها، Schemaها و متدهای Built-in

این بخش عیناً از `rcag/stages/<stage_type>/schema.json` (که با `rcag/contracts/builtin_stage_methods.json` همگام است) تولید شده است.
`schema_version` همهٔ schemaها `"1"` است و `stage_type` داخل هر فایل با نام دایرکتوری یکسان است.

### فهرست Stage typeها

| # | Stage type | فایل schema | تعداد متد | متدها |
|---|---|---|---|---|
| 1 | `adapter` | `rcag/stages/adapter/schema.json` | 3 | `generation-text`, `query-text`, `retrieval-batch` |
| 2 | `agent` | `rcag/stages/agent/schema.json` | 1 | `bounded-tools` |
| 3 | `chunking` | `rcag/stages/chunking/schema.json` | 5 | `hierarchical`, `markdown-sections`, `recursive`, `semantic-boundary`, `sentence-aware` |
| 4 | `cleaning` | `rcag/stages/cleaning/schema.json` | 2 | `regex-pii-redaction`, `text-cleaner` |
| 5 | `context_assembly` | `rcag/stages/context_assembly/schema.json` | 3 | `default`, `rag`, `source-diverse` |
| 6 | `context_window` | `rcag/stages/context_window/schema.json` | 3 | `character-budget`, `relevance-compression`, `token-budget` |
| 7 | `contextual_enrichment` | `rcag/stages/contextual_enrichment/schema.json` | 1 | `llm-contextual-prefix` |
| 8 | `embedding` | `rcag/stages/embedding/schema.json` | 6 | `contextualized-text`, `feature-hashing`, `image-clip`, `openai-compatible`, `sentence-transformers`, `tfidf` |
| 9 | `evaluation` | `rcag/stages/evaluation/schema.json` | 2 | `rag-proxies`, `retrieval-metrics` |
| 10 | `evolution` | `rcag/stages/evolution/schema.json` | 1 | `abstain-on-uncited` |
| 11 | `generation` | `rcag/stages/generation/schema.json` | 4 | `json-object`, `openai-compatible`, `prompted`, `rag` |
| 12 | `graph` | `rcag/stages/graph/schema.json` | 2 | `extract-triples`, `query-paths` |
| 13 | `indexing` | `rcag/stages/indexing/schema.json` | 2 | `rag-handle`, `vector-batch` |
| 14 | `ingestion` | `rcag/stages/ingestion/schema.json` | 4 | `blob-files`, `image-files`, `local-files`, `table-files` |
| 15 | `input` | `rcag/stages/input/schema.json` | 16 | `external`, `index-handle`, `json`, `query`, `typed-agent-result`, `typed-blob-batch`, `typed-chunk-batch`, `typed-context`, `typed-document-batch`, `typed-evidence`, `typed-generation-input`, `typed-generation-output`, `typed-image-batch`, `typed-retrieval-batch`, `typed-table-batch`, `typed-vector-batch` |
| 16 | `literal` | `rcag/stages/literal/schema.json` | 1 | `value` |
| 17 | `merge` | `rcag/stages/merge/schema.json` | 2 | `concat`, `json-objects` |
| 18 | `metadata_enrichment` | `rcag/stages/metadata_enrichment/schema.json` | 2 | `document-stats`, `source-metadata` |
| 19 | `parsing` | `rcag/stages/parsing/schema.json` | 4 | `blob-text`, `default`, `image-ocr`, `markdown-text` |
| 20 | `prompt` | `rcag/stages/prompt/schema.json` | 1 | `grounded` |
| 21 | `query_transformation` | `rcag/stages/query_transformation/schema.json` | 4 | `decompose-query`, `explicit-synonym-expansion`, `keyword-extraction`, `normalize-query` |
| 22 | `reranking` | `rcag/stages/reranking/schema.json` | 3 | `cross-encoder`, `lexical`, `mmr` |
| 23 | `retrieval` | `rcag/stages/retrieval/schema.json` | 7 | `bm25`, `hyde`, `index-handle`, `multi-query-fusion`, `rag`, `rrf-fusion`, `score-threshold` |
| 24 | `transform` | `rcag/stages/transform/schema.json` | 3 | `normalize`, `prefix`, `table-to-documents` |
| 25 | `tree` | `rcag/stages/tree/schema.json` | 1 | `raptor` |
| 26 | `verification` | `rcag/stages/verification/schema.json` | 3 | `citation-membership`, `exact-quotes`, `lexical-support-heuristic` |

### `adapter` — 3 متد

- فایل schema: `rcag/stages/adapter/schema.json` (نسخه `1`)

#### `adapter/generation-text`

- **ورودی‌ها (inputs):** `result: GenerationOutput`
- **خروجی‌ها (outputs):** `text: Text`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_contract_conversion`, `generation_output_adapter`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `adapter/query-text`

- **ورودی‌ها (inputs):** `query: QueryInput`
- **خروجی‌ها (outputs):** `value: Text`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_contract_conversion`, `query_adapter`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `adapter/retrieval-batch`

- **ورودی‌ها (inputs):** `query: QueryInput`، `evidence: Evidence`
- **خروجی‌ها (outputs):** `items: RetrievalBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_contract_conversion`, `retrieval_batch_builder`, `provenance`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

### `agent` — 1 متد

- فایل schema: `rcag/stages/agent/schema.json` (نسخه `1`)

#### `agent/bounded-tools`

- **ورودی‌ها (inputs):** `task: Text`
- **خروجی‌ها (outputs):** `result: AgentResult`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `bounded_execution`, `tool_permissions`, `execution_trace`
- **Complexity class:** `bounded_by_step_limit`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `task_success`, `latency`

### `chunking` — 5 متد

- فایل schema: `rcag/stages/chunking/schema.json` (نسخه `1`)

#### `chunking/hierarchical`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `parent_chunk_size: int`، `child_chunk_size: int`، `overlap: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `hierarchical`, `parent_child`, `provenance`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `boundary_integrity`, `parent_child_integrity`, `latency`

#### `chunking/markdown-sections`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `chunk_size: int`، `overlap: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `heading_aware`, `provenance`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `section_integrity`, `coverage`, `latency`

#### `chunking/recursive`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `chunk_size: int`، `overlap: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `recursive_split`, `overlap`, `provenance`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `boundary_integrity`, `coverage`, `latency`

#### `chunking/semantic-boundary`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `max_chunk_chars: int`، `min_similarity: number`، `overlap_sentences: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `embedding_driven_boundaries`, `provenance`, `requires_injected_embedder`
- **Complexity class:** `O(S·D + S·E)`
- **Cost model:** `model_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `boundary_quality`, `coverage`, `latency`

#### `chunking/sentence-aware`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `chunk_size: int`، `overlap_sentences: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `sentence_boundary_aware`, `provenance`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `coverage`, `boundary_integrity`, `latency`

### `cleaning` — 2 متد

- فایل schema: `rcag/stages/cleaning/schema.json` (نسخه `1`)

#### `cleaning/regex-pii-redaction`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** `mask_emails: bool`، `mask_phones: bool`، `replacement: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `pii_masking_heuristic`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `redaction_count`, `content_preservation`, `latency`

#### `cleaning/text-cleaner`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** `unicode_form: str`، `remove_boilerplate: bool`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `unicode_normalization`, `deterministic`, `provenance`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `content_preservation`, `latency`

### `context_assembly` — 3 متد

- فایل schema: `rcag/stages/context_assembly/schema.json` (نسخه `1`)

#### `context_assembly/default`

- **ورودی‌ها (inputs):** `items: RetrievalBatch`
- **خروجی‌ها (outputs):** `input: GenerationInput`
- **Schema config:** `max_chars: int`، `separator: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `deduplication`, `source_attribution`, `bounded_context`
- **Complexity class:** `O(n log n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `source_coverage`, `context_utilization`, `latency`

#### `context_assembly/rag`

- **ورودی‌ها (inputs):** `evidence: Evidence`
- **خروجی‌ها (outputs):** `context: Context`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `evidence_context`, `provenance`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `source_coverage`, `latency`

#### `context_assembly/source-diverse`

- **ورودی‌ها (inputs):** `evidence: Evidence`
- **خروجی‌ها (outputs):** `context: Context`
- **Schema config:** `top_k: int`، `max_chars: int`، `separator: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `source_diversity`, `deduplication`, `provenance`, `bounded_context`
- **Complexity class:** `O(n log n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `source_coverage`, `context_utilization`, `latency`

### `context_window` — 3 متد

- فایل schema: `rcag/stages/context_window/schema.json` (نسخه `1`)

#### `context_window/character-budget`

- **ورودی‌ها (inputs):** `context: Context`
- **خروجی‌ها (outputs):** `context: Context`
- **Schema config:** `max_chars: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `bounded_context`, `character_budget`, `provenance_preserving`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `budget_compliance`, `source_coverage`, `latency`

#### `context_window/relevance-compression`

- **ورودی‌ها (inputs):** `query: Text`، `context: Context`
- **خروجی‌ها (outputs):** `context: Context`
- **Schema config:** `min_overlap: number`، `max_chars: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `query_aware_compression_heuristic`, `provenance_preserving`, `bounded_context`
- **Complexity class:** `O(C·T)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `context_precision_heuristic`, `source_coverage`, `latency`

#### `context_window/token-budget`

- **ورودی‌ها (inputs):** `context: Context`
- **خروجی‌ها (outputs):** `context: Context`
- **Schema config:** `max_chars: int`، `max_tokens: int`، `tokenizer_encoding: str`
- **Config اجباری (required):** `max_tokens`, `tokenizer_encoding`
- **Concurrent:** `true`
- **Optional dependency:** `tiktoken`
- **Capabilities:** `token_budget`, `provenance_preserving`, `bounded_context`
- **Complexity class:** `O(n log n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `budget_compliance`, `source_coverage`, `latency`

### `contextual_enrichment` — 1 متد

- فایل schema: `rcag/stages/contextual_enrichment/schema.json` (نسخه `1`)

#### `contextual_enrichment/llm-contextual-prefix`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`، `chunks: ChunkBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `max_chunks: int`، `max_document_chars: int`، `max_prefix_chars: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `contextual_retrieval_enrichment`, `llm_generated_prefix`, `source_text_preserved`, `bounded`
- **Complexity class:** `O(C·LLM)`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `prefix_validity`, `latency`, `cost`

### `embedding` — 6 متد

- فایل schema: `rcag/stages/embedding/schema.json` (نسخه `1`)

#### `embedding/contextualized-text`

- **ورودی‌ها (inputs):** `chunks: ChunkBatch`
- **خروجی‌ها (outputs):** `vectors: VectorBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `embedding_from_contextual_text`, `requires_injected_embedder`, `source_text_preserved`
- **Complexity class:** `model_dependent`
- **Cost model:** `model_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `latency`, `memory`

#### `embedding/feature-hashing`

- **ورودی‌ها (inputs):** `chunks: ChunkBatch`
- **خروجی‌ها (outputs):** `vectors: VectorBatch`
- **Schema config:** `dimensions: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `feature_hashing`, `deterministic`, `local`, `fixed_dimension`
- **Complexity class:** `O(total_tokens + N·D)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `latency`, `memory`

#### `embedding/image-clip`

- **ورودی‌ها (inputs):** `images: ImageBatch`
- **خروجی‌ها (outputs):** `vectors: VectorBatch`
- **Schema config:** `model_name: str`، `batch_size: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** `sentence_transformers`
- **Capabilities:** `image_embedding`, `multimodal`, `neural_model`, `local_model`
- **Complexity class:** `model_dependent`
- **Cost model:** `local_compute`
- **Data kinds:** `image`, `vectors`
- **Quality metrics:** `retrieval_quality`, `latency`, `memory`

#### `embedding/openai-compatible`

- **ورودی‌ها (inputs):** `chunks: ChunkBatch`
- **خروجی‌ها (outputs):** `vectors: VectorBatch`
- **Schema config:** `base_url: str`، `model: str`، `api_key_env: str`، `timeout: number`، `batch_size: int`
- **Config اجباری (required):** `base_url`, `model`
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `dense_embedding`, `remote_endpoint`, `batch`, `usage_when_reported`
- **Complexity class:** `external_service`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `latency`, `cost`

#### `embedding/sentence-transformers`

- **ورودی‌ها (inputs):** `chunks: ChunkBatch`
- **خروجی‌ها (outputs):** `vectors: VectorBatch`
- **Schema config:** `model_name: str`، `device: str`
- **Config اجباری (required):** `model_name`
- **Concurrent:** `false`
- **Optional dependency:** `sentence_transformers`
- **Capabilities:** `dense_embedding`, `neural`, `batch`, `local`
- **Complexity class:** `model_dependent`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `embedding_task_quality`, `latency`, `memory`

#### `embedding/tfidf`

- **ورودی‌ها (inputs):** `chunks: ChunkBatch`
- **خروجی‌ها (outputs):** `vectors: VectorBatch`
- **Schema config:** `max_features: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `sparse_embedding`, `deterministic`, `local`, `batch`
- **Complexity class:** `O(n·v)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `latency`, `memory`

### `evaluation` — 2 متد

- فایل schema: `rcag/stages/evaluation/schema.json` (نسخه `1`)

#### `evaluation/rag-proxies`

- **ورودی‌ها (inputs):** `query: Text`، `answer: Text`، `context: Text`
- **خروجی‌ها (outputs):** `metrics: JsonObject`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `deterministic_evaluation`, `lexical_proxies`, `no_external_dependency`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `metrics`
- **Quality metrics:** `context_relevance_proxy`, `answer_relevance_proxy`, `answer_context_overlap_proxy`

#### `evaluation/retrieval-metrics`

- **ورودی‌ها (inputs):** `result: JsonObject`
- **خروجی‌ها (outputs):** `metrics: JsonObject`
- **Schema config:** `k: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `precision_at_k`, `recall_at_k`, `mrr`, `ndcg`, `deterministic`
- **Complexity class:** `O(k log k)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `metric_correctness`, `latency`

### `evolution` — 1 متد

- فایل schema: `rcag/stages/evolution/schema.json` (نسخه `1`)

#### `evolution/abstain-on-uncited`

- **ورودی‌ها (inputs):** `answer: Text`، `assessment: JsonObject`
- **خروجی‌ها (outputs):** `answer: Text`
- **Schema config:** `message: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `abstention_policy`, `deterministic`, `bounded`
- **Complexity class:** `O(c)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `policy_compliance`, `latency`

### `generation` — 4 متد

- فایل schema: `rcag/stages/generation/schema.json` (نسخه `1`)

#### `generation/json-object`

- **ورودی‌ها (inputs):** `prompt: Text`
- **خروجی‌ها (outputs):** `value: JsonObject`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `structured_output`, `json_validation`, `provider_dependent`
- **Complexity class:** `provider_dependent`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `schema_validity`, `task_quality`, `latency`, `cost`

#### `generation/openai-compatible`

- **ورودی‌ها (inputs):** `input: GenerationInput`
- **خروجی‌ها (outputs):** `result: GenerationOutput`
- **Schema config:** `base_url: str`، `model: str`، `timeout: number`، `max_tokens: int`، `temperature: number`
- **Config اجباری (required):** `base_url`, `model`
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `llm_generation`, `remote_endpoint`, `usage_when_reported`
- **Complexity class:** `external_service`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `task_quality`, `groundedness`, `latency`, `cost`

#### `generation/prompted`

- **ورودی‌ها (inputs):** `prompt: Text`
- **خروجی‌ها (outputs):** `answer: Text`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `prompt_generation`, `provider_dependent`
- **Complexity class:** `external_service`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `task_quality`, `groundedness`, `latency`, `cost`

#### `generation/rag`

- **ورودی‌ها (inputs):** `query: Text`، `context: Context`
- **خروجی‌ها (outputs):** `answer: Text`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `context_conditioned`, `context_conditioned_generation`
- **Complexity class:** `external_service`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `task_quality`, `groundedness`, `latency`, `cost`

### `graph` — 2 متد

- فایل schema: `rcag/stages/graph/schema.json` (نسخه `1`)

#### `graph/extract-triples`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `graph: JsonObject`
- **Schema config:** `max_documents: int`، `max_document_chars: int`، `max_triples: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `knowledge_graph_construction`, `model_assisted_extraction`, `source_provenance`, `bounded_output`
- **Complexity class:** `model_dependent_linear_in_documents`
- **Cost model:** `generation_per_document`
- **Data kinds:** `text`, `knowledge_graph`
- **Quality metrics:** `triple_precision`, `triple_recall`, `provenance_coverage`, `latency`

#### `graph/query-paths`

- **ورودی‌ها (inputs):** `graph: JsonObject`، `query: Text`
- **خروجی‌ها (outputs):** `paths: JsonObject`
- **Schema config:** `max_depth: int`، `max_branching: int`، `max_paths: int`، `direction: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `knowledge_graph_traversal`, `bounded_bfs`, `provenance_paths`, `deterministic`
- **Complexity class:** `bounded_graph_traversal`
- **Cost model:** `local_compute`
- **Data kinds:** `knowledge_graph`, `text`
- **Quality metrics:** `path_relevance`, `provenance_coverage`, `latency`

### `indexing` — 2 متد

- فایل schema: `rcag/stages/indexing/schema.json` (نسخه `1`)

#### `indexing/rag-handle`

- **ورودی‌ها (inputs):** `path: Text`
- **خروجی‌ها (outputs):** `handle: IndexHandle`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `persistent_indexing`, `index_handle`, `side_effecting`
- **Complexity class:** `backend_dependent`
- **Cost model:** `index_backend`
- **Data kinds:** `text`
- **Quality metrics:** `index_integrity`, `index_latency`, `storage`

#### `indexing/vector-batch`

- **ورودی‌ها (inputs):** `chunks: ChunkBatch`، `vectors: VectorBatch`
- **خروجی‌ها (outputs):** `handle: IndexHandle`
- **Schema config:** `path: str`، `embedding_method: str`، `dimensions: int`، `max_features: int`، `model_name: str`، `base_url: str`، `api_key_env: str`، `device: str`، `timeout: number`، `batch_size: int`، `top_k: int`، `min_score: number`
- **Config اجباری (required):** `path`, `embedding_method`
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `vector_batch_persistence`, `sqlite_vector_store`, `index_handle`, `explicit_embedding_query_encoder`
- **Complexity class:** `O(N·D)`
- **Cost model:** `local_storage`
- **Data kinds:** `text`, `vectors`
- **Quality metrics:** `index_integrity`, `retrieval_quality`, `latency`, `storage`

### `ingestion` — 4 متد

- فایل schema: `rcag/stages/ingestion/schema.json` (نسخه `1`)

#### `ingestion/blob-files`

- **ورودی‌ها (inputs):** `path: Text`
- **خروجی‌ها (outputs):** `blobs: BlobBatch`
- **Schema config:** `max_file_bytes: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `bounded_read`, `content_sniffing`, `sha256`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `binary`, `blob`
- **Quality metrics:** `parse_success`, `integrity`, `latency`

#### `ingestion/image-files`

- **ورودی‌ها (inputs):** `path: Text`
- **خروجی‌ها (outputs):** `images: ImageBatch`
- **Schema config:** `max_file_bytes: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `bounded_read`, `content_sniffing`, `header_dimensions`, `sha256`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `image`, `png`, `jpeg`, `gif`, `bmp`, `webp`
- **Quality metrics:** `parse_success`, `media_integrity`, `latency`

#### `ingestion/local-files`

- **ورودی‌ها (inputs):** `path: Text`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** `max_file_bytes: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `bounded_read`, `provenance`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `pdf`, `html`, `csv`, `json`, `docx`
- **Quality metrics:** `document_coverage`, `parse_success`, `latency`

#### `ingestion/table-files`

- **ورودی‌ها (inputs):** `path: Text`
- **خروجی‌ها (outputs):** `tables: TableBatch`
- **Schema config:** `max_file_bytes: int`، `delimiter: str`، `has_header: bool`، `max_rows: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `bounded_read`, `type_inference`, `schema_detection`, `local`
- **Complexity class:** `O(rows*columns)`
- **Cost model:** `local_compute`
- **Data kinds:** `table`, `csv`, `tsv`, `numeric`
- **Quality metrics:** `parse_success`, `type_inference_accuracy`, `latency`

### `input` — 16 متد

- فایل schema: `rcag/stages/input/schema.json` (نسخه `1`)

#### `input/external`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: Text`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/index-handle`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `handle: IndexHandle`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_index_capability`, `owner_checked`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `index`
- **Quality metrics:** `contract_compliance`, `access_control`, `latency`

#### `input/json`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: JsonObject`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `json_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `json`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/query`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `query: QueryInput`
- **Schema config:** `key: str`، `top_k: int`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `typed_query_input`, `explicit_external_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-agent-result`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: AgentResult`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `agent`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-blob-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: BlobBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `binary`, `blob`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-chunk-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: ChunkBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `chunks`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-context`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: Context`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-document-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: DocumentBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `documents`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-evidence`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: Evidence`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `retrieval`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-generation-input`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: GenerationInput`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-generation-output`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: GenerationOutput`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-image-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: ImageBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `image`, `media`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-retrieval-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: RetrievalBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `retrieval`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-table-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: TableBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `table`, `numeric`
- **Quality metrics:** `contract_compliance`, `latency`

#### `input/typed-vector-batch`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - متد از نوع `input` است؛ مقادیر ورودی runtime از request inputs/`StageContext.inputs` تأمین می‌شوند.
- **خروجی‌ها (outputs):** `value: VectorBatch`
- **Schema config:** `key: str`
- **Config اجباری (required):** `key`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_external_input`, `typed_input`, `deterministic`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `vectors`
- **Quality metrics:** `contract_compliance`, `latency`

### `literal` — 1 متد

- فایل schema: `rcag/stages/literal/schema.json` (نسخه `1`)

#### `literal/value`

- **ورودی‌ها (inputs):** — (هیچ پورت ورودی ندارد)
  - این متد پورت ورودی اعلام‌شده ندارد.
- **خروجی‌ها (outputs):** `value: Text`
- **Schema config:** `value: str`
- **Config اجباری (required):** `value`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `deterministic`, `constant_output`
- **Complexity class:** `O(1)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `contract_compliance`, `latency`

### `merge` — 2 متد

- فایل schema: `rcag/stages/merge/schema.json` (نسخه `1`)

#### `merge/concat`

- **ورودی‌ها (inputs):** `left: Text`، `right: Text`
- **خروجی‌ها (outputs):** `value: Text`
- **Schema config:** `separator: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `merge`, `deterministic`, `explicit_separator`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `content_preservation`, `latency`

#### `merge/json-objects`

- **ورودی‌ها (inputs):** `left: JsonObject`، `right: JsonObject`
- **خروجی‌ها (outputs):** `value: JsonObject`
- **Schema config:** `on_conflict: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `merge`, `json`, `conflict_policy`
- **Complexity class:** `O(k)`
- **Cost model:** `local_compute`
- **Data kinds:** `json`
- **Quality metrics:** `key_preservation`, `conflict_policy_compliance`, `latency`

### `metadata_enrichment` — 2 متد

- فایل schema: `rcag/stages/metadata_enrichment/schema.json` (نسخه `1`)

#### `metadata_enrichment/document-stats`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `document_statistics`, `content_fingerprint`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `metadata_completeness`, `latency`

#### `metadata_enrichment/source-metadata`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `metadata_enrichment`, `deterministic`, `provenance`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `metadata_completeness`, `latency`

### `parsing` — 4 متد

- فایل schema: `rcag/stages/parsing/schema.json` (نسخه `1`)

#### `parsing/blob-text`

- **ورودی‌ها (inputs):** `blobs: BlobBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** `encoding: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `text_decoding`, `provenance`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `blob`
- **Quality metrics:** `parse_success`, `content_preservation`, `latency`

#### `parsing/default`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `format_dispatch`, `provenance`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`, `html`, `csv`, `json`
- **Quality metrics:** `parse_success`, `structure_preservation`, `latency`

#### `parsing/image-ocr`

- **ورودی‌ها (inputs):** `images: ImageBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** `lang: str`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** `pytesseract`
- **Capabilities:** `ocr`, `image_to_text`, `provenance`
- **Complexity class:** `model_dependent`
- **Cost model:** `local_compute`
- **Data kinds:** `image`, `text`
- **Quality metrics:** `ocr_accuracy`, `coverage`, `latency`

#### `parsing/markdown-text`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `markdown_text_extraction`, `deterministic`, `provenance`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `text_preservation`, `structure_loss`, `latency`

### `prompt` — 1 متد

- فایل schema: `rcag/stages/prompt/schema.json` (نسخه `1`)

#### `prompt/grounded`

- **ورودی‌ها (inputs):** `query: Text`، `context: Context`
- **خروجی‌ها (outputs):** `prompt: Text`
- **Schema config:** `template: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `prompt_template`, `grounding_instructions`, `safe_substitution`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `prompt_contract_compliance`, `latency`

### `query_transformation` — 4 متد

- فایل schema: `rcag/stages/query_transformation/schema.json` (نسخه `1`)

#### `query_transformation/decompose-query`

- **ورودی‌ها (inputs):** `query: Text`
- **خروجی‌ها (outputs):** `queries: JsonObject`
- **Schema config:** `max_queries: int`، `max_query_chars: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `llm_query_decomposition`, `bounded`, `model_dependent`
- **Complexity class:** `external_service`
- **Cost model:** `provider_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `query_coverage`, `retrieval_quality`, `latency`, `cost`

#### `query_transformation/explicit-synonym-expansion`

- **ورودی‌ها (inputs):** `query: QueryInput`
- **خروجی‌ها (outputs):** `query: QueryInput`
- **Schema config:** `rules: str`، `max_expansions_per_term: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `explicit_query_expansion`, `deterministic`, `local`
- **Complexity class:** `O(r·q)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `query_preservation`, `retrieval_quality`, `latency`

#### `query_transformation/keyword-extraction`

- **ورودی‌ها (inputs):** `query: QueryInput`
- **خروجی‌ها (outputs):** `query: QueryInput`
- **Schema config:** `max_terms: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `lexical_query_simplification`, `deterministic`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `latency`

#### `query_transformation/normalize-query`

- **ورودی‌ها (inputs):** `query: QueryInput`
- **خروجی‌ها (outputs):** `query: QueryInput`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `query_normalization`, `deterministic`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `query_preservation`, `latency`

### `reranking` — 3 متد

- فایل schema: `rcag/stages/reranking/schema.json` (نسخه `1`)

#### `reranking/cross-encoder`

- **ورودی‌ها (inputs):** `items: RetrievalBatch`
- **خروجی‌ها (outputs):** `items: RetrievalBatch`
- **Schema config:** `model_name: str`، `device: str`، `batch_size: int`
- **Config اجباری (required):** `model_name`
- **Concurrent:** `false`
- **Optional dependency:** `sentence_transformers`
- **Capabilities:** `neural_reranking`, `cross_encoder`, `local_model`
- **Complexity class:** `O(k·model)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `ranking_quality`, `latency`, `memory`

#### `reranking/lexical`

- **ورودی‌ها (inputs):** `query: Text`، `evidence: Evidence`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `query_weight: float`، `k1: float`، `b: float`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `lexical_reranking`, `deterministic`, `local`, `bm25`
- **Complexity class:** `O(k·q)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `ranking_quality`, `latency`

#### `reranking/mmr`

- **ورودی‌ها (inputs):** `query: Text`، `evidence: Evidence`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `relevance_weight: float`، `top_k: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `diversity_reranking`, `embedding_based`, `deduplication`
- **Complexity class:** `O(k²·d)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `ranking_quality`, `diversity`, `latency`

### `retrieval` — 7 متد

- فایل schema: `rcag/stages/retrieval/schema.json` (نسخه `1`)

#### `retrieval/bm25`

- **ورودی‌ها (inputs):** `query: Text`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `top_k: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `sparse_retrieval`, `bm25`, `requires_active_sparse_index`
- **Complexity class:** `O(postings + candidates log candidates)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `latency`

#### `retrieval/hyde`

- **ورودی‌ها (inputs):** `query: Text`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `top_k: int`، `rrf_k: int`، `include_original: bool`، `max_hypothetical_chars: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `hypothetical_document_embeddings`, `dense_retrieval`, `optional_original_query_fusion`, `bounded_generation`
- **Complexity class:** `two_retrievals_plus_generation`
- **Cost model:** `generation_plus_retrieval`
- **Data kinds:** `text`, `evidence`
- **Quality metrics:** `recall_at_k`, `mrr`, `latency`, `cost_per_query`

#### `retrieval/index-handle`

- **ورودی‌ها (inputs):** `query: Text`، `handle: IndexHandle`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `handle_based_retrieval`, `ownership_checked`, `backend_dependent`
- **Complexity class:** `backend_dependent`
- **Cost model:** `index_backend`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `recall`, `latency`

#### `retrieval/multi-query-fusion`

- **ورودی‌ها (inputs):** `queries: JsonObject`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `top_k: int`، `rrf_k: int`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `multi_query_retrieval`, `rrf`, `bounded`, `requires_indexed_pipeline`
- **Complexity class:** `Q·R + O(N log N)`
- **Cost model:** `backend_dependent`
- **Data kinds:** `text`
- **Quality metrics:** `recall_at_k`, `mrr`, `latency`, `cost`

#### `retrieval/rag`

- **ورودی‌ها (inputs):** `query: Text`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `retrieval`, `hybrid_config_dependent`, `provenance`
- **Complexity class:** `backend_dependent`
- **Cost model:** `index_backend`
- **Data kinds:** `text`
- **Quality metrics:** `retrieval_quality`, `recall`, `latency`

#### `retrieval/rrf-fusion`

- **ورودی‌ها (inputs):** `dense: Evidence`، `sparse: Evidence`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `rrf_k: int`، `top_k: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `dense_sparse_fusion`, `rrf`, `deterministic`
- **Complexity class:** `O(N log N)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `ranking_quality`, `latency`

#### `retrieval/score-threshold`

- **ورودی‌ها (inputs):** `evidence: Evidence`
- **خروجی‌ها (outputs):** `evidence: Evidence`
- **Schema config:** `min_score: number`، `top_k: int`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `score_filtering`, `bounded_output`, `deterministic`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `precision_at_k`, `recall_at_k`, `latency`

### `transform` — 3 متد

- فایل schema: `rcag/stages/transform/schema.json` (نسخه `1`)

#### `transform/normalize`

- **ورودی‌ها (inputs):** `text: Text`
- **خروجی‌ها (outputs):** `value: Text`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `text_normalization`, `deterministic`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `content_preservation`, `latency`

#### `transform/prefix`

- **ورودی‌ها (inputs):** `text: Text`
- **خروجی‌ها (outputs):** `value: Text`
- **Schema config:** `prefix: str`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `text_transform`, `deterministic`, `local`
- **Complexity class:** `O(n)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `content_preservation`, `latency`

#### `transform/table-to-documents`

- **ورودی‌ها (inputs):** `tables: TableBatch`
- **خروجی‌ها (outputs):** `documents: DocumentBatch`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `table_serialization`, `provenance`, `deterministic`
- **Complexity class:** `O(rows*columns)`
- **Cost model:** `local_compute`
- **Data kinds:** `table`, `text`
- **Quality metrics:** `content_preservation`, `latency`

### `tree` — 1 متد

- فایل schema: `rcag/stages/tree/schema.json` (نسخه `1`)

#### `tree/raptor`

- **ورودی‌ها (inputs):** `documents: DocumentBatch`
- **خروجی‌ها (outputs):** `chunks: ChunkBatch`
- **Schema config:** `chunk_size: int`، `overlap: int`، `max_cluster_size: int`، `max_depth: int`، `summary_max_chars: int`، `require_abstractive: bool`
- **Config اجباری (required):** —
- **Concurrent:** `false`
- **Optional dependency:** —
- **Capabilities:** `tree_processing`, `recursive_embedding_clustering`, `summary_nodes`, `provenance`, `extractive_fallback`
- **Complexity class:** `model_dependent_recursive_clustering`
- **Cost model:** `embedding_plus_optional_generation`
- **Data kinds:** `text`, `tree`
- **Quality metrics:** `tree_integrity`, `summary_quality`, `retrieval_recall`, `latency`

### `verification` — 3 متد

- فایل schema: `rcag/stages/verification/schema.json` (نسخه `1`)

#### `verification/citation-membership`

- **ورودی‌ها (inputs):** `answer: Text`، `evidence: Evidence`
- **خروجی‌ها (outputs):** `assessment: JsonObject`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `citation_membership`, `deterministic`, `provenance_check`
- **Complexity class:** `O(a+e)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `citation_membership_accuracy`, `latency`

#### `verification/exact-quotes`

- **ورودی‌ها (inputs):** `answer: Text`، `evidence: Evidence`
- **خروجی‌ها (outputs):** `assessment: JsonObject`
- **Schema config:** — (بدون فیلد config)
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `exact_quote_check`, `deterministic`, `provenance_check`
- **Complexity class:** `O(a·e)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `quote_match_accuracy`, `latency`

#### `verification/lexical-support-heuristic`

- **ورودی‌ها (inputs):** `answer: Text`، `evidence: Evidence`
- **خروجی‌ها (outputs):** `assessment: JsonObject`
- **Schema config:** `min_overlap: number`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `claim_level_lexical_overlap`, `heuristic_only`, `deterministic`
- **Complexity class:** `O(a·e)`
- **Cost model:** `local_compute`
- **Data kinds:** `text`
- **Quality metrics:** `heuristic_coverage`, `latency`

## ۵) متدهای Opt-in مدل‌سازی (`modeling`)

این متدها جزو کاتالوگ built-in ۸۶تایی نیستند، فایل `schema.json` ندارند و با `built_in=False` تعریف شده‌اند.
برای فعال‌سازی باید صریحاً `register_modeling_methods(catalog)` صدا زده شود و کاتالوگ برگشتی به compiler/runtime داده شود.
فایل منبع: `rcag/stages/modeling/linear_regression.py`.

### `modeling/linear-regression-fit`

- **ورودی‌ها (inputs):** `train: TableBatch`
- **خروجی‌ها (outputs):** `model: TableBatch`
- **Schema config:** `target_column: str`، `id_column: str`، `feature_columns: str`، `fit_intercept: bool`، `standardize: bool`، `ridge_lambda: number (int|float)`، `validation_fraction: number (int|float)`، `seed: int`، `dataset_fingerprint: str`
- **Config اجباری (required):** `target_column`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `deterministic`, `local`, `numeric`, `supervised_modeling`, `tabular`
- **Complexity class:** `O(rows*features^2)`
- **Cost model:** `local_compute`
- **Data kinds:** `numeric`, `table`
- **Quality metrics:** `latency`, `mae`, `r2`, `rmse`
- **Built-in:** `false`

### `modeling/linear-regression-predict`

- **ورودی‌ها (inputs):** `model: TableBatch`، `test: TableBatch`
- **خروجی‌ها (outputs):** `predictions: TableBatch`
- **Schema config:** `clip_lower: number (int|float)`، `clip_upper: number (int|float)`
- **Config اجباری (required):** —
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `deterministic`, `inference`, `local`, `numeric`, `tabular`
- **Complexity class:** `O(rows*features)`
- **Cost model:** `local_compute`
- **Data kinds:** `numeric`, `table`
- **Quality metrics:** `contract_compliance`, `latency`
- **Built-in:** `false`

### `modeling/mean-baseline-fit`

- **ورودی‌ها (inputs):** `train: TableBatch`
- **خروجی‌ها (outputs):** `model: TableBatch`
- **Schema config:** `target_column: str`، `id_column: str`، `validation_fraction: number (int|float)`، `seed: int`، `dataset_fingerprint: str`
- **Config اجباری (required):** `target_column`
- **Concurrent:** `true`
- **Optional dependency:** —
- **Capabilities:** `baseline_model`, `deterministic`, `local`, `numeric`, `tabular`
- **Complexity class:** `O(rows)`
- **Cost model:** `local_compute`
- **Data kinds:** `numeric`, `table`
- **Quality metrics:** `latency`, `mae`, `r2`, `rmse`
- **Built-in:** `false`

> متد `linear-regression-predict` علاوه بر مدل، پورت `test` و خروجی `predictions` را می‌گیرد/برمی‌گرداند؛ همهٔ پورت‌ها از نوع `TableBatch` هستند.

## ۶) نکات تکمیلی

- پوشه‌های `rcag/stages/processing`، `rcag/stages/quality` و `rcag/stages/query` فایل `schema.json` ندارند و stage type ثبت‌شده در کاتالوگ نیستند؛ ماژول‌های helper/component درون‌ریپو هستند (TextCleaner، RegexPIIRedactor، DocumentStatsEnricher، SourceMetadataEnricher، EvidenceVerifier، BoundedAnswerRepair، NLI/Validation، NormalizeQueryTransformer، ExplicitSynonymExpander، KeywordQueryTransformer، decompose_query و ...).
- پوشهٔ `rcag/stages/modeling` نیز schema JSON ندارد و روش ثبت opt-in آن در بخش ۵ آمده است.
- `load_builtin_definitions()` هنگام بارگذاری بررسی می‌کند که `schema.json`ها با snapshot قدیمی `rcag/contracts/builtin_stage_methods.json` دقیقاً برابر باشند؛ بنابراین هر تغییر در schema باید در snapshot هم بازتاب یابد.
- ۱۶ متد خانوادهٔ `input` طبق طراحی پورت ورودی ندارند و ورودی‌شان از `StageContext.inputs` می‌آید؛ `literal/value` نیز تنها متد غیر `input` با پورت ورودی خالی است (مقدار ثابت را از `config.value` می‌سازد).

