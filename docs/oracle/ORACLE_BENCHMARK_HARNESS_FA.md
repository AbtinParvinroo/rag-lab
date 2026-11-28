# RCAG Oracle 2.8.5 — Capability Metadata و Benchmark Harness

## هدف

در نسخهٔ 2.8.5، Oracle از فهرست Methodهای قراردادی به یک مسیر اندازه‌گیری کنترل‌شده نزدیک‌تر شده است. این نسخه دو مسیر را جدا نگه می‌دارد:

1. **حذف قطعی:** Contract، Capabilityهای صریح، وابستگی‌ها، سیاست‌ها و بودجه‌های معتبر، گزینه‌های ناسازگار را با دلیل حذف می‌کنند.
2. **Benchmark تجربی:** فقط پردازشگرهای مورداعتماد ثبت‌شده در `StageCatalog` اجرا می‌شوند. خروجی هر اجرا با پورت‌ها و Contractهای اعلام‌شده اعتبارسنجی و زمان اجرا اندازه‌گیری می‌شود.

## متادیتای هر Stage/Method

فایل `rcag/contracts/builtin_stage_methods.json` برای هر ۳۴ ترکیب داخلی دارای این اطلاعات است:

- `capabilities`: قابلیت‌های اعلام‌شدهٔ روش؛ این فهرست از نام Method حدس زده نمی‌شود.
- `complexity_class`: برآورد مهندسی/ردهٔ پیچیدگی، نه اثبات رسمی Big-O.
- `cost_model`: نوع مدل هزینه، مانند `local_compute`، `provider_metered` یا `index_backend`.
- `data_kinds`: خانواده‌های دادهٔ مورد پشتیبانی.
- `quality_metrics`: معیارهای مناسب برای ارزیابی آن روش.

دادهٔ متادیتا راهنمای انتخاب است و جای Benchmark واقعی را نمی‌گیرد. برای Method سفارشی، مقادیر پیش‌فرض `unknown` هستند و قابلیت خالی به‌عنوان قابلیت پشتیبانی‌شده تلقی نمی‌شود.

## فهرست Methodها

```bash
rcag oracle-catalog
rcag oracle-catalog --stage-type chunking --output chunking-catalog.json
```

خروجی شامل پورت‌ها، Contract Version، Capabilityها، ردهٔ پیچیدگی، مدل هزینه، انواع داده، معیارهای کیفیت، وابستگی اختیاری و وضعیت concurrency است.

## Benchmark از CLI

CLI می‌تواند Fixtureهای JSON را به Contractهای مجاز داخلی تبدیل کند و روش‌های محلی مناسب را اجرا کند:

```bash
rcag oracle-benchmark transform \
  --profile-json examples/oracle/transform_profile.json \
  --cases-json examples/oracle/transform_cases.json \
  --candidate transform/normalize \
  --repeats 5 --warmups 1 \
  --output transform-benchmark-report.json
```

CLI به‌صورت پیش‌فرض **فقط زمان اجرا و صحت Contract خروجی** را اندازه می‌گیرد. چون به آن ارزیاب کیفیت، مدل هزینه، پیچیدگی و Evolution نداده‌ایم، نتیجه باید `measured_partial` باشد و وارد رتبه‌بندی نهایی نشود. این رفتار عمدی است تا معیار ساختگی تولید نشود.

برای ورودی‌های پیچیده مانند `IndexHandle`، Agent یا پردازشگرهایی که به RAGPipeline/مدل/Backend تزریق‌شده نیاز دارند، از API پایتون و `context_factory` استفاده کنید؛ CLI از JSON غیرقابل‌اعتماد برای ساخت Handle یا شیء اجرایی استفاده نمی‌کند.

## Benchmark کامل از Python

```python
from rcag.oracle import InputProfile, StageOracle
from rcag.oracle_benchmark import BenchmarkCase, StageBenchmarkHarness


def quality(candidate, case, output):
    # معیار پروژه را صریح تعریف کنید؛ این مثال فقط تطبیق خروجی Fixture است.
    return 1.0 if output == case.expected_output else 0.0


def cost_per_1k(candidate, case, output, elapsed_ms):
    # از صورت‌حساب Provider یا مدل هزینهٔ مستند استفاده کنید.
    # برای مثال واقعی، مقدار را از دادهٔ معتبر محاسبه کنید.
    return documented_cost_estimator(candidate, case, output, elapsed_ms)


def complexity(candidate, case, output):
    # به روش مستند و متناسب با Stage، امتیاز نرمال‌شدهٔ پیچیدگی را بدهید.
    return project_complexity_evaluator(candidate, case, output)


def evolution(candidate, case, output):
    # مثلاً بهبود نسبت به baseline روی مجموعهٔ Regression ثابت.
    return regression_improvement_evaluator(candidate, case, output)

harness = StageBenchmarkHarness(
    StageOracle(), repeats=5, warmups=1,
    quality_evaluator=quality,
    cost_evaluator=cost_per_1k,
    complexity_evaluator=complexity,
    evolution_evaluator=evolution,
)
report = harness.run(
    "transform",
    InputProfile(contract="Text", input_ports={"text": "Text"}),
    [BenchmarkCase(
        case_id="normalization-1",
        input_ports={"text": "  RCAG   Oracle  "},
        expected_output={"value": "RCAG Oracle"},
        dataset_fingerprint="sha256:<real-dataset-fingerprint>",
    )],
    candidate_ids=["transform/normalize"],
)
print(report.to_dict())
```

در این مثال `documented_cost_estimator`، `project_complexity_evaluator` و `regression_improvement_evaluator` باید توسط پروژه تعریف شوند؛ آن‌ها API داخلی RCAG نیستند. نمونهٔ کد، قرارداد اتصال را نشان می‌دهد، نه ارزیاب آماده.

## تفسیر معیارها

- `latency_median_ms` برای گزارش زمان معمول است.
- `latency_p95_ms` برای مقایسه با سقف تأخیر استفاده می‌شود، اگر موجود باشد.
- `quality` باید از معیار پروژه و دادهٔ مرجع معتبر بیاید.
- `cost_per_1k` باید از مصرف واقعی Provider یا مدل هزینهٔ مستند بیاید؛ زمان CPU به‌تنهایی هزینهٔ صفر معنی نمی‌دهد.
- `complexity_score` باید از روش صریح و مستند به دست آید؛ برچسب `complexity_class` به‌تنهایی عدد را تعیین نمی‌کند.
- `evolution_score` باید بر اساس مقایسه با baseline یا ارزیابی نسخه‌ای باشد؛ Oracle خودش سیستم را آموزش نمی‌دهد.

اگر هر یک از چهار ارزیاب کیفیت، هزینه، پیچیدگی یا Evolution موجود نباشد، نتیجه `measured_partial` می‌شود. زمان و صحت Contract ثبت می‌شوند، ولی امتیاز نهایی ساخته نمی‌شود.

## سیاست امنیتی Benchmark

- فقط Processor ثبت‌شده و مورداعتماد اجرا می‌شود؛ YAML/JSON نمی‌تواند کد Python معرفی کند.
- Methodهای دارای `remote_endpoint` بدون `allow_remote=True` اجرا نمی‌شوند.
- Methodهای دارای `side_effecting` بدون `allow_side_effects=True` اجرا نمی‌شوند.
- ورودی‌ها برای هر اجرای اندازه‌گیری‌شده `deepcopy` می‌شوند؛ اگر نوع داده قابل کپی نباشد، اجرای Benchmark با خطای صریح ثبت می‌شود.
- ارزیاب‌های Python کد مورداعتماد اجراکننده محسوب می‌شوند؛ از Plugin ناشناس برای این Callbackها استفاده نکنید.
- شکست یک Candidate گزارش می‌شود و Candidate ناموفق رتبهٔ معتبر نمی‌گیرد.

## محدودیت‌های این نسخه

- زمان‌سنجی داخل Process محلی است؛ Benchmark توزیع‌شده، CPU/GPU profiler و اندازه‌گیری جامع حافظه وجود ندارد.
- ردهٔ پیچیدگی متادیتای مهندسی است و به‌صورت خودکار از کد اثبات نمی‌شود.
- CLI برای Contractهای پیچیدهٔ نیازمند Runtime تزریق‌شده مناسب نیست؛ برای آن‌ها از API پایتون استفاده شود.
- امتیازهای چندمعیاره نسبی به مجموعهٔ Candidateهای دارای Observation معتبر هستند. در معیارهای مساوی، Utility خنثی ۰٫۵ استفاده می‌شود تا یک Candidate تنها به‌طور مصنوعی امتیاز کامل نگیرد.
- تست‌های FAISS و Qdrant به‌دلیل نصب‌نبودن وابستگی‌ها Skip می‌شوند؛ Windows و Docker در محیط این انتشار اجرا نشده‌اند.
