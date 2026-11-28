# RCAG 2.8.7 — Oracle ترکیب کامل Pipeline

## هدف

`PipelineOracle` ترکیب‌های Stage/Method را روی Catalog واقعی بررسی می‌کند. ابتدا محدودیت‌های قطعی و سازگاری Contractها را اعمال می‌کند، سپس فقط ترکیب‌های کامل و سازگار را می‌پذیرد. رتبه‌بندی فقط برای ترکیب‌هایی انجام می‌شود که Observation انتهابه‌انتها و قابل‌بازتولید دارند.

## تفاوت Profile با Wiring

`InputProfile` فقط واقعیت‌های داده و قیود پروژه را توصیف می‌کند: نوع داده، حساسیت، اجرای محلی، قابلیت‌های لازم، وابستگی‌ها و بودجه‌ها. این شیء **اتصال پورت‌ها را تعریف نمی‌کند**.

ورودی خارجی هر Stage باید صریحاً در `PipelineStageSlot.external_inputs` با `PortContract` نسخه‌دار معرفی شود. اتصال Stageها فقط با `PipelineEdge(source_stage, source_port, target_stage, target_port)` تعریف می‌شود. هر پورت ورودی اجباری باید دقیقاً یک منبع داشته باشد: یا ورودی خارجی، یا یک Edge. اتصال چند Edge به یک پورت رد می‌شود.

## مثال Python

```python
from rcag import (
    InputProfile, PortContract, PipelineStageSlot, PipelineEdge,
    PipelineBlueprint, PipelineOracle,
)

blueprint = PipelineBlueprint(
    pipeline_id="text_normalization_demo",
    slots=(
        PipelineStageSlot(
            slot_id="normalizer",
            stage_type="transform",
            profile=InputProfile(contract="Text", data_kind="text", requires_local=True),
            external_inputs={"text": PortContract("Text", version="1")},
        ),
    ),
    edges=(),
)
report = PipelineOracle().plan(blueprint)
print(report.to_dict())
```

## CLI

```bash
rcag oracle-pipeline examples/oracle/pipeline_blueprint.json \
  --max-combinations 5000 \
  --max-search-nodes 100000 \
  --output pipeline-oracle-report.json
```

گزارش شامل شناسهٔ ترکیب، Method انتخاب‌شده برای هر Stage، ترکیب‌های سازگار، علت حذف گزینه‌ها، تعداد گره‌های جست‌وجو و وضعیت `truncated` است. شناسهٔ ترکیب به Pipeline ID، توپولوژی، Methodها و نسخه‌ها، Contractهای پورت، Profileها و ورودی‌های خارجی وابسته است؛ تغییر این موارد شناسه را عوض می‌کند.

## جست‌وجو و محدودیت‌ها

- ترتیب جست‌وجو قطعی است؛ گراف چرخه‌دار، پورت ناموجود، پورت ورودی بی‌منبع، چند Edge روی یک ورودی و ناسازگاری Contract رد می‌شوند.
- `max_combinations` و `max_search_nodes` از رشد نمایی بی‌مهار جست‌وجو جلوگیری می‌کنند. `truncated=true` یعنی فضای جست‌وجو کامل پیمایش نشده؛ نبود این علامت به معنی پیمایش کامل فضای تعریف‌شده است. اگر فهرست دلایل حذف به سقف `max_exclusions` برسد، `exclusions_truncated=true` گزارش می‌شود تا ناقص‌بودن Diagnostics پنهان نماند.
- پیچیدگی بدترین حالت با تعداد Stageها نمایی است: اگر Stage شمارهٔ i تعداد kᵢ روش قابل قبول داشته باشد، تعداد تخصیص‌های خام برابر حاصل‌ضرب kᵢهاست. Pruning در هر مرحله شاخه‌های ناسازگار را زودتر حذف می‌کند. حافظه متناسب با ترکیب‌های نگه‌داری‌شده و فهرست محدود تشخیص‌های حذف رشد می‌کند.
- این فاز جست‌وجوی Grid برای پارامترهای Config را انجام نمی‌دهد؛ هر Method با Config پیش‌فرض یا Config تعیین‌شده در لایهٔ اجرا باید جداگانه آزمایش شود.

## رتبه‌بندی ترکیب کامل

`PipelineBenchmarkObservation` باید شامل `combination_id` دقیق، کیفیت، زمان، هزینه، امتیاز پیچیدگی، امتیاز Evolution، تعداد نمونه، Fingerprint داده و Config و منشأ هر معیار باشد. تمام Observationهای یک مقایسه باید Dataset Fingerprint، منشأ ارزیاب‌ها و محیط اجرا یکسان داشته باشند تا مقایسه منصفانه بماند.

`rank_with_runner(blueprint, callback)` فقط Callback مورداعتماد Python را برای ترکیب‌های سازگار فراخوانی می‌کند. Callback باید واقعاً کل Pipeline را اجرا کند و Observation با شناسهٔ همان ترکیب برگرداند. YAML/JSON به‌تنهایی اجازهٔ اجرای کد ناشناس نمی‌دهد. خطای Runner یا شناسهٔ نامنطبق پنهان نمی‌شود. اگر معیارهای واقعی در دسترس نباشند، ترکیب سازگار باقی می‌ماند ولی امتیاز نمی‌گیرد.

امتیاز نسبی است: کیفیت و Evolution بیشتر بهترند؛ زمان، هزینه و پیچیدگی کمتر بهترند. ردهٔ `O(n)` در Catalog یک برآورد مهندسی است، نه اثبات رسمی Big-O. امتیاز Evolution نیز باید توسط Regression/Evaluation واقعی تولید شود و از نام Method یا نسخهٔ آن حدس زده نمی‌شود.

## محدودیت‌های فعلی

- Benchmark انتهابه‌انتها به Runner مورداعتماد پروژه نیاز دارد؛ Oracle هنوز Configها را به‌صورت خودکار جست‌وجو نمی‌کند.
- Remote/distributed execution، Windows، Docker و ادغام زنده با Providerهای خارجی در این محیط تأیید نشده‌اند.
- رتبه‌بندی چندمعیاره تضمین مطلق کیفیت نیست؛ نتیجه فقط به Dataset، Config، محیط و پروتکل ارزیابی ثبت‌شده قابل تعمیم است.
