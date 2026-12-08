# پایپ‌لاین دو‌مرحله‌ای SFT → GRPO برای خوداصلاحی کد (Qwen2.5-Coder-1.5B-Instruct، RTX 4060 با ۸GB)

برچسب‌ها: **[اجراشده]** = روی همین ماشین اجرا و نتیجه دیده شد؛ **[آزموده]** = تست خودکار سبز؛ **[اندازه‌گیری]** = عدد از اجرای واقعی؛ **[پیشنهاد]** = اجرا نشده.
«دو مرحله» در این سند یعنی SFT و GRPO. «دو نوبت» یعنی تولید اولیه y1 و اصلاح y2 درون هر trajectory. این دو جدا نگه داشته شده‌اند.

---
## ۱. تصمیم‌های معماری و فرضیات

| تصمیم | انتخاب | دلیل |
|---|---|---|
| مدل | **Instruct** (`Qwen2.5-Coder-1.5B-Instruct`) | قالب chat و گفتگوی دو‌نوبتی همان است که RL/ارزیابی استفاده می‌کند؛ Base باید قالب را از صفر یاد می‌گرفت |
| trajectory | `x → y1 ~ π(·\|x)` ؛ `f1 = Exec(y1, T_public)` ؛ `y2 ~ π(·\|x, y1, f1)` | state در نوبت ۲ = (x, y1, f1) و action = توکن‌های y2. f1 را **فقط اجرای واقعی** می‌سازد |
| نقش تست‌ها | **public** (در prompt و بازخورد) / **verify** (مخفی؛ پذیرش نمونهٔ SFT و پاداش RL) / **final** (validation برای انتخاب، test فقط یک‌بار) | final هرگز وارد prompt، انتخاب نمونه یا پاداش نمی‌شود |
| LoRA یا QLoRA | **LoRA** روی وزن bf16 | وزن‌ها ۳٫۱GB؛ QLoRA (bitsandbytes) نصب/آزموده نشده |
| واحد گروه GRPO | G پاسخ y1 برای هر x و K اصلاح برای هر y1؛ baseline مرحلهٔ ۲ مشروط به پیشوند | بخش ۵ |
| آموزش GRPO | هر دو نوبت با advantage و ماسک جدا؛ **نسخهٔ حداقلی** فقط y2 (`revision_only_delta_sign`) | در نسخهٔ حداقلی ادعای تخصیص اعتبار چندمرحله‌ای نمی‌شود |

فرض‌ها: ماشین ویندوز با Docker Desktop؛ بدون flash-attention (پس packing/padding-free نیست)؛ MBPP (۲–۳ تست به‌ازای مسئله) سیگنال خشن می‌دهد.
**امکان‌سنجی هر مرحله جدا (اندازه‌گیری):** SFT در ۸GB جا می‌شود؛ GRPO با همان تنظیمات الزاماً جا نمی‌شود (بخش ۶).

---
## ۲. ساختار پروژه و وابستگی‌ها

```
selfcorrect/  evaluator.py (قرارداد ارزیاب + بازخورد واقعی)  sandbox.py (Docker)  splits.py  mutate.py  sft_format.py
              rollout.py  advantages.py  trainer.py  arms.py  evaluation.py  report.py  audit.py  diagnostics.py  callbacks.py  data.py
scripts/      gen_sft_data.py  train_sft.py  vram_probe.py  run_pilot.py  eval_three_way.py  evaluate.py  signal_audit.py  exam2_*.py
tests/        ۹۱ تست  (evaluator, sandbox, splits, mutation, SFT masking, advantages, trainer, LoRA, ...)
data/         splits.json  sft_v1/train_sft.jsonl (+ rejected/report)
```
وابستگی‌های دقیق در [requirements.txt](requirements.txt): Python 3.14.0، torch 2.13.0+cu130، transformers 5.19.0، **trl 1.16.0**، peft 0.21.2، accelerate 1.15.0، datasets 5.1.0؛ Docker 29.8.2 با image `python:3.11-slim`.
APIهای استفاده‌شده با **سورس همان نسخهٔ TRL** تطبیق داده شد: `SFTConfig`/`SFTTrainer` (prompt-completion مکالمه‌ای، `completion_only_loss`)، `GRPOTrainer(rollout_func=..., env_mask)`، advantage با شکل (B,T) (`grpo_trainer.py` خط ۳۰۵۶–۳۰۵۹)، و `ref` adapter هنگام ادامهٔ یک PeftModel (خط ۴۷۸–۵۰۱). در transformers 5.19 به‌جای `warmup_ratio` از `warmup_steps` (float = نسبت) استفاده می‌شود.

---
## ۳. تولید دادهٔ SFT

**دیتاست و تقسیم [اجراشده].** `google-research-datasets/mbpp` پیکربندی `full`، **revision `4bb6404f…` (sha از HF)**. تقسیم بر اساس `task_id` و **پیش از تولید** ([splits.py](selfcorrect/splits.py)، ذخیره در `data/splits.json`): train رسمی (۳۷۴) → `train_sft` ‏(۱۹۳) / `train_rl` ‏(۱۸۱) با hash ‏sha256 بذر ۰؛ validation ‏۹۰؛ test ‏۵۰۰؛ prompt ‏۱۰ حذف. تست: همپوشانی صفر، قطعیت، ثابت‌بودن hash. محدودیت: تقسیم بر اساس شناسه است، نه شباهت معنایی.

**منبع کد اولیهٔ غلط** (هر دو در `initial_origin` ثبت می‌شوند):
1. **خطای طبیعی مدل** (۴ نمونه/مسئله، دمای ۰٫۸): فقط اگر کامل (بلوک کد بسته) باشد و تست public را **با خطای واقعی و اطلاعاتی** نگذراند. تصحیح: ابتدا ۴ تلاش خود مدل با بازخورد (فقط اگر همهٔ تست‌ها را بگذراند)، وگرنه **راه‌حل مرجع** (`--reference-fallback`، علامت‌گذاری‌شده).
2. **جهش کنترل‌شده** (AST تک‌نقطه‌ای: ‎+/−‎، مقایسه، and/or، ثابت ±۱): تصحیح = مرجع نرمال‌شده (ویرایش کم و تأییدشده).
**فیلتر خطای کم‌ارزش:** رد جهش‌هایی که public را می‌گذرانند، timeout، SyntaxError/NameError/ImportError؛ حذف تکراری‌ها؛ حداکثر ۲ جهش و ۲ خطای طبیعی به‌ازای مسئله.

**بازخورد واقعی.** runner داخل sandbox برای `assert A == B` که شکست می‌خورد، `A` را دوباره اجرا و `got X, expected Y` را گزارش می‌کند؛ مدل هیچ‌گاه بازخورد نمی‌نویسد. مثال واقعی: `AssertionError: got 1.570795, expected 1.5707963267948966`.

**اجرای ایزوله [اجراشده/آزموده].** [sandbox.py](selfcorrect/sandbox.py): کانتینر Docker با `--network none --read-only --cap-drop ALL --user nobody --memory 512m --cpus 1 --pids-limit 64`، tmpfs کوچک، supervisor داخل کانتینر که هر ارزیابی را در یک process group جدا اجرا و SIGKILL می‌کند. تست: شبکه بسته، فایل‌سیستم read-only، سقف حافظه، سقف تعداد پردازه، timeout، جعل خط نتیجه. **اندازه‌گیری:** latency هر ارزیابی ۰٫۰۶۷ s (نسخهٔ `docker exec` در هر بار ≈۱٫۸ s بود). محدودیت: container مرز امنیتی کامل نیست و tester و candidate در یک interpreter هستند.

**معیار پذیرش.** (الف) کد اولیه ≥۱ تست public را اطلاعاتی نگذراند؛ (ب) کد تصحیح‌شده **همهٔ** تست‌های public+verify را بگذراند؛ (ج) تصحیح ≠ اولیه؛ (د) طول ≤۱۰۲۴ توکن (**حذف، نه برش**).

**قابلیت‌ها:** resume (`.done` + شناسهٔ sha1 هر رکورد)، حذف تکراری، ثبت خطا (`.errors.jsonl`) و رد‌شده‌ها (`.rejected.jsonl`)، گزارش (`.report.json`).

**schema رکورد و نمونه:** در docstring [sft_format.py](selfcorrect/sft_format.py). نمونهٔ کامل (کوتاه‌شده) از اجرای واقعی:
```json
{"id":"a107ef471a514cb6","task_id":606,"split":"train_sft",
 "problem":"Write a function to convert degrees to radians.\nYour code should pass this test:\nassert radian_degree(90)==1.5707963267948966\n…",
 "initial_text":"To convert degrees to radians, … ```python\ndef radian_degree(degrees):\n    radians = degrees * (3.14159 / 180) …",
 "feedback":"0/1 public tests passed. Failing tests:\nassert radian_degree(90)==1.5707963267948966  ->  AssertionError: got 1.570795, expected 1.5707963267948966",
 "corrected_text":"```python\ndef radian_degree(degrees):\n    radians = degrees * (3.141592653589793 / 180)\n    return radians\n```",
 "initial_exec":{"public":{"passed":0,"total":1,"status":"ok"},"verify":{"passed":0,"total":2,"status":"ok"}},
 "corrected_exec":{"public":{"passed":1,"total":1,"status":"ok"},"verify":{"passed":2,"total":2,"status":"ok"}},
 "initial_origin":{"kind":"model_sample","model":"Qwen/Qwen2.5-Coder-1.5B-Instruct","temperature":0.8,"seed":0},
 "corrected_origin":{"kind":"self_rejection","tries":4},"n_tokens":407}
```
**قیف داده [اندازه‌گیری، ۱۹۲ مسئله]:** جهش: ۳۷۴ تلاش ← ۱۲۲ رد (public را می‌گذراند) + ۱۰ timeout ← **۲۴۲ پذیرفته**. طبیعی: ۷۶۸ نمونه ← ۴۲۰ درست روی public، ۵۰ ناقص/بدون کد، ۳۳ فیلتر دیگر ← **۱۸۴ پذیرفته**، که فقط **۲۰ (۱۱٪)** تصحیحشان را خود مدل ساخت و ۱۶۴ تای دیگر fallback مرجع‌اند (بازنویسی گسترده، نه ویرایش کم). مجموع **۴۲۶ نمونه از ۱۶۸ مسئله** (یک مسئله مرجع خراب داشت). «نرخ پذیرش ۱۰۰٪» بعد از فیلتر مراحل قبل است و معیار مناسبی نیست؛ قیف بالا معیار است.

**تبدیل به قالب آموزش.** `prompt = [user: مسئله][assistant: کد اولیه][user: بازخورد واقعی + دستور اصلاح]` و `completion = [assistant: کد اصلاح‌شده]` (قالب chat مدل). **loss فقط روی توکن‌های completion و <|im_end|> است** [آزموده با `SFTTrainer` واقعی و توکنایزر Qwen2.5: `tests/test_sft_masking.py`]: مسئله، کد اولیه و بازخورد همه context با label ‏−۱۰۰ هستند. TRL 1.16.0 این را در ستون `labels` می‌ریزد. هدف همیشه فقط بلوک کد است (کوتاه‌تر از خروجی‌های پرحرف؛ کم‌کردن truncation).

---
## ۴. SFT با TRL + LoRA [اجراشده]

تنظیمات ([train_sft.py](scripts/train_sft.py)): LoRA `r=16, alpha=32, dropout=0.05, target_modules="all-linear"`؛ bf16؛ gradient checkpointing؛ `max_length=1024` (حذف، بدون truncation)؛ بدون packing/padding-free؛ batch=1، grad-accum=16؛ optimizer `adamw_torch`؛ lr=1e-4، cosine، warmup ۵٪؛ ۳ epoch؛ EOS = `<|im_end|>` (پیش‌فرض توکنایزر)؛ validation = holdout ۸٪ **در سطح مسئله**. **مقادیر lr و epoch تنظیم‌نشده‌اند.**

**VRAM [اندازه‌گیری، `vram_probe.py` با شکل‌های ساختگی بدترین حالت]:** وزن+LoRA ۲٫۹۵GB. `1×1024`: peak ‏۵٫۰۷ allocated / ‏۵٫۶۹ reserved؛ `2×1024`: ‏۷٫۳۴ / ‏۸٫۲۵ (**reserved از ۸GB بیشتر شد؛ روی ویندوز به حافظهٔ مشترک سرریز می‌کند و کند می‌شود**)؛ `4×1024`: ‏۱۱٫۵۷ allocated (غیرعملی). پیش‌فرض: batch=1.
**اجرای واقعی [اندازه‌گیری]:** ۴۰۶ نمونهٔ آموزش + ۲۰ نمونهٔ validation، ۷۸ گام، ۱۰ دقیقه، peak ‏۳٫۹۷ allocated / ‏۶٫۶۵ reserved. `train_loss=0.118`. `eval_loss` طی epochها: `0.168` (epoch 1) → `0.174` (1.95) → `0.188` (2.91) → `0.189` (3). **کمینه در epoch ۱ است و بعد از آن بالا می‌رود (۲۰ نمونهٔ validation، پس نویزی)؛ adapter ذخیره‌شده مال epoch ۳ است، نه بهترین.** برای اجرای بعدی ۱–۲ epoch یا `load_best_model_at_end` پیشنهاد می‌شود.
اگر OOM شد: `--max-length 768`، سپس `--rank 8`، سپس `--batch 1` (پیش‌فرض)؛ `PYTORCH_ALLOC_CONF=expandable_segments:True` روی این ویندوز **اثر ندارد** (PyTorch هشدار می‌دهد).

**دستورها:** آموزش، ادامه از checkpoint (`--resume`)، ذخیره (`runs/sft_v1/adapter`)، ارزیابی روی validation: در بخش ۷.

**ورود به GRPO:** `PeftModel.from_pretrained(base, sft_adapter, is_trainable=True)` سپس GRPO **بدون** `peft_config`؛ با `beta>0` خود TRL یک نسخهٔ منجمد `ref` از adapter می‌سازد، پس KL به **سیاست SFT** لنگر می‌شود نه مدل پایه (`run_pilot.py --init-adapter`) [اجراشده در smoke]. ملزومات: همان base و همان tokenizer/chat template؛ peft ≥ ۰٫۲۰؛ adapter با `is_trainable=True`. هنگام ذخیره، پوشهٔ `ref/` هم می‌آید و ارزیابی فقط `default` را می‌خواند. ادغام (merge) لازم نشد (۳GB دیسک صرفه‌جویی).

---
## ۵. GRPO با پاداش دلتا و تخصیص اعتبار

**نمادها:** `R(y) ∈ [0,1]` = نسبت تست‌های verify که y می‌گذراند (کد بدون بلوک کامل، SyntaxError، timeout ⇒ R=۰؛ خطای زیرساخت ⇒ NaN و نمونه حذف می‌شود).
`ΔR = R(y2) − R(y1) ∈ [−1, 1]`.
پاداش مرحلهٔ ۲: `r2 = R(y2) + α·D(R(y2),R(y1)) − c_len·len(y2)/L` با `D = ΔR` (خطی) یا `sign(ΔR)`. پاداش مرحلهٔ ۱: `r1 = R(y1)` (+ وزن اختیاری `w·mean R(y2)`).
**چهار حالت [آزموده، `tests/test_advantages.py`]:** غلط→درست: `ΔR=+1`؛ غلط→غلط با بهبود جزئی (۰→۰٫۵): `ΔR=+0٫۵` (خطی، رتبه بین بدون‌تغییر و اصلاح کامل) یا `sign=+1`؛ درست→درست: `۰`؛ درست→غلط: `−1`.
**اجزای پاداش جدا لاگ می‌شوند:** `reward_component/{correctness,delta_term,length_cost}`، و نرخ `status{1,2}/{no_code,truncated,syntax_error,timeout,load_error}`. **پاداش قالب وجود ندارد**؛ پاسخ بدون بلوک کد فقط R=۰ می‌گیرد، پس قالب هرگز بر صحت غلبه نمی‌کند. وقتی `α<1`، جملهٔ ΔR نمی‌تواند صحت را بپوشاند.

**چرا ΔR به‌تنهایی برای آموزش مشترک مشکل دارد [آزموده، جبری]:** اگر `R_traj = R(y2)+αΔR = (1+α)R(y2) − αR(y1)` یک اسکالر برای همهٔ توکن‌ها باشد، برای `R(y2)` ثابت، پاداش با کم‌شدن `R(y1)` **بیشتر** می‌شود، پس خراب‌کردن y1 و اصلاحش از y1 درست سودآورتر است (`test_naive_trajectory_level_delta_rewards_a_weak_first_answer`). راه‌حل اینجا: advantage جدا — توکن‌های y1 فقط از `R(y1)` (و در `mars/mers` از پاداش بازنگرانه)، توکن‌های y2 از `r2`. **این تضمین نظری نیست:** اشتراک پارامتر، y1 به‌عنوان کاوشگر و گروه بدون واریانس همچنان انگیزه‌های غیرمستقیم می‌سازند؛ باید با `sandbagging_probe` و روند `R(y1)` روی checkpoint واقعی سنجیده شوند (انجام نشده).

**اثر ثابت‌بودن `R_before` در گروه [آزموده]:** با baseline هر پیشوند (K اصلاح از یک y1)، `R(y1)` در گروه ثابت است ⇒ با مرکزسازی درون‌گروهی حذف می‌شود و ضریب `(1+α)` را تقسیم بر انحراف معیار جذب می‌کند. نتیجه: **ΔR خطی سیگنال متفاوتی نمی‌سازد** (`test_linear_delta_has_no_effect_with_per_prefix_baseline`). اثر مستقل ΔR فقط با (الف) baseline مشترک، (ب) `D=sign`، یا (ج) رساندن اعتبار به y1 ممکن است. بنابراین ablation «پاداش نهایی در برابر دلتا» باید این سه را از هم جدا کند.
**گروه‌ها:** `per_prefix` (K اصلاح هر y1؛ نااریب برای توکن‌های y2) یا `pooled` (مقایسهٔ y2 با پیشوندهای متفاوت، زمینهٔ آسان را به اصلاح نسبت می‌دهد). با K=۱ باید `pooled` گذاشت.
**گروه‌های مرزی [آزموده]:** پاداش یکسان یا `std≤1e-6` ⇒ advantage دقیقاً ۰ (نه eps‑تقویت‌شده)؛ NaN حذف؛ کمتر از ۲ عضو ⇒ ۰؛ timeout/SyntaxError/ناقص ⇒ R=۰ (یا حذف با `truncated_policy=exclude`).

**چه چیزی با `GRPOTrainer` استاندارد ممکن است و چه چیزی نه:**
| بخش | وضعیت |
|---|---|
| پاداش نتیجه‌محور تک‌نوبتی با `reward_funcs` | استاندارد |
| دو نوبت + یک advantage اسکالر برای کل مسیر | احتمالاً با `environment_factory`/tools؛ آزموده نشد |
| advantage جدا برای y1 و y2، K اصلاح به‌ازای هر y1، ماسک بازخورد | **سفارشی**: `rollout_func` (تولید + `env_mask`) و زیرکلاس `_generate_and_score_completions` که advantage (B,T) می‌سازد |
| ماسک loss: توکن‌های prompt، بازخورد محیط، padding | بازخورد با `env_mask=0` از loss خارج است؛ نسخهٔ تکراری y1 (k>0) هم ماسک می‌شود [آزموده با loss واقعی TRL] |
صرف تعریف یک reward callback تخصیص اعتبار مرحله‌ای نیست؛ چون advantage در پایه (B,) است. **کد Trainer قبلی شما در اختیار من نبود و بازبینی نشد**؛ این یک پیاده‌سازی مرجع است و نقاط اتصال برای بازبینی بعدی: `rollout_func`، `env_mask`، بازنویسی `_generate_and_score_completions` (متد خصوصی؛ فقط TRL 1.16.0)، و نیاز به پین‌بودن نسخه.
**نسخهٔ حداقلی** (`train_first_turn=False`): y1 فقط context است؛ ماسک loss و advantage برای y1 صفر؛ هیچ ادعای تخصیص اعتبار نمی‌شود [آزموده].
**تست‌های هدفمند (همه سبز):** علامت ΔR، گروه‌بندی و جای advantage، هم‌ترازی توکن/ماسک با forward کامل، فرمول بسته loss از `_compute_loss` واقعی TRL (advantage روی بازخورد/padding ⇒ loss=۰)، جهش‌آزمایی (سه جهش عمدی همه تست‌ها را قرمز کردند)، LoRA، revision-only.

---
## ۶. دستورهای اجرا

```powershell
cd selfcorrect-grpo
$env:HF_HOME=".\hf_cache"; $env:TRL_EXPERIMENTAL_SILENCE="1"
.\.venv\Scripts\python.exe -m pytest tests -q --basetemp=.\.pt
```
**smoke (بدون GPU یا کوتاه):**
```powershell
.\.venv\Scripts\python.exe scripts/gen_sft_data.py --no-model --n-problems 20 --out data/smoke_mut --sandbox docker
.\.venv\Scripts\python.exe scripts/vram_probe.py --configs 1x1024 2x1024
.\.venv\Scripts\python.exe scripts/train_sft.py --train data/smoke_model/train_sft.jsonl --out runs/sft_smoke --max-steps 4 --grad-accum 2 --smoke
.\.venv\Scripts\python.exe scripts/run_pilot.py --arm delta_sign --init-adapter runs/sft_smoke/adapter --train-n 16 --max-steps 2 --microbatch 2 --out-root runs/grpo_smoke
```
**آموزش کامل:**
```powershell
.\.venv\Scripts\python.exe scripts/gen_sft_data.py --split train_sft --out data/sft_v1 --reference-fallback
.\.venv\Scripts\python.exe scripts/train_sft.py --train data/sft_v1/train_sft.jsonl --out runs/sft_v1 --epochs 3 [--resume]
.\.venv\Scripts\python.exe scripts/run_pilot.py --arm delta_sign --seed 0 --init-adapter runs/sft_v1/adapter --out-root runs/grpo_v1
.\.venv\Scripts\python.exe scripts/eval_three_way.py --split validation --n 90 --state base=none --state sft=runs/sft_v1/adapter --state sft_grpo=runs/grpo_v1/delta_sign_s0 --out runs/eval3
```
**VRAM GRPO [اندازه‌گیری، ۲ گام، adapter SFT-smoke]:** با `microbatch=4` (همهٔ سطرهای یک مسئله در یک pass): peak ‏**۶٫۵۳ allocated / ‏۸٫۴۳ reserved** (reserved از ۸GB بیشتر، سرریز به حافظهٔ مشترک)؛ با `microbatch=2`: ‏**۴٫۸۱ / ‏۶٫۶۲**. فقط ۲ گام اندازه‌گیری شد، پس بدترین حالت تضمین نیست. پیکربندی پیش‌فرض `microbatch=2`. **GRPO با SFT واقعی و تعداد گام کافی اجرا نشده است.**

---
## ۷. پروتکل ارزیابی، معیار پذیرش و محدودیت‌ها

**سه حالت با پروتکل یکسان** ([eval_three_way.py](scripts/eval_three_way.py)): `base`، `sft`، `sft_grpo`. یکسان: مسائل، seed، دما ۰٫۲، `max_new=256`، **یک نوبت اصلاح**، بازخورد = فقط تست public با اجرای واقعی، همان ارزیاب، همان بودجهٔ resampling (۲ نمونه). گزارش: `acc1`، `acc2`، **fix-rate** (درست‌شدن غلط‌های اولیه)، **break-rate** (خراب‌شدن درست‌های اولیه) با CI بوت‌استرپ، توکن تولیدی به‌ازای مسئله، زمان، peak VRAM. تست نهایی فقط یک‌بار و بعد از انتخاب روی validation.
**ablation [پیاده‌سازی شده؛ اجرا نشده]:** `final_only` در برابر `separate_outcome` در برابر `delta_sign`/`delta_pooled` (اثر پاداش دلتا)؛ `naive_delta` (کنترل خرابکاری) در برابر `delta_sign` (اعتبار مرحله‌ای)؛ `revision_only_delta_sign`؛ `mars`/`mers` (baseline های MURPHY).
**معیار پذیرش پیشنهادی [پیشنهاد]:** SFT پذیرفته شود اگر fix-rate روی validation بالاتر از base باشد (CI جدا از صفر) بدون افزایش break-rate؛ GRPO پذیرفته شود اگر نسبت به SFT و نسبت به resampling هم‌بودجه بهتر باشد، `R(y1)` در طول آموزش افت نکند و پروب خرابکاری هشدار ندهد.

**نتایج ارزیابی SFT (اندازه‌گیری، ۳۰ مسئلهٔ validation، یک seed):** | state | n | acc1 | acc2 | fix-rate | break-rate | resample@2 | توکن تولیدی/مسئله | peak VRAM تخصیص/رزرو (GB) | زمان (s) |
|---|---|---|---|---|---|---|---|---|---|
| base | 30 | 0.467 [0.30, 0.67] | 0.500 [0.33, 0.70] | 0.062 [0.00, 0.20] | 0.000 | 0.533 | 196 | 3.54 / 6.30 | 382 |
| sft | 30 | 0.667 [0.50, 0.83] | 0.700 [0.53, 0.87] | 0.100 [0.00, 0.33] | 0.000 | 0.600 | 128 | 3.71 / 5.05 | 421 |

**تفسیر محتاطانه:** `acc1` بعد از SFT بالا رفته (۰٫۴۷→۰٫۶۷) و `acc2` هم همراهش؛ اما **توان اصلاح بهتر نشده**: در هر دو حالت فقط **۱ مسئله** از ۳۰ از غلط به درست رفته (`wrong_to_right = 0.033`). fix-rate بالاتر (۰٫۱۰ در برابر ۰٫۰۶) فقط به‌خاطر کوچک‌شدن مخرج (۱۰ غلط در برابر ۱۶) است. افزایش `acc1` احتمالاً از یادگیری سبک/قرارداد MBPP و پاسخ کوتاه‌تر (۱۲۸ در برابر ۱۹۶ توکن؛ truncation کمتر) می‌آید، نه خوداصلاحی، و این فرضیه آزموده نشد. CIها روی هم می‌افتند (n=۳۰، یک seed). پس: SFT **اثر مثبت روی دقت پاسخ اولیه** دارد، و **شواهدی برای بهبود اصلاح ندارد**.

**محدودیت‌های باقی‌مانده:** (۱) GRPO کامل و سه‌حالتی اجرا نشده؛ (۲) ۳۰ مسئله و ρ خشن MBPP ⇒ CIها عریض؛ (۳) ۸۹٪ نمونه‌های طبیعیِ SFT تصحیح مرجع دارند، یعنی بازنویسی گسترده نه اصلاح کم‌ویرایش؛ (۴) آلودگی MBPP در پیش‌آموزش قابل رد نیست؛ (۵) sandbox مرز امنیتی کامل نیست؛ (۶) روی ویندوز مصرف GPU بیش از ۸GB به حافظهٔ مشترک سیستم سرریز می‌کند و کند می‌شود؛ (۷) lr/epoch/α/G/K تنظیم نشده‌اند؛ (۸) QLoRA، vLLM، packing آزموده نشد؛ (۹) `_generate_and_score_completions` متد داخلی TRL است.


---
## تصحیح بعدی (۲۰۲۶-۱۰-۲۴): ارزیابی ۹۰ مسئله‌ای جایگزین اعداد ۳۰ مسئله‌ای

روی **۹۰ مسئلهٔ validation** (همان پروتکل) برتری SFT دیده نشد: `acc1` برای base و SFT هر دو **۰٫۵۲۲** است و `acc2` برای SFT ‏۰٫۵۱۱ (base ‏۰٫۵۴۴). نتیجهٔ «۰٫۴۷ → ۰٫۶۷» در بخش بالا نویز نمونهٔ ۳۰ تایی بود؛ **به آن استناد نشود.** جدول کامل پنج حالت (base، SFT، `final_only`، `delta_sign`، `naive_delta`) در `runs/eval_screen/table.md` و در گزارش فاز C است.


---
## نتیجهٔ مجموعهٔ ثابت پاسخ‌های غلط (۲۰۲۶-۱۰-۲۹، ۱۵۷ مورد از ۸۰ مسئلهٔ validation، nan=۰ برای هر پنج حالت)

fix روی ۱۰۵ پاسخ غلط با بازخورد اطلاعاتی / break روی ۴۰ پاسخ درست (دمای ۰٫۲): base ‏۴/۱۰۵ و ۱/۴۰؛ SFT ‏۱۴/۱۰۵ و **۹/۴۰**؛ `final_only` ‏۸/۱۰۵ و ۱/۴۰؛ `delta_sign` ‏۸/۱۰۵ و ۱/۴۰؛ `naive_delta` ‏۱۱/۱۰۵ و ۰/۴۰ (fix@4: ۱۱، ۳۲، ۱۰، ۱۲، ۱۹ از ۱۰۵).
- SFT هم fix را بالا برد (p=۰٫۰۰۲ در برابر base) و هم break را (۹ در برابر ۱، p=۰٫۰۲۱).
- GRPO از adapter SFT، breakها را تقریباً صفر کرد (۰–۱ از ۴۰؛ p=۰٫۰۰۴ تا ۰٫۰۲۱ در برابر SFT) و بخشی از fix را نگه داشت.
- `delta_sign` و `final_only` یکسان‌اند (۲ در برابر ۲ مورد ناهمسان، p=۱٫۰): پاداش دلتا با اعتبار مرحله‌ای چیزی بیش از پاداش نهایی اضافه نکرد. `naive_delta` اسماً بهتر است ولی در برابر `final_only` معنی‌دار نیست (۵ در برابر ۲، p=۰٫۴۵).
- هشدار: موارد خوشه‌ای‌اند (fixها از ۶ تا ۱۱ مسئلهٔ متمایز)، چند آزمون، یک seed، ۴۰ گام ⇒ p-valueها خوش‌بینانه. نتیجهٔ قبلی سه بازوی GRPO با «۰ از ۱۰۵» **نامعتبر** بود (Docker خاموش بود و نمره‌ها NaN شدند) و کنار گذاشته شد.


---
## نتیجهٔ نهایی HumanEval + MBPP (۲۰۲۶-۱۱-۱۱): نول

مجموعهٔ ثابت دوم از HumanEval (۱۶۰ مسئلهٔ تازه؛ `selfcorrect/humaneval.py`، پروتکل در `PREREG_HUMANEVAL.md`) و مجموعهٔ MBPP با هم، ۱۱ حالت، ۳ seed آموزش. طبق قاعدهٔ پیش‌ثبت‌شده **هیچ‌یک از `delta_sign` و `naive_delta` سیگنال نمی‌دهند**: اختلاف fix در برابر `final_only` ‏+۰٫۰۲۵ و ‏+۰٫۰۳۰ است ولی بازهٔ cluster+seed صفر را می‌پوشاند؛ `naive_delta` علاوه بر آن break بیشتر دارد (ADVERSE). جزئیات و عددها در پایان `PLAN_GRPO.md` و `runs/report_pooled.txt`.

پیامد برای طراحی: سهم قابل‌دفاع مقاله تحلیلی است (ΔR خطی با baseline هر پیشوند سیگنال y2 اضافه نمی‌کند؛ ΔR در سطح مسیر خرابکاری را پاداش می‌دهد) به‌علاوهٔ مبادلهٔ fix/break در SFT و حذف breakها توسط GRPO بعد از SFT. ادعای «پاداش دلتا خوداصلاحی را بهتر می‌کند» با این شواهد پشتیبانی نمی‌شود.
