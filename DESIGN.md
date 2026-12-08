# آموزش دومرحله‌ای خوداصلاحی با GRPO در TRL — طراحی، معادلات، محدودیت‌ها

وضعیت: پیاده‌سازی مرجع، آزموده‌شده روی CPU با مدل تصادفی کوچک. **هیچ شواهدی دربارهٔ بهبود خوداصلاحی مدل واقعی وجود ندارد.**

## ۰. راستی‌آزمایی محیط

| مورد | نتیجه | منبع |
|---|---|---|
| TRL v1.16.0 وجود دارد | بله؛ آخرین نسخهٔ PyPI، نصب و import شد | `pip index versions trl`، `pip install trl==1.16.0` |
| `GRPOTrainer(rollout_func=...)` | هست؛ فراخوانی `rollout_func(prompts, trainer)` | سورس `grpo_trainer.py` خط ۲۲۱۰ |
| `env_mask` از `rollout_func` | به `tool_mask` تبدیل می‌شود؛ `loss_mask = completion_mask * tool_mask` | خط‌های ۲۲۷۲، ۲۴۹۷، ۳۰۲۷ |
| Advantage با شکل (B,T) | در `_compute_loss` پشتیبانی می‌شود ("to support subclasses that provide advantages with shape (B, T)") | خط‌های ۳۰۵۶–۳۰۵۹ |
| وابستگی‌ها | `transformers>=4.56.2`, `accelerate>=1.10.1`, `datasets>=4.7.0` (METADATA) | wheel رسمی |
| نسخه‌های آزموده | transformers 5.19.0، torch 2.13.0+cpu، accelerate 1.15.0، datasets 5.1.0، Python 3.14.0 | `requirements.txt` |

`_generate_and_score_completions` متد داخلی (خصوصی) TRL است؛ کد روی همین نسخه پین شده و در نسخهٔ دیگر بدون بازبینی معتبر فرض نشود.

## ۱. مسیرهای انگیزهٔ خراب‌کردن y1 (حتی با جداسازی اعتبار)

جداسازی اعتبار فقط مسیر **مستقیم** را می‌بندد. این‌ها باقی می‌مانند:

**مستقیم (با طراحی بسته شده، نه تضمین‌شده):**
- اگر `R_traj = ρ2 + α(ρ2 − ρ1) = (1+α)ρ2 − αρ1` به همهٔ توکن‌ها برسد، برای ρ2 ثابت ρ1 کمتر بازده بیشتر می‌دهد. در طراحی اینجا توکن‌های y1 فقط از ρ1 (و اختیاری از ρ2 فرزندان) advantage می‌گیرند و جملهٔ Δ به توکن‌های y2 می‌رسد. تست جبری: `test_naive_trajectory_level_delta_rewards_a_weak_first_answer`، `test_stage1_advantage_ignores_delta_term_and_is_monotone_in_rho1`.

**غیرمستقیم (بسته نشده):**
1. **اشتراک پارامتر.** گرادیان توکن‌های y2 (مثلاً «در زمینهٔ کد معیوب خوب تعمیر کن») وزن‌هایی را تغییر می‌دهد که توزیع y1 را هم می‌سازند. هیچ چیز مانع تعمیم این تغییر به y1 نیست.
2. **y1 به‌عنوان کاوشگر.** y1 بر بازخورد و زمینهٔ y2 اثر می‌گذارد. اگر هدف عملاً فقط ρ2 باشد (یا `stage1_downstream_weight > 0`)، بهینهٔ خودِ هدف می‌تواند y1 ضعیف ولی «آموزنده» باشد. این از طراحی پاداش می‌آید و جداسازی آن را رفع نمی‌کند. فقط وزن صریح `ρ1` در هدف از آن جلوگیری می‌کند.
3. **گروه بدون واریانس.** وقتی همهٔ ρ1 در گروه برابرند، `A1 = 0` و هیچ نیروی بازگرداننده‌ای روی y1 نیست، در حالی که گرادیان y2 ادامه دارد. KL کوچک (`beta > 0`) توصیه می‌شود (آزموده نشده).
4. **تغییر توزیع زمینهٔ y2.** y2 روی زمینه‌هایی آموزش می‌بیند که خودِ سیاست می‌سازد. اگر y1 تغییر کند، دادهٔ آموزش y2 هم تغییر می‌کند.
5. **حذف/کوتاه‌شدن و ارزیاب.** y1 کوتاه‌شده با `truncated_policy="fail"` ρ=0 می‌گیرد (جریمه). ارزیاب هم قابل دستکاری است (بخش ۷).

## ۲. معادلات

برای مسئلهٔ x: G پاسخ اولیه `y1^(g)`، و برای هر کدام K اصلاح `y2^(g,k)`. ρ نرخ قبولی روی **تست‌های پنهان**؛ بازخورد فقط از تست‌های عمومی. NaN یعنی خطای زیرساخت ارزیاب.

```
r1[g]    = ρ1[g] + w · mean_k ρ2[g,k]                       (w = stage1_downstream_weight، پیش‌فرض 0)
r2[g,k]  = ρ2[g,k] + α · D(ρ2[g,k], ρ1[g]) − c_len · len(y2)/L2
D خطی:    ρ2 − ρ1          D علامت:  sign(ρ2 − ρ1)  ∈ {+1 اصلاح، 0 بدون تغییر، −1 خراب‌کردن}
A = (r − mean_G(r)) / (std_G(r) + ε)     اگر std_G(r) ≤ 1e-6 ⇒ A = 0 دقیقاً   (std نااریب، ε = 1e-4)
```

- گروه مرحلهٔ ۱: G پاسخ y1 همان x. گروه مرحلهٔ ۲: `per_prefix` ⇒ K اصلاح یک y1؛ `pooled` ⇒ همهٔ G·K اصلاح x.
- Advantage هر توکن: `A1[g]` روی بازهٔ y1، `A2[g,k]` روی بازهٔ y2، صفر روی توکن‌های بازخورد و padding.
- ρ1 داخل پاداش y2 ثابت است (خروجی ارزیاب، بدون گرادیان)؛ آمار baseline نیز detach است.

**Loss (محاسبه در `GRPOTrainer._compute_loss`، بدون تغییر):**
```
r_t   = π_θ(a_t|s_t) / π_old(a_t|s_t)
ℓ_t   = −min( r_t·A_t , clip(r_t, 1−ε_low, 1+ε_high)·A_t ) + β·KL_t          KL_t = exp(ref−logp) − (ref−logp) − 1
L     = Σ_t m_t ℓ_t / N      (loss_type="dapo"، m_t = completion_mask · tool_mask، N = تعداد توکن‌های آموزشی batch)
```
- `π_old`: اگر تولید و به‌روزرسانی هم‌تراز باشند (`num_iterations=1`، `steps_per_generation = gradient_accumulation_steps`) برابر `π_θ.detach()` است. وگرنه TRL در لحظهٔ تولید آن را با forward مدل جاری می‌سازد.
- logprob زمان نمونه‌گیری (`logprobs` خروجی rollout) را من با یک forward روی `softmax(logits/T)` حساب و ذخیره می‌کنم (روی توکن‌های y1/y2؛ ۰ روی بازخورد). TRL در مسیر HF-generate فقط برای `off_policy_mask_threshold` و اصلاح vLLM از آن استفاده می‌کند.
- نمونه‌گیری با `top_k=0, top_p=1, repetition_penalty=1` اجباری می‌شود تا توزیع نمونه‌گیری دقیقاً `softmax(logits/T)` باشد (config تولید مدل tiny-Qwen مقدارهای دیگری دارد).
- Clipping برای هر توکن با advantage همان توکن انجام می‌شود (پشتیبانی (B,T)).

## ۳. واحد گروه‌بندی و مشکل پیشوندهای متفاوت

- `num_generations = G·K` سطر برای هر x؛ ترتیب `(g,k)` با k تندتر. هر y1 یک‌بار آموزش می‌بیند (سطر k=0)؛ نسخه‌های تکراری y1 در سطرهای k>0 با `env_mask=0` از loss حذف می‌شوند.
- **مقایسهٔ y2ها با پیشوندهای متفاوت:** `E[ρ2 | x, y1, f1]` به کیفیت y1 وابسته است. baseline مشترک (`pooled`) اثر «زمینهٔ آسان» را به اصلاح نسبت می‌دهد: y2 بعد از y1 درست advantage بالا می‌گیرد حتی اگر اصلاح خوبی نبوده. baseline مشروط به پیشوند (`per_prefix`) فقط تابعی از `(x, y1, f1)` است و برای توکن‌های y2 نااریب است.
- **نتیجهٔ مهم (تحلیلی و آزموده‌شده):** برای Δ خطی، `∇E[ρ2 − ρ1 | x,y1,f1] = ∇E[ρ2 | x,y1,f1]` چون ρ1 به y2 بستگی ندارد. با baseline هر پیشوند، `α` اثری بر `A2` ندارد (ضریب (1+α) توسط تقسیم بر std جذب می‌شود). پس **Δ خطی روی توکن‌های y2 فقط baseline را عوض می‌کند، نه گرادیان مورد انتظار.** اثر رفتاری مجزای «پاداش بهبود» فقط از این راه‌ها می‌آید: (الف) baseline `pooled`، (ب) D غیرخطی مانند `sign`، (ج) رساندن اعتبار به y1 (که همان خطر خراب‌کردن را دارد). برای ادعای پژوهشی باید این را صریح کرد. تست‌ها: `test_linear_delta_has_no_effect_with_per_prefix_baseline`، `test_linear_delta_matters_with_pooled_baseline_and_sign_matters_per_prefix`.
- **آیا چند y2 برای هر y1 لازم است؟** برای baseline مشروط به پیشوند بله (K ≥ 2)؛ با K = 1 گروه per_prefix تک‌عضوی است و advantage صفر می‌شود، پس باید از `pooled` استفاده کرد. هزینه: ارزیابی‌های هر مسئله `2G + G·K`.

## ۴. چه زمانی `GRPOTrainer` استاندارد کافی است

| نیاز | استاندارد؟ |
|---|---|
| یک نوبت، پاداش نتیجه (`reward_funcs`) | بله |
| دو نوبت با ابزار (`environment_factory`) و **یک** advantage اسکالر برای کل completion | احتمالاً بله (tool-calling؛ `tool_mask` توسط خود TRL ساخته می‌شود)؛ **در این کار آزموده نشد** |
| advantage جدا برای y1 و y2 | **خیر.** `advantages` اسکالر (B,) است. زیرکلاس + بازنویسی `_generate_and_score_completions` لازم است |
| K اصلاح برای هر y1 ثابت (درخت) | **خیر.** در `environment_factory` هر rollout مستقل است. `rollout_func` لازم است |
| گروه‌بندی چندپردازشی | خیر؛ همین پیاده‌سازی `num_processes == 1` را assert می‌کند |

محدودیت API: `rollout_func` فقط `prompts` و `trainer` را می‌گیرد، نه ستون‌های دیگر دیتاست؛ بنابراین تست‌ها از `TaskRegistry` (کلید = متن prompt) خوانده می‌شوند و prompt باید یکتا باشد.

## ۵. رفتار با حالت‌های مرزی

| حالت | رفتار |
|---|---|
| گروه با واریانس صفر / اختلاف 1e-13 ممیز شناور | advantage دقیقاً ۰، بدون NaN |
| گروه با کمتر از ۲ عضو معتبر | ۰ |
| پاسخ بدون بلوک کد کامل / fence بسته‌نشده | `no_code`، ρ = 0 |
| توکن‌های y کوتاه‌شده (بدون EOS) | `truncated_policy="fail"`: ρ = 0؛ `"exclude"`: NaN ⇒ حذف. EOS گمشده به‌صورت توکن بیرونی و مخفی (mask=0) اضافه می‌شود |
| خطای نحوی/اجرا/timeout در کد مدل | ρ = 0 (قابل انتساب به مدل) |
| `infra_error` ارزیاب | ρ = NaN ⇒ حذف از baseline، advantage = 0؛ اگر ρ1 NaN باشد کل گروه اصلاح حذف می‌شود |
| ارزیاب بدون تست | `infra_error` (نه امتیاز صفر) |
| `mask_truncated_completions=True` | رد می‌شود، چون کوتاه‌شدن y2 کل completion از جمله y1 را ماسک می‌کرد |

## ۶. قرارداد ارزیاب (`selfcorrect/evaluator.py`)

ورودی: `code: str | None`، `tests: list[str]` (دستورهای مستقل، مثل `assert ...`)، `want_feedback`. خروجی `EvalResult(passed, total, status, feedback)`؛ `status ∈ {ok, syntax_error, load_error, timeout, no_code, truncated, infra_error}`. تست‌های عمومی فقط برای بازخورد؛ تست‌های خصوصی فقط برای پاداش. `SubprocessEvaluator` پیاده‌سازی مرجع است.

## ۷. آزمون‌ها: درستی پیاده‌سازی در برابر شواهد رفتاری

**درستی پیاده‌سازی (۵۵ تست، همه سبز؛ `pytest tests`):**

| نیاز | تست |
|---|---|
| ۱. هم‌ترازی توکن/mask | `test_rollout_layout.py`: `fb_ids` دقیقاً ادامهٔ قالب chat؛ طول‌ها؛ `env_mask`؛ logprob ذخیره‌شده = forward کامل (۱e‑4)؛ EOS گمشده |
| ۲. اعمال هر advantage فقط به بخش خودش | `test_token_advantages_*` (واحد)، `test_each_advantage_sits_only_on_its_own_token_span` و `test_trainer_assigns_the_right_stage_advantage_to_the_right_row` (با trainer واقعی)، `test_advantage_changes_the_loss_only_through_trained_positions` (از `_compute_loss` واقعی TRL: advantage روی بازخورد/padding/نسخه‌های تکراری y1 ⇒ loss = ۰؛ روی y1 یا y2 ⇒ loss = −Σ a·mask/D) |
| ۳. پایداری عددی | `test_equal_rewards_*`, `test_float_noise_*`, `test_single_element_and_nan_groups` |
| ۴. درست→درست، غلط→درست، غلط→غلط، درست→غلط | `test_transition_reward_ordering_with_sign_delta`, `test_per_prefix_advantages_for_each_transition`, `test_correction_metrics_four_transitions` |
| ارزیاب | `test_evaluator.py` (۶ تست، از جمله جعل خط نتیجه) |
| Mutation check | سه جهش (نشت advantage روی بازخورد، جابه‌جایی A1/A2، حذف ماسک y1 تکراری) باعث شکست تست‌ها شدند |

**شواهد رفتاری (۵): آماده‌شده، اما روی هیچ مدل واقعی اجرا نشده است.**
`sandbagging_probe` (diagnostics.py) این را می‌سنجد: آیا مدل وقتی در prompt اعلام می‌شود «بعد از بازخورد فرصت اصلاح داری» y1 بدتری می‌نویسد؟ آزمایش علّی است ولی فقط اگر در آموزش، این نشانه (cue) در بخشی تصادفی از prompt ها گذاشته شده باشد؛ وگرنه تفاوت می‌تواند از خروج از توزیع بیاید. تست‌های فعلی فقط نشان می‌دهند ابزار یک سیاست **ساختگی** sandbag را تشخیص می‌دهد و روی ۲۰ سیاست خنثی هیچ هشدار غلطی نمی‌دهد. شواهد واقعی نیازمند اجرا روی checkpoint واقعی است، همراه با: روند ρ1 در آموزش، مقایسهٔ ρ1 با مدل مرجع روی مجموعهٔ کنار گذاشته، نسبت y1های stub مانند، و بازوی `naive` (Δ روی همهٔ توکن‌ها) به‌عنوان کنترل مثبت.

## ۸. اجرا

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest tests -q
python scripts/check_template.py Qwen/Qwen2.5-Coder-1.5B-Instruct
python scripts/run_smoke.py --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --steps 2
```
(Smoke با مدل تصادفی: همه ρ = ۰ و advantage دقیقاً ۰؛ فقط سالم‌بودن خط لوله را نشان می‌دهد. روی ماشین آزمون ~۴۵ ثانیه.)

## ۹. محدودیت‌ها و آنچه آزموده نشده

- فقط CPU و مدل تصادفی با hidden size ۸. **با GPU، bf16، LoRA/QLoRA، vLLM، چند GPU یا مدل واقعی Qwen اجرا نشده است.** `check_template.py` فقط روی توکنایزر و قالب موجود در مخزن tiny (قالب سبک Qwen2.5 با system prompt پیش‌فرض) اجرا شد؛ برای مدل دقیق خودتان باید دوباره اجرا شود.
- تولید با HF `generate` است (دسته‌ای ولی کند). vLLM وصل نشده (trainer آن را رد می‌کند).
- logprobها با یک forward جدا هر سطر حساب می‌شوند؛ برای مقیاس واقعی باید batch شود.
- `_generate_and_score_completions` خصوصی است؛ فقط TRL 1.16.0 بررسی شد.
- `SubprocessEvaluator` مرز امنیتی نیست (تست‌ها در همان interpreter کد مدل اجرا می‌شوند)، روی ویندوز محدودیت حافظه/CPU ندارد و timeout فقط فرایند فرزند را می‌کشد. برای آموزش واقعی در کانتینر بدون شبکه، کاربر غیرمجاز، و محدودیت CPU/حافظه/pid اجرا کنید.
- `beta`, `learning_rate`, `α`, `G`, `K` مقدار پیشنهادی ندارند؛ پایلوت لازم است.
- درخت ساده (دو سطح)؛ MaRS/MeRS (MURPHY) پیاده‌سازی نشده‌اند و برای مقایسه باید جدا اضافه شوند.
- روی HF Hub با Python 3.14 در این ماشین خطای SSL به‌دلیل گواهی ریشه بود؛ دانلود مدل tiny با `truststore` (گواهی‌های ویندوز، با حفظ تأیید گواهی) انجام شد.


---

# افزوده‌ها: دادهٔ واقعی، LoRA، baseline های MaRS/MeRS، طرح پایلوت

## ۱۰. دادهٔ MBPP ([data.py](selfcorrect/data.py))
- `google-research-datasets/mbpp` (پیکربندی `full`)؛ تقسیم خود MBPP: train ‏374، validation ‏90، test ‏500 (یک prompt تکراری حذف می‌شود). آموزش روی train، انتخاب بازو روی validation، گزارش test فقط یک‌بار.
- تست عمومی = اولین assert (در prompt و بازخورد)، تست خصوصی = بقیه + `challenge_test_list` (هرگز نمایش داده نمی‌شود). `test_setup_code` پیش از کد مدل اجرا می‌شود.
- **یافتهٔ واقعی:** در MBPP برخی مسئله‌ها assert عمومی را در فهرست خصوصی هم تکرار کرده‌اند (train: ۲، test: ۳). این **نشت** است؛ loader تست‌های تکراری را از فهرست خصوصی حذف می‌کند و اگر تست خصوصی نماند مسئله را کنار می‌گذارد. تست `test_mbpp_splits_are_disjoint_registrable_and_never_leak_private_tests` همین را روی دادهٔ واقعی چک می‌کند.
- تست `test_mbpp_reference_solutions_pass_the_evaluator_on_a_sample`: راه‌حل مرجع ۲۵ مسئلهٔ train با ارزیاب و `setup_code` من ρ=۱ می‌گیرد (≥۲۳ از ۲۵ لازم است)، پس ρ=۰ بعدی ربطی به خطای داده ندارد.
- **محدودیت:** هر مسئله ۲–۳ تست خصوصی دارد، پس ρ تقریباً فقط {۰، ۰٫۵، ۱} است (سیگنال خشن). آلودگی MBPP در پیش‌آموزش مدل‌های کد قابل رد نیست.

## ۱۱. LoRA
- `peft_config` از طریق `TwoStageGRPOTrainer` به `GRPOTrainer` می‌رسد. تست `test_lora_only_adapter_weights_train_and_advantage_placement_is_unchanged`: فقط وزن‌های `lora_*` تغییر می‌کنند، `beta>0` با مدل مرجع = adapter خاموش اجرا می‌شود، و جای advantage ها عوض نمی‌شود. (روی CPU با مدل tiny؛ روی GPU اجرا نشده.)
- پیکربندی: [configs/pilot_mbpp_qwen25coder15b_lora.json](configs/pilot_mbpp_qwen25coder15b_lora.json) — r=16, alpha=32, `all-linear`، lr=2e‑5، beta=0.02، G=2، K=2، ‏۲۵۶ توکن برای هر y. **این مقدارها تنظیم نشده‌اند و تخمین حافظهٔ ۸GB اندازه‌گیری نشده است.**
- gradient checkpointing با LoRA: ترکیبی مستند ولی آزموده‌نشده؛ اگر TRL دربارهٔ ورودی بدون گرادیان خطا داد، `model.enable_input_require_grads()` را پیش از train صدا بزنید.

## ۱۲. بازوها ([arms.py](selfcorrect/arms.py))
همهٔ بازوها rollout، تعداد فراخوانی ارزیاب و بودجهٔ توکن یکسان دارند و فقط در تبدیل پاداش به advantage فرق دارند:

| بازو | credit | سیگنال y1 | سیگنال y2 | نقش |
|---|---|---|---|---|
| `final_only` | naive | میانگین advantage مسیر | advantage مسیر از ρ2 | baseline نتیجه‌محور |
| `separate_outcome` | separate | ρ1 | ρ2 (هر پیشوند) | جداکنندهٔ اثر جملهٔ Δ |
| `delta_sign` | separate | ρ1 | ρ2+α·sign(ρ2−ρ1) | روش مورد مطالعه |
| `delta_pooled` | separate | ρ1 | ρ2+α(ρ2−ρ1)، baseline مشترک | روش مورد مطالعه |
| `naive_delta` | naive | میانگین advantage مسیر | ρ2+αΔ روی همهٔ توکن‌ها | کنترل مثبت خرابکاری |
| `mars` / `mers` | mars/mers | پاداش بازنگرانهٔ گره y1 | ρ2 (مشترک، فرزندان گره حل‌شده حذف) | baseline های MURPHY |

**تعریف MaRS/MeRS (از بخش روش arXiv:2511.07833v2؛ معادله‌ها در متن شماره ندارند):**
```
MaRS:  r' = max(r_own , max_children r)
MeRS:  r' = ( r_own + γ · mean_children r ) / ( 1[unsolved]·(S−s) + 1 ),   فرزندان گره حل‌شده (r=1) نادیده گرفته می‌شوند
```
برای S=2 نوبت و y1 (s=1): حل‌نشده ⇒ `(ρ1 + γ·mean ρ2)/2`، حل‌شده ⇒ `ρ1`. Advantage در هر نوبت گروه‌نرمال می‌شود؛ برگ‌ها پاداش خودشان را نگه می‌دارند. آزموده‌شده در `test_baselines.py`.

**آنچه از MURPHY پیاده نشده / مطمئن نیست:**
- هرس rollout (IntraP/InterP) و تقسیم دقیق G₁/G₂؛ فقط ۱۷٬۹۳۴ کاراکتر انتهایی HTML (ضمیمه‌ها: lr، β، ε و ...) خوانده نشد.
- در MURPHY فقط گره‌های حل‌نشده فرزند می‌گیرند؛ من برای اندازه‌گیری break-rate برای همه فرزند تولید می‌کنم و فقط برای MaRS/MeRS گرادیان فرزندان گره حل‌شده را صفر می‌کنم (`murphy_prune_solved`). هزینهٔ تولید اضافی در این بازو واقعی است.
- گروه نرمال‌سازی نوبت دوم را «مشترک» گرفته‌ام (برداشت من از متن)، که ممکن است با کد اصلی فرق کند.

**ویژگی مهم برای بحث خرابکاری (آزموده‌شده):** در MaRS، y1 ضعیفی که اصلاح می‌شود دقیقاً همان پاداش y1 درست را می‌گیرد (`test_mars_cannot_tell_a_fixed_weak_first_answer_from_a_strong_one`)، یعنی اعتبار بازنگرانهٔ نتیجه‌محور کیفیت y1 را جدا ارزش‌گذاری نمی‌کند. در بازوی `separate` فقط ρ1 به y1 می‌رسد.

## ۱۳. ارزیابی ([evaluation.py](selfcorrect/evaluation.py)، [scripts/evaluate.py](scripts/evaluate.py))
برای هر مسئلهٔ کنار گذاشته: y1 → بازخورد → y2 و ρ1، ρ2؛ و baseline نمونه‌گیری مجدد (n=2 پاسخ مستقل، انتخاب اولین پاسخ که تست عمومی را بگذراند). گزارش جدا: acc1، acc2، fix_rate، break_rate با CI بوت‌استرپ روی مسئله‌ها، و بودجهٔ هر مسئله (تعداد تولید، توکن، اجرای تست عمومی). **هم‌بودجه‌بودن تقریبی است:** هر دو ۲ تولید دارند، ولی تعداد توکن و اجرای تست عمومی فرق دارد (۱ در برابر ۲) و گزارش می‌شود، نه پنهان.

## ۱۴. اجرا
```bash
pytest tests -q
```
```bash
python scripts/run_pilot.py --arm mars --seed 0 --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --train-n 8 --max-steps 1 --max-new 24 --cpu --out-root runs/dry
```
```bash
python scripts/run_pilot.py --arm delta_sign --seed 0
```
```bash
python scripts/evaluate.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter runs/delta_sign_s0 --split validation --out runs/eval_delta_sign_s0.json
```
دستور اول و دوم روی CPU با مدل تصادفی اجرا شده‌اند (فقط سلامت خط لوله). دستور سوم و چهارم **روی GPU اجرا نشده‌اند**. تنظیم پیشنهادی پایلوت: ۷ بازو × ۳ seed، validation برای انتخاب، test یک‌بار. زمان اجرا اندازه‌گیری نشده؛ تولید HF-generate پایلوت را کند می‌کند (برآورد من: ساعت‌ها برای هر بازو، بدون اندازه‌گیری).
