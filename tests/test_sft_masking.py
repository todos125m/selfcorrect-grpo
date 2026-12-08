"""Loss placement of the SFT stage, checked through TRL's own SFTTrainer data path (real Qwen2.5 tokenizer/template)."""
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from selfcorrect.sft_format import code_block, to_training_example

REC = {"problem": "Write f(a,b) returning a+b.\nYour code should pass this test:\nassert f(1,2)==3\nAnswer with the complete solution in a single ```python code block.",
       "initial_text": code_block("def f(a, b):\n    return a - b"),
       "feedback": "0/1 public tests passed. Failing tests:\nassert f(1,2)==3  ->  AssertionError: got -1, expected 3",
       "corrected_text": code_block("def f(a, b):\n    return a + b")}


def build(tmp_path, tokenizer, tiny_model, max_length=512):
    ex = to_training_example(REC)
    cfg = SFTConfig(output_dir=str(tmp_path), max_length=max_length, per_device_train_batch_size=1, max_steps=1,
                    report_to="none", use_cpu=True, bf16=False, save_strategy="no", gradient_checkpointing=False,
                    packing=False, dataset_num_proc=1)
    return SFTTrainer(model=tiny_model, args=cfg, train_dataset=Dataset.from_list([ex]), processing_class=tokenizer,
                      peft_config=LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", task_type="CAUSAL_LM"))


def test_only_the_corrected_answer_and_its_eos_are_supervised(tmp_path, tokenizer, tiny_model):
    tr = build(tmp_path, tokenizer, tiny_model)
    item = tr.train_dataset[0]
    # TRL 1.16.0 folds completion_mask into `labels` during dataset preparation: -100 = context, else the supervised token
    ids, labels = item["input_ids"], item["labels"]
    assert len(ids) == len(labels)
    supervised_ids = [t for t, l in zip(ids, labels) if l != -100]
    assert supervised_ids == [l for l in labels if l != -100]            # labels of supervised positions are the tokens themselves
    supervised = tokenizer.decode(supervised_ids)
    context = tokenizer.decode([t for t, l in zip(ids, labels) if l == -100])
    # the supervised span is exactly the corrected code block followed by the end-of-turn token
    assert supervised.replace("<|im_end|>", "").strip() == REC["corrected_text"].strip()
    assert tokenizer.eos_token_id in supervised_ids                       # EOS (<|im_end|>) is trained
    # problem, the initial (wrong) code and the REAL feedback are context only
    for needle in (REC["problem"], REC["initial_text"], "got -1, expected 3"):
        assert needle in context and needle not in supervised
    first = next(i for i, l in enumerate(labels) if l != -100)
    assert all(l != -100 for l in labels[first:]) and all(l == -100 for l in labels[:first])  # one contiguous tail


def test_collated_labels_are_minus_100_everywhere_except_the_target(tmp_path, tokenizer, tiny_model):
    tr = build(tmp_path, tokenizer, tiny_model)
    batch = tr.data_collator([tr.train_dataset[0]])
    labels, ids = batch["labels"][0], batch["input_ids"][0]
    assert (labels != -100).sum() == sum(1 for l in tr.train_dataset[0]["labels"] if l != -100)
    kept = tokenizer.decode(ids[labels != -100])
    assert "assert f(1,2)==3" not in kept and "return a + b" in kept and "return a - b" not in kept


def test_over_long_examples_are_dropped_not_truncated(tmp_path, tokenizer, tiny_model):
    from selfcorrect.sft_format import fits

    ex = to_training_example(REC)
    ok, n = fits(tokenizer, ex, 64)
    assert not ok and n > 64  # train_sft.py drops it; SFTTrainer would otherwise cut the tail (target + EOS)
    assert fits(tokenizer, ex, 512)[0]
