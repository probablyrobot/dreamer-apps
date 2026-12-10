#!/usr/bin/env python3
"""A few minutes of LoRA tuning on a small language model, to try the
training apps with a real run.

    train-wrap python tiny_lora.py --output_dir /tmp/tiny-lora
    train-wrap python tiny_lora.py --qlora          # the base in 4-bit (needs bitsandbytes)
    python tiny_lora.py                             # without the wrapper: found by its files

Needs torch, transformers, peft and accelerate. It teaches the model sums
written as text, so the loss falls where you can see it.
"""

import argparse
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--output_dir", default="tiny-lora-out")
ap.add_argument("--max_steps", type=int, default=300)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--qlora", action="store_true", help="load the base in 4-bit")
args = ap.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
loading = {}
if args.qlora:
    from transformers import BitsAndBytesConfig
    loading["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(args.model, **loading)
model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                         target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))

random.seed(0)


def sums(n):
    rows = []
    for _ in range(n):
        a, b = random.randint(0, 999), random.randint(0, 999)
        rows.append(tokenizer("What is %d plus %d? It is %d." % (a, b, a + b), truncation=True, max_length=32))
    return rows


trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=args.output_dir, max_steps=args.max_steps, per_device_train_batch_size=16, learning_rate=2e-4,
        logging_steps=5, eval_strategy="steps", eval_steps=50, save_steps=100, save_total_limit=3,
        warmup_steps=20, report_to=[], bf16=torch.cuda.is_available()),
    train_dataset=sums(4000), eval_dataset=sums(200),
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
trainer.train()
