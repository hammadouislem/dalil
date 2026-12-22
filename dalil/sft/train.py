"""LoRA supervised fine-tuning of Qwen2.5-Instruct on the grounded-QA data.

Method: LoRA (Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language
Models"): freeze W, learn  W + (alpha/r)·B·A  with  A∈R^{r×d}, B∈R^{d×r}, r ≪ d,
on all attention and MLP projections. ~18M trainable parameters (~1.2%) for
Qwen2.5-1.5B at r=16, so it fits a 16 GB T4 in fp16 with gradient checkpointing.

Loss: standard causal-LM cross-entropy on the *assistant tokens only*
(prompt tokens labelled -100). Training on the 1.5k-token context would waste
capacity on copying passages and bias the model towards echoing them.

T4 note: no bfloat16 support -> base weights fp16, LoRA weights fp32 (peft's
default autocast), fp16 mixed precision with loss scaling.

Usage (Colab):  python -m dalil.sft.train --out /content/drive/MyDrive/DALIL/adapter
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dalil.config import DATA_DIR

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lr: float = 2e-4
    epochs: float = 2.0
    per_device_batch: int = 2
    grad_accum: int = 8  # effective batch 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_len: int = 2048
    seed: int = 42
    max_steps: int = -1  # >0 only for smoke tests


def version_safe_args(cls, **kw: Any) -> Any:
    """Build TrainingArguments across transformers 4.x / 5.x renames.

    5.x removed ``warmup_ratio`` (a float ``warmup_steps`` in [0, 1) is now a
    ratio) and ``group_by_length`` (now ``train_sampling_strategy``).
    """
    import inspect

    params = inspect.signature(cls.__init__).parameters
    if "warmup_ratio" in kw and "warmup_ratio" not in params:
        kw["warmup_steps"] = float(kw.pop("warmup_ratio"))
    if kw.pop("group_by_length", False):
        if "group_by_length" in params:
            kw["group_by_length"] = True
        elif "train_sampling_strategy" in params:
            kw["train_sampling_strategy"] = "group_by_length"
    unknown = [k for k in kw if k not in params]
    if unknown:
        log.warning("dropping TrainingArguments unsupported by this transformers version: %s", unknown)
    return cls(**{k: v for k, v in kw.items() if k in params})


def encode(example: dict[str, Any], tok, max_len: int) -> dict[str, list[int]] | None:
    """Tokenise prompt + target with the chat template; mask the prompt in labels."""
    prompt = tok.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=True)
    full = prompt + example["target"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len:
        return None  # rare: drop rather than truncate the answer away
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


def load_split(name: str) -> list[dict[str, Any]]:
    path = DATA_DIR / "sft" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main(out_dir: str, cfg: TrainConfig) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainingArguments, set_seed)

    set_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    tok.padding_side = "right"
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, dtype=torch.float16 if cuda else torch.float32, device_map={"": 0} if cuda else None)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def to_ds(split: str) -> Dataset:
        rows = [e for e in (encode(x, tok, cfg.max_len) for x in load_split(split)) if e]
        log.info("%s: %d examples", split, len(rows))
        return Dataset.from_list(rows)

    train_ds, val_ds = to_ds("train"), to_ds("val")
    steps_per_epoch = math.ceil(len(train_ds) / (cfg.per_device_batch * cfg.grad_accum))
    args = version_safe_args(
        TrainingArguments, output_dir=str(Path(out_dir) / "checkpoints"), num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_batch, per_device_eval_batch_size=cfg.per_device_batch,
        gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.lr, lr_scheduler_type="cosine",
        warmup_ratio=cfg.warmup_ratio, weight_decay=cfg.weight_decay, fp16=cuda,
        logging_steps=5, eval_strategy="steps", eval_steps=max(10, steps_per_epoch // 2),
        save_strategy="steps", save_steps=max(10, steps_per_epoch // 2), save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", seed=cfg.seed, group_by_length=True, remove_unused_columns=False, max_steps=cfg.max_steps)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()
    final = Path(out_dir)
    model.save_pretrained(final)
    tok.save_pretrained(final)
    (final / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (final / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    log.info("adapter saved to %s (best eval_loss=%.4f)", final, trainer.state.best_metric or float("nan"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=TrainConfig.epochs)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--r", type=int, default=TrainConfig.lora_r)
    ap.add_argument("--base", default=TrainConfig.base_model)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N steps")
    a = ap.parse_args()
    main(a.out, TrainConfig(base_model=a.base, epochs=a.epochs, lr=a.lr, lora_r=a.r, lora_alpha=2 * a.r,
                            max_steps=a.max_steps))
