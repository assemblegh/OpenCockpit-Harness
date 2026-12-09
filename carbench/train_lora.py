"""Multi-GPU BF16 LoRA SFT trainer for MAI-Gym-9B (Qwen3_5ForConditionalGeneration).

Trains jointly on synthetic car HMI grounding + visual state verification data generated
directly from car_hmi source code, masking loss strictly to assistant response tokens,
and exports both the LoRA adapter and a merged BF16 checkpoint for fast vLLM serving.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model


class CarHmiSftDataset(Dataset):
    def __init__(self, jsonl_path: Path, data_root: Path) -> None:
        self.data_root = data_root
        self.rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class Collator:
    def __init__(self, processor: Any, data_root: Path, max_length: int = 2048) -> None:
        self.processor = processor
        self.data_root = data_root
        self.max_length = max_length
        self.pad_id = processor.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = processor.tokenizer.eos_token_id

    def _build_pair(self, row: dict[str, Any]) -> tuple[str, str, Image.Image]:
        msgs = row["messages"]
        prompt_msgs = msgs[:-1]
        answer_text = msgs[-1]["content"]
        # Use enable_thinking=False so assistant prefix ends with "<think>\n\n</think>\n\n"
        try:
            prompt_str = self.processor.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = self.processor.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        eos = self.processor.tokenizer.eos_token or "<|im_end|>"
        full_str = prompt_str + answer_text + eos + "\n"
        img_path = self.data_root / row["image"]
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        return prompt_str, full_str, image

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        prompt_strs, full_strs, images = [], [], []
        for row in batch:
            p, f, im = self._build_pair(row)
            prompt_strs.append(p)
            full_strs.append(f)
            images.append(im)

        full_inputs = self.processor(
            text=full_strs,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        prompt_inputs = self.processor(
            text=prompt_strs,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = full_inputs["input_ids"].clone()
        # Mask padding and prompt tokens so loss applies ONLY to assistant answer tokens
        labels[full_inputs["attention_mask"] == 0] = -100
        for i in range(len(batch)):
            # Count non-pad prompt tokens (handles both left & right padding)
            prompt_len = int(prompt_inputs["attention_mask"][i].sum().item())
            non_pad_positions = (full_inputs["attention_mask"][i] == 1).nonzero(as_tuple=True)[0]
            if len(non_pad_positions) > 0:
                mask_end = min(prompt_len, len(non_pad_positions))
                labels[i, non_pad_positions[:mask_end]] = -100

        full_inputs["labels"] = labels
        return full_inputs


def discover_lora_targets(model: torch.nn.Module) -> list[str]:
    """Find linear projection layers inside language model (excluding lm_head & vision patch embed)."""
    preferred = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    }
    found: set[str] = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "vision" in name or "visual" in name or name.endswith("lm_head"):
            continue
        leaf = name.split(".")[-1]
        if leaf in preferred:
            found.add(leaf)
    return sorted(found) if found else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@torch.no_grad()
def eval_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 40) -> float:
    model.eval()
    total, count = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        total += float(out.loss.item())
        count += 1
    model.train()
    return total / max(1, count)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--merged-dir", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=150)
    args = ap.parse_args()

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank = local_rank = 0
        world_size = 1
        device = torch.device("cuda:0")

    def log0(msg: str) -> None:
        if rank == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("USE_KERNELS", "0")

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    log0(f"Loading processor and base model from {args.model_dir} (world_size={world_size})")
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    # Keep 1280x800 images crisp while capping max pixels for memory/speed efficiency
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["longest_edge"] = 1280 * 800 * 2

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_dir,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            use_kernels=False,
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_dir,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = discover_lora_targets(model)
    log0(f"LoRA target modules: {target_modules}")
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if rank == 0:
        model.print_trainable_parameters()

    model.to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    train_ds = CarHmiSftDataset(data_dir / "train.jsonl", data_dir)
    val_ds = CarHmiSftDataset(data_dir / "val.jsonl", data_dir)
    collator = Collator(processor, data_dir)

    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=2026) if distributed else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collator)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    log0(f"Dataset: train={len(train_ds)}, val={len(val_ds)}, steps_per_epoch={steps_per_epoch}, total_steps={total_steps}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(5, int(total_steps * 0.06)),
        num_training_steps=total_steps,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    running_loss = 0.0
    t_start = time.monotonic()
    history: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for micro_idx, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            sync_grad = (micro_idx % args.grad_accum == 0) or (micro_idx == len(train_loader))
            ctx = model.no_sync() if (distributed and not sync_grad) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**batch)
                    loss = out.loss / args.grad_accum
                loss.backward()
                running_loss += float(out.loss.item()) / args.grad_accum

            if sync_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps:
                    loss_t = torch.tensor([running_loss], device=device)
                    if distributed:
                        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed = time.monotonic() - t_start
                    log0(f"step {global_step}/{total_steps} | epoch {epoch+1} | loss {loss_t.item():.4f} | lr {cur_lr:.2e} | {elapsed:.1f}s")
                    if rank == 0:
                        history.append({"step": global_step, "epoch": epoch + 1, "train_loss": round(loss_t.item(), 4), "lr": cur_lr, "elapsed_s": round(elapsed, 1)})
                running_loss = 0.0

                if args.save_every > 0 and global_step % args.save_every == 0 and global_step < total_steps:
                    if rank == 0:
                        vl = eval_loss(model.module if distributed else model, val_loader, device)
                        log0(f"[VAL] step {global_step} val_loss={vl:.4f}")
                        ckpt_dir = out_dir / f"checkpoint-{global_step}"
                        (model.module if distributed else model).save_pretrained(str(ckpt_dir))
                    if distributed:
                        dist.barrier()

                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    if distributed:
        dist.barrier()

    if rank == 0:
        raw_model = model.module if distributed else model
        final_vl = eval_loss(raw_model, val_loader, device)
        log0(f"Training complete in {time.monotonic() - t_start:.1f}s | final val_loss={final_vl:.4f}")
        adapter_dir = out_dir / "adapter_final"
        raw_model.save_pretrained(str(adapter_dir))
        processor.save_pretrained(str(adapter_dir))
        (out_dir / "train_history.json").write_text(
            json.dumps({"final_val_loss": round(final_vl, 4), "total_steps": global_step, "history": history}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log0(f"Saved final LoRA adapter -> {adapter_dir}")

        if args.merged_dir:
            merged_path = Path(args.merged_dir).resolve()
            merged_path.mkdir(parents=True, exist_ok=True)
            log0(f"Merging LoRA into BF16 base weights -> {merged_path} ...")
            merged = raw_model.merge_and_unload()
            merged.config.use_cache = True
            merged.save_pretrained(str(merged_path), safe_serialization=True)
            processor.save_pretrained(str(merged_path))
            log0(f"Merged model saved -> {merged_path}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
