"""Multi-GPU BF16 OpenAI-compatible VLM server for MAI-Gym-9B (Qwen3_5ForConditionalGeneration).

Spawns one dedicated OS process per GPU via `multiprocessing` (`spawn`), eliminating Python GIL
contention and PyTorch lazy-linalg thread races while achieving true N-GPU parallel throughput.
"""
from __future__ import annotations

import argparse
import base64
import io
import multiprocessing as mp
import os
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException


def _gpu_worker_main(
    gpu_id: int,
    model_path: str,
    max_image_pixels: int,
    req_q: mp.Queue,
    resp_q: mp.Queue,
    ready_q: mp.Queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_KERNELS"] = "0"
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = torch.device("cuda:0")
    print(f"[serve_hf][GPU {gpu_id}] Loading {model_path} in separate process (pid={os.getpid()})...", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["longest_edge"] = max_image_pixels

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            use_kernels=False,
        ).to(device)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
    model.eval()
    print(f"[serve_hf][GPU {gpu_id}] Ready!", flush=True)
    ready_q.put(gpu_id)

    while True:
        item = req_q.get()
        if item is None:
            break
        req_id, req = item
        try:
            turns: list[dict[str, Any]] = []
            images: list[Image.Image] = []
            for msg in req["messages"]:
                content = msg["content"]
                if isinstance(content, str):
                    turns.append({"role": msg["role"], "content": content})
                    continue
                parts: list[dict[str, Any]] = []
                for blk in content:
                    if blk.get("type") == "text":
                        parts.append({"type": "text", "text": blk["text"]})
                    elif blk.get("type") == "image_url":
                        url = blk["image_url"]["url"]
                        _, b64 = url.split(",", 1)
                        with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                            images.append(im.convert("RGB"))
                        parts.append({"type": "image"})
                turns.append({"role": msg["role"], "content": parts})

            ct_kwargs = req.get("chat_template_kwargs") or {}
            enable_thinking = bool(ct_kwargs.get("enable_thinking", False))
            try:
                text = processor.apply_chat_template(
                    turns,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                text = processor.apply_chat_template(
                    turns,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = processor(
                text=[text],
                images=images if images else None,
                padding=True,
                return_tensors="pt",
            ).to(device)

            max_new = int(req.get("max_tokens", 160))
            temp = float(req.get("temperature", 0.0))
            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new, "use_cache": True}
            if temp <= 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temp

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_ids = model.generate(**inputs, **gen_kwargs)

            new_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            decoded = processor.batch_decode(new_ids, skip_special_tokens=False)[0]
            ans = decoded.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
            resp_q.put((req_id, True, ans))
        except Exception as exc:
            resp_q.put((req_id, False, f"{type(exc).__name__}: {exc}"))


class MultiProcessGpuPool:
    def __init__(self, model_path: str, gpu_ids: list[int], max_image_pixels: int = 1280 * 800 * 2) -> None:
        ctx = mp.get_context("spawn")
        self.req_q: mp.Queue = ctx.Queue()
        self.resp_q: mp.Queue = ctx.Queue()
        ready_q: mp.Queue = ctx.Queue()
        self.procs: list[mp.Process] = []
        self._pending: dict[str, Future] = {}
        self._lock = threading.Lock()

        for gid in gpu_ids:
            p = ctx.Process(
                target=_gpu_worker_main,
                args=(gid, model_path, max_image_pixels, self.req_q, self.resp_q, ready_q),
                daemon=True,
            )
            p.start()
            self.procs.append(p)

        for _ in gpu_ids:
            ready_q.get()
        print(f"[serve_hf] All {len(gpu_ids)} multiprocess GPU workers ready: {gpu_ids}", flush=True)

        t = threading.Thread(target=self._collector, daemon=True)
        t.start()

    def _collector(self) -> None:
        while True:
            req_id, ok, payload = self.resp_q.get()
            with self._lock:
                fut = self._pending.pop(req_id, None)
            if fut is not None and not fut.done():
                if ok:
                    fut.set_result(payload)
                else:
                    fut.set_exception(RuntimeError(payload))

    def submit(self, req: dict[str, Any]) -> str:
        req_id = uuid.uuid4().hex
        fut: Future = Future()
        with self._lock:
            self._pending[req_id] = fut
        self.req_q.put((req_id, req))
        return fut.result(timeout=300)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default="mai-gym-9b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8802)
    ap.add_argument("--gpus", default="0,1,2,3")
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    pool = MultiProcessGpuPool(args.model, gpu_ids)
    app = FastAPI()

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": args.served_model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(req: dict[str, Any]) -> dict[str, Any]:
        try:
            content = pool.submit(req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "id": f"chatcmpl-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.get("model", args.served_model_name),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
        }

    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
