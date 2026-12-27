"""What does the paper's own model cost to train and to run? Timed on Modal with the paper's own code.

The paper states its hardware (one RTX PRO 4500 Blackwell, 32 GB) but no training or inference time,
and publishes no trained weights. So this script runs the training step and the generation call of
the paper's repository (scripts/train_mae.py at the pinned commit, imported unchanged) with the
settings of its configs/mae_v3.yml, and times them:

- the geometry input is random numbers of the right shape (1,024 curvature disks of 32x32x6 per
  piece): the time of a step does not depend on what the numbers are
- the text is real: the paper's prompt and target JSONs built from rows of the public captions.csv
- nothing is learned; only seconds per step and memory are recorded

Not timed, so the totals are a lower bound: turning a mesh into curvature disks (CPU), reading the
cached disks, the validation pass every 200 optimiser steps, checkpoints, and writing the labels.

    modal run time-paper-model-training-and-inference-steps-on-modal.py                  # train, then generate
    modal run time-paper-model-training-and-inference-steps-on-modal.py --step generate   # train | generate
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
RAW = "https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"
SCRIPTS = "/opt/paper_scripts"
CONFIG = "/root/data/paper-repo-files-at-commit-f9ca4d1/mae_v3.yml"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
GPU = "L40S"                 # 48 GB; the paper used a 32 GB RTX PRO 4500 Blackwell
WARM_UP, TIMED = 8, 24       # training steps of two pieces each; the optimiser steps every 8
PAPER_CAPTIONS, PAPER_TRAIN_SHARE = 25_128, 0.8     # as printed in the paper


def download_model():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)


app = modal.App("fracture-caption-paper-model-cost")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "transformers", "accelerate", "pillow", "huggingface_hub", "peft", "bitsandbytes", "pyyaml")
    .run_function(download_model)
    .run_commands(f"mkdir -p {SCRIPTS} && python -c \"import urllib.request as u; "
                  f"[u.urlretrieve('{RAW}/scripts/' + n, '{SCRIPTS}/' + n) for n in ('train_mae.py', 'run_config.py')]\"")
    .add_local_dir(HERE / "data", "/root/data")
)


def load_paper_parts(four_bit: bool):
    """The language model with LoRA, the curvature token encoder and the tokenizer, built as in the paper's train_mae.py."""
    import sys

    import torch
    import yaml
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    sys.path.insert(0, SCRIPTS)
    import train_mae as paper

    cfg = yaml.safe_load(open(CONFIG))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantised = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16) if four_bit else None
    llm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=quantised, torch_dtype=None if four_bit else torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa")
    lora = cfg["lora"]
    llm = get_peft_model(llm, LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora["lora_r"], lora_alpha=lora["lora_alpha"],
                                         lora_dropout=lora["lora_dropout"], target_modules=lora["lora_target_modules"], bias="none"))
    enc, geo = cfg["encoder"], cfg["geometry"]
    projector = paper.GeometryProjector(
        c_in=geo["curv_channels"], d_grid=geo["disk_grid"], d_model=llm.config.text_config.hidden_size,
        pos_enc_dim=paper.pos_enc_dim_for(geo["fourier_bands"]), hidden=enc["proj_hidden"], n_heads=enc["mae_n_heads"],
        enc_layers=enc["mae_enc_layers"], dec_layers=enc["mae_dec_layers"], mask_ratio=enc["mae_mask_ratio"],
        dropout=enc["proj_dropout"], chunk_size=enc["mae_chunk_size"]).to("cuda")
    return paper, cfg, tokenizer, llm, projector


def public_label_rows(n: int) -> list[dict]:
    import csv
    import random

    with open("/root/data/captions.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return random.Random(0).sample(rows, n)


@app.function(image=image, gpu=GPU, timeout=3600, memory=32768)
def time_training_steps() -> dict:
    import time
    from types import SimpleNamespace

    import torch

    paper, cfg, tokenizer, llm, projector = load_paper_parts(four_bit=True)
    train, geo, enc = cfg["train"], cfg["geometry"], cfg["encoder"]
    llm.config.use_cache = False
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_params = [p for n, p in llm.named_parameters() if "lora_" in n]
    optimizer = torch.optim.AdamW([{"params": list(projector.parameters()), "lr": train["proj_lr"]},
                                   {"params": lora_params, "lr": train["lr"]}], weight_decay=train["weight_decay"])
    fields = cfg["prompt"]["target_fields"]
    generator = torch.Generator().manual_seed(0)
    samples = [SimpleNamespace(data=torch.randn(geo["n_fps"], 6, geo["disk_grid"], geo["disk_grid"], generator=generator),
                               pos_enc=torch.randn(geo["n_fps"], paper.pos_enc_dim_for(geo["fourier_bands"]), generator=generator),
                               x="", caption=row["caption"], meta={f: row.get(f, "") for f in paper.meta_cols_for(fields)})
               for row in public_label_rows(2 * (WARM_UP + TIMED))]
    llm.train()
    projector.train()
    phases, tokens = {}, []
    for phase, lora_trains in (("stage_1_encoder_only", False), ("stage_2_encoder_and_lora", True)):
        for parameter in lora_params:
            parameter.requires_grad_(lora_trains)
        optimizer.zero_grad()
        torch.cuda.reset_peak_memory_stats()
        for step in range(WARM_UP + TIMED):
            if step == WARM_UP:
                torch.cuda.synchronize()
                started = time.time()
            patches, pos_enc, input_ids, labels, attn_mask, n_geo = paper.collate_and_tokenise(
                samples[2 * step:2 * step + train["batch"]], tokenizer, list(range(geo["curv_channels"])), train["max_seq_len"],
                torch.device("cuda"), target_fields=fields)
            result = paper.forward_with_geo_prefix(llm, projector, patches, pos_enc, input_ids, labels, attn_mask, n_geo,
                                                   geo_div_lam=train["div_lam"], mae_lam=enc["mae_lam"], max_geo_tokens=enc["max_geo_tokens"])
            (result.loss / train["grad_accum"]).backward()
            tokens.append(int(input_ids.shape[1]) + int(result.geo_embeds.shape[1]))
            if (step + 1) % train["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(list(projector.parameters()), train["grad_clip"])
                if lora_trains:
                    torch.nn.utils.clip_grad_norm_(lora_params, train["grad_clip"])
                optimizer.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
        torch.cuda.synchronize()
        phases[phase] = {"seconds_per_step_of_two_pieces": round((time.time() - started) / TIMED, 3),
                         "peak_gpu_gigabytes": round(torch.cuda.max_memory_allocated() / 2**30, 1), "last_loss": round(float(result.loss), 3)}
        print(phase, phases[phase], flush=True)
    return {"gpu": torch.cuda.get_device_name(0), "four_bit_base": True, "timed_steps_per_stage": TIMED, "phases": phases,
            "tokens_per_sequence_mean": round(sum(tokens) / len(tokens)), "geometry_tokens": int(result.geo_embeds.shape[1]),
            "weights": {"language_model": sum(p.numel() for n, p in llm.named_parameters() if "lora_" not in n),
                        "lora": sum(p.numel() for p in lora_params), "curvature_token_encoder": sum(p.numel() for p in projector.parameters())},
            "config": {"epochs": train["epochs"], "batch": train["batch"], "grad_accum": train["grad_accum"],
                       "freeze_lm_steps": train["freeze_lm_steps"], "val_split": cfg["data"]["val_split"]}}


@app.function(image=image, gpu=GPU, timeout=3600, memory=32768)
def time_generation(pieces: int = 12) -> dict:
    """The generation call of the paper's scripts/infer_mae.py (generate_captions): two sampled captions per piece.
    The weights are untrained, so the answer is made exactly as long as the paper's target JSONs are on average."""
    import time

    import torch

    paper, cfg, tokenizer, llm, projector = load_paper_parts(four_bit=False)      # infer.load_4bit is false in the paper's config
    infer, geo, enc = cfg["infer"], cfg["geometry"], cfg["encoder"]
    fields = cfg["prompt"]["target_fields"]
    llm.config.use_cache = True
    llm.eval()
    projector.mask_ratio = 0.0
    projector.eval()
    targets = [paper.build_target_json({f: row.get(f, "") for f in paper.meta_cols_for(fields)}, row["caption"], "", fields)
               for row in public_label_rows(500)]
    answer_tokens = round(sum(len(tokenizer(t, add_special_tokens=False).input_ids) + 1 for t in targets) / len(targets))
    prompt_ids = tokenizer(paper.build_chat_text("", tokenizer), add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    generator = torch.Generator().manual_seed(0)
    seconds = {"curvature_token_encoder": [], "language_model": []}
    with torch.no_grad():
        for piece in range(pieces + 1):                                   # the first piece is warm-up
            patches = torch.randn(1, geo["n_fps"], geo["curv_channels"], geo["disk_grid"], geo["disk_grid"], generator=generator).to("cuda")
            pos_enc = torch.randn(1, geo["n_fps"], paper.pos_enc_dim_for(geo["fourier_bands"]), generator=generator).to("cuda")
            torch.cuda.synchronize()
            started = time.time()
            geo_embeds = projector(patches, pos_enc)
            torch.cuda.synchronize()
            encoded = time.time()
            text_embeds = paper._get_embed_tokens(llm)(prompt_ids)
            full = torch.cat([paper.pool_geo_tokens(geo_embeds.to(text_embeds.dtype), enc["max_geo_tokens"]), text_embeds], dim=1)
            out = llm.generate(inputs_embeds=full, attention_mask=torch.ones(1, full.shape[1], dtype=torch.long, device="cuda"),
                               max_new_tokens=answer_tokens, min_new_tokens=answer_tokens, do_sample=True,
                               temperature=infer["temperature"], top_p=infer["top_p"], num_return_sequences=infer["num_samples"],
                               pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            if piece:
                seconds["curvature_token_encoder"].append(encoded - started)
                seconds["language_model"].append(time.time() - encoded)
    mean = {k: round(sum(v) / len(v), 3) for k, v in seconds.items()}
    return {"gpu": torch.cuda.get_device_name(0), "four_bit_base": False, "pieces_timed": pieces, "captions_per_piece": infer["num_samples"],
            "answer_tokens": answer_tokens, "prompt_tokens": int(full.shape[1]), "generated_shape": list(out.shape),
            "seconds_per_piece": {**mean, "total": round(sum(mean.values()), 3)},
            "peak_gpu_gigabytes": round(torch.cuda.max_memory_allocated() / 2**30, 1)}


def training_estimate(training: dict) -> dict:
    """Seconds per step x the number of steps the paper's config implies. Validation passes are left out."""
    config = training["config"]
    rows = int(PAPER_CAPTIONS * PAPER_TRAIN_SHARE * (1 - config["val_split"]))
    steps = config["epochs"] * (rows // config["batch"])
    stage_1 = min(config["freeze_lm_steps"] * config["grad_accum"], steps)
    seconds = (stage_1 * training["phases"]["stage_1_encoder_only"]["seconds_per_step_of_two_pieces"]
               + (steps - stage_1) * training["phases"]["stage_2_encoder_and_lora"]["seconds_per_step_of_two_pieces"])
    return {"training_rows": rows, "steps_of_two_pieces": steps, "of_which_stage_1": stage_1, "gpu_hours": round(seconds / 3600, 1)}


@app.local_entrypoint()
def main(step: str = "all"):
    target = HERE / "results" / "paper-model-cost-timed-with-paper-code.json"
    result = json.loads(target.read_text()) if target.exists() else {}
    if step in ("all", "train"):
        result["training"] = time_training_steps.remote()
        result["training_estimate"] = training_estimate(result["training"])
    if step in ("all", "generate"):
        result["generation"] = time_generation.remote()
    target.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
