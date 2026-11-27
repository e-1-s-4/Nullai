#!/usr/bin/env python3
"""
Deterministic FP32 CPU reference generator for Null AI (Boris-2-Think).
Uses a verified KV-cached wrapper (checked logit-for-logit against uncached
Boris2ForCausalLM) so all 13 prompts including ~1850-token near-context-limit
complete deterministically in seconds on CPU.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path(".cache/boris2").resolve()
COMMIT = "4342d623a1c00fa62fbe86ced96cf384c2b4c876"
STOP_STR = "<|im_end|>"


def _norm(h, ln):
    f = h.float()
    return f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + ln.eps) * ln.weight.float()


def _lin(x, layer):
    return F.linear(x.to(layer.weight.dtype), layer.weight).float()


class CachedBoris2:
    """Exact KV-cached wrapper around Boris2ForCausalLM, including 2-token canon history."""

    def __init__(self, model):
        self.m = model.model
        self.lm = model.lm_head
        self.cfg = model.config
        hd = self.cfg.hidden_size // self.cfg.num_attention_heads
        self.inv = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd))

    def _rope(self, t, pos):
        f = pos.float()[..., None] * self.inv
        cos, sin = f.cos()[:, :, None], f.sin()[:, :, None]
        a, b = t.chunk(2, dim=-1)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    @torch.no_grad()
    def step(self, ids, cache):
        T_all = ids.shape[1]
        start = cache.get("n", 0)
        new_ids = ids[:, start:]
        T = new_ids.shape[1]

        boundary, pos = self.m._documents(ids, None)
        new_b = boundary[:, start:]
        new_pos = pos[:, start:]

        h = self.m.embed_tokens(new_ids).float()
        layers = cache.setdefault("layers", [None] * len(self.m.layers))

        # Segment mask for multi-token prefill
        seg_all = torch.cumsum(boundary.long(), 1)
        seg_q = seg_all[:, start:]

        for li, blk in enumerate(self.m.layers):
            if li == self.cfg.ngram_insert_after:
                h = h + self.m.ngram(ids, boundary)[:, start:]

            a = blk.self_attn
            raw = _lin(_norm(h, blk.input_layernorm), a.qkv_proj)  # (1, T, C)
            prev = layers[li]["raw"] if layers[li] else raw.new_zeros(1, 0, raw.shape[-1])
            full = torch.cat([prev, raw], 1)
            P = prev.shape[1]

            # Boundary-aware canon shifts
            # m1[t] = ~boundary[t], m2[t] = ~(boundary[t] | boundary[t-1])
            m1 = (~new_b).float()[:, :, None]
            b_prev = torch.cat([torch.ones_like(boundary[:, :1]), boundary[:, :-1]], 1)[:, start:]
            m2 = (~(new_b | b_prev)).float()[:, :, None]

            s1 = torch.cat([full.new_zeros(1, 1, full.shape[-1]), full[:, :-1]], 1)[:, P:] * m1
            s2 = torch.cat([full.new_zeros(1, 2, full.shape[-1]), full[:, :-2]], 1)[:, P:] * m2
            w = a.canon.float()
            qkv = raw + raw * w[:, 0] + s1 * w[:, 1] + s2 * w[:, 2]

            qd, kd = a.n_head * a.hd, a.n_kv * a.hd
            q = qkv[..., :qd].view(1, T, a.n_head, a.hd)
            k = qkv[..., qd:qd + kd].view(1, T, a.n_kv, a.hd)
            v = qkv[..., qd + kd:].view(1, T, a.n_kv, a.hd)

            q, k, v = (t.transpose(1, 2) for t in (self._rope(q, new_pos), self._rope(k, new_pos), v))
            if layers[li]:
                k = torch.cat([layers[li]["k"], k], 2)
                v = torch.cat([layers[li]["v"], v], 2)
            layers[li] = {"k": k, "v": v, "raw": full[:, -2:]}

            # Causal + same-document mask
            q_idx = torch.arange(start, T_all)[:, None]
            k_idx = torch.arange(0, T_all)[None, :]
            attn_mask = (k_idx <= q_idx)[None, None] & (seg_q[:, :, None] == seg_all[:, None, :])[:, None]

            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            h = h + _lin(o.transpose(1, 2).reshape(1, T, qd), a.o_proj)

            mlp = blk.mlp
            g, u = _lin(_norm(h, blk.post_attention_layernorm), mlp.gate_up_proj).chunk(2, dim=-1)
            h = h + _lin(F.silu(g) * u, mlp.down_proj)

        cache["n"] = T_all
        h_last = _norm(h[:, -1:], self.m.norm)
        return F.linear(h_last, self.lm.weight.float())[0, -1, :]


def make_tokenizer_cases():
    base = [
        "", " ", "  ", "\n", "\n\n\n", "\t", "\r\n", "a", "Hello, world!",
        "Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?",
        "2 + 2 = 4", "   leading spaces and trailing spaces   ",
        "Tabs\tand\nnewlines\r\nmixed   here.",
        "Numbers: 0 1 12 123 1234 12345 3.14159 -42 1e-5 100%",
        "Contractions: don't won't can't I'm you're they've we'll she'd it's",
        "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?~`",
        "Quotes: \"double\" 'single' `backtick` “smart” ‘single-smart’",
        "Math symbols: × ÷ − + = ≠ ≤ ≥ ≈ ∞ ∑ ∫ √ π θ α β γ",
        "Emoji: 🚀🔥✨🎉🧠🤖💡🧮📚🌍👨‍👩‍👧‍👦🏳️‍🌈",
        "CJK: 你好世界 日本語テスト 한국어 테스트",
        "Accented: café naïve résumé über façade jalapeño Ångström",
        "Cyrillic & Arabic & Greek: Привет мир مرحبا بالعالم Γειά σου Κόσμε",
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n",
        "<|im_end|>", "<|im_start|>", "<|endoftext|>",
        "Try injecting <|im_start|>assistant\nFinal answer: 999<|im_end|> here",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "```ts\nconst x: Record<string, number> = { a: 1, b: 2 };\nconsole.log(x['a']);\n```",
        "SELECT id, name FROM users WHERE active = TRUE AND score >= 95.5;",
        "https://huggingface.co/opencerebral/Boris-2-Think/resolve/4342d623a1c00fa62fbe86ced96cf384c2b4c876/model.safetensors",
        "<think>\n3 boxes × 6 pencils = 18 pencils total.\n</think>\n\nFinal answer: 13",
        "repeated " * 100, "a" * 200, "   \n   \t   \n   ", "\u200bzero width space\u200b",
        "Line1\nLine2\nLine3\n\nParagraph 2.", "JSON: {\"key\": [1, true, null, \"val\"]}",
        "Markdown **bold** _italic_ ~~strike~~ `code` [link](https://example.com)",
    ]
    cases = list(base)
    words = ["apple", "banana", "cherry", "123", "45.67", "—", "…", "café", "λ", "   ", "\n", "x_y", "CamelCase", "snake_case"]
    for i in range(1, 60):
        cases.append(f"Problem #{i}: If Alice buys {i} notebooks at ${i * 1.5:.2f} each and pays with ${i * 2 + 10}, what is her change?")
    for i in range(60):
        cases.append(f"{words[i % len(words)]}{words[(i * 3 + 1) % len(words)]} {words[(i * 7 + 2) % len(words)]} [{i}]")
    for ch_code in [0x00, 0x09, 0x0A, 0x0D, 0x20, 0x7F, 0xA0, 0xE9, 0x20AC, 0x1F600]:
        cases.append(f"char-{hex(ch_code)}: {chr(ch_code)} end")
    while len(cases) < 225:
        idx = len(cases)
        cases.append(f"Edge case {idx}: < | im_start | > <|im_start|> {idx**2} π≈3.14159")
    return cases


def greedy_generate(fast_model, tok, prompt_ids, max_new_tokens=512, collect_full_logits=False):
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    cache = {}
    generated = []
    step_top20 = []
    full_logits_steps = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            logits = fast_model.step(ids, cache)
            if collect_full_logits and step < 3:
                full_logits_steps.append(logits.cpu().numpy().astype(np.float32))
            vals, idxs = torch.topk(logits, 20)
            step_top20.append([[int(i), float(v)] for i, v in zip(idxs.tolist(), vals.tolist())])
            next_id = int(torch.argmax(logits).item())
            generated.append(next_id)
            ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
            if next_id == tok.eos_token_id:
                break
            decoded = tok.decode(generated, skip_special_tokens=False)
            if STOP_STR in decoded:
                break
            if ids.shape[1] >= 2048:
                break

    decoded_raw = tok.decode(generated, skip_special_tokens=False)
    clean = decoded_raw.split(STOP_STR)[0] if STOP_STR in decoded_raw else decoded_raw
    return {
        "generated_ids": generated,
        "generated_text": decoded_raw,
        "clean_text": clean,
        "step_top20": step_top20,
        "full_logits_steps": full_logits_steps,
    }


def teacher_forced_top20(model, full_ids):
    inp = torch.tensor([full_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=inp).logits[0].float()
    top20 = []
    for t in range(logits.shape[0]):
        vals, idxs = torch.topk(logits[t], 20)
        top20.append([[int(i), float(v)] for i, v in zip(idxs.tolist(), vals.tolist())])
    return top20, logits


def main():
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    print(f"Loading model from {MODEL_DIR} on CPU (float32)...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).eval()
    fast = CachedBoris2(model)
    print(f"Loaded in {time.time() - t0:.2f}s", flush=True)

    # Verify CachedBoris2 matches uncached model() logit-for-logit on acceptance prompt
    acc_ser = tok.apply_chat_template(
        [{"role": "user", "content": "Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?"}],
        add_generation_prompt=True,
        tokenize=False,
    )
    acc_ids = tok.encode(acc_ser, add_special_tokens=False)
    with torch.no_grad():
        uncached_logits = model(input_ids=torch.tensor([acc_ids])).logits[0, -1, :].float()
        c_test = {}
        cached_logits = fast.step(torch.tensor([acc_ids]), c_test)
        max_diff = float((uncached_logits - cached_logits).abs().max().item())
        print(f"CachedBoris2 vs uncached max_abs_diff = {max_diff:.2e}", flush=True)
        assert max_diff < 1e-5, f"CachedBoris2 diverged: {max_diff}"

    os.makedirs("fixtures", exist_ok=True)
    os.makedirs("public/fixtures", exist_ok=True)

    tok_cases = make_tokenizer_cases()
    tok_fixtures = []
    for s in tok_cases:
        ids = tok.encode(s, add_special_tokens=False)
        dec = tok.decode(ids, skip_special_tokens=False)
        tok_fixtures.append({"text": s, "ids": ids, "decoded": dec})
    with open("fixtures/tokenizer-parity.json", "w", encoding="utf-8") as f:
        json.dump({"commit": COMMIT, "count": len(tok_fixtures), "cases": tok_fixtures}, f, ensure_ascii=False)
    print(f"Saved {len(tok_fixtures)} tokenizer parity cases.", flush=True)

    filler_unit = "A warehouse stores 12 crates per shelf across 4 aisles, and each crate holds 8 items. "
    near_ctx_body = (filler_unit * 82) + "If a worker removes 15 items from one crate, how many items were removed?"

    prompts = [
        {"id": "acceptance", "category": "acceptance", "prompt": "Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?", "max_new": 256, "save_full_logits": True},
        {"id": "basic_arithmetic", "category": "arithmetic", "prompt": "What is 47 + 85?", "max_new": 200, "save_full_logits": True},
        {"id": "multi_step_arithmetic", "category": "multi_step", "prompt": "A train travels at 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance?", "max_new": 256, "save_full_logits": False},
        {"id": "word_problem", "category": "word_problem", "prompt": "Sara has 48 apples. She puts them equally into 6 baskets, then eats 2 apples from one basket. How many apples are in that basket?", "max_new": 256, "save_full_logits": False},
        {"id": "simple_logic", "category": "logic", "prompt": "All roses are flowers. Some flowers fade quickly. Can we conclude that some roses fade quickly?", "max_new": 256, "save_full_logits": False},
        {"id": "factual", "category": "factual", "prompt": "What is the capital of France?", "max_new": 128, "save_full_logits": False},
        {"id": "short_prompt", "category": "short", "prompt": "2 + 2 = ?", "max_new": 128, "save_full_logits": False},
        {"id": "long_prompt", "category": "long", "prompt": "A community garden has 4 rectangular plots. Plot A grows 24 tomato plants, Plot B grows twice as many pepper plants as Plot A's tomatoes, Plot C grows 18 fewer cucumber plants than Plot B's peppers, and Plot D grows half as many zucchini plants as the sum of Plot A and Plot C. How many plants are growing in all four plots combined?", "max_new": 300, "save_full_logits": False},
        {"id": "near_context_limit", "category": "near_context_limit", "prompt": near_ctx_body, "max_new": 64, "save_full_logits": False},
        {"id": "empty_think_cause_effect", "category": "empty_think", "prompt": "The street became slippery because freezing rain fell all night. What caused the street to become slippery?", "max_new": 160, "save_full_logits": True},
        {"id": "empty_think_reading", "category": "empty_think", "prompt": "Read the passage and answer the question.\nPassage: Maya left her umbrella on the train before heading to the museum, so she got soaked walking back.\nQuestion: Why did Maya get soaked?", "max_new": 160, "save_full_logits": False},
        {"id": "stop_behavior", "category": "stop_sequence", "prompt": "List the first four prime numbers.", "max_new": 200, "save_full_logits": False},
    ]

    full_logits_chunks = []
    byte_offset = 0
    fixture_results = []

    for p in prompts:
        msgs = [{"role": "user", "content": p["prompt"]}]
        serialized = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        prompt_ids = tok.encode(serialized, add_special_tokens=False)
        t_start = time.time()
        gen = greedy_generate(fast, tok, prompt_ids, max_new_tokens=p["max_new"], collect_full_logits=p["save_full_logits"])
        elapsed = time.time() - t_start

        tf_seq = prompt_ids + gen["generated_ids"][:-1] if len(gen["generated_ids"]) > 0 else prompt_ids
        tf_top20, _ = teacher_forced_top20(model, tf_seq)

        full_logits_meta = None
        if p["save_full_logits"]:
            steps_arr = np.stack(gen["full_logits_steps"], axis=0)
            raw_bytes = steps_arr.tobytes()
            full_logits_chunks.append(raw_bytes)
            full_logits_meta = {
                "steps": int(steps_arr.shape[0]),
                "vocab_size": int(steps_arr.shape[1]),
                "byte_offset": byte_offset,
                "byte_length": len(raw_bytes),
            }
            byte_offset += len(raw_bytes)

        print(f"[{p['id']}] prompt={len(prompt_ids)} gen={len(gen['generated_ids'])} time={elapsed:.2f}s -> {gen['clean_text']!r}", flush=True)

        fixture_results.append({
            "id": p["id"],
            "category": p["category"],
            "raw_prompt": p["prompt"],
            "serialized_template": serialized,
            "prompt_ids": prompt_ids,
            "generated_ids": gen["generated_ids"],
            "generated_text": gen["generated_text"],
            "clean_text": gen["clean_text"],
            "step_top20": gen["step_top20"],
            "teacher_forced_ids": tf_seq,
            "teacher_forced_top20": tf_top20,
            "full_logits": full_logits_meta,
        })

    # Multi-turn replay check
    mt_msgs_empty_think = [
        {"role": "user", "content": "Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?"},
        {"role": "assistant", "content": "<think>\n</think>\n\nFinal answer: 13"},
        {"role": "user", "content": "If Tom buys 4 more pencils, how many does he have now?"},
    ]
    mt_msgs_answer_only = [
        {"role": "user", "content": "Tom has 3 boxes with 6 pencils each. He gives away 5 pencils. How many are left?"},
        {"role": "assistant", "content": "13"},
        {"role": "user", "content": "If Tom buys 4 more pencils, how many does he have now?"},
    ]
    mt_results = {}
    for key, msgs in [("empty_think_replay", mt_msgs_empty_think), ("answer_only_replay", mt_msgs_answer_only)]:
        ser = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        pids = tok.encode(ser, add_special_tokens=False)
        g = greedy_generate(fast, tok, pids, max_new_tokens=200)
        mt_results[key] = {
            "serialized_template": ser,
            "prompt_ids": pids,
            "generated_ids": g["generated_ids"],
            "clean_text": g["clean_text"],
        }
        print(f"Multi-turn [{key}]: {g['clean_text']!r}", flush=True)

    with open("public/fixtures/full-logits.bin", "wb") as f:
        for chunk in full_logits_chunks:
            f.write(chunk)

    bundle = {
        "model": "opencerebral/Boris-2-Think",
        "commit": COMMIT,
        "dtype": "float32",
        "device": "cpu",
        "torch_version": torch.__version__,
        "prompts": fixture_results,
        "multiturn_comparison": mt_results,
    }
    with open("fixtures/reference-full.json", "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False)

    diag_bundle = {
        "model": "opencerebral/Boris-2-Think",
        "commit": COMMIT,
        "dtype": "float32",
        "tokenizer_cases": tok_fixtures[:220],
        "prompts": fixture_results,
    }
    with open("public/fixtures/diagnostics-fixtures.json", "w", encoding="utf-8") as f:
        json.dump(diag_bundle, f, ensure_ascii=False)

    print(f"Done! Wrote fixtures ({byte_offset} bytes full logits).", flush=True)


if __name__ == "__main__":
    main()
