import math
from collections import defaultdict
from typing import Dict, List
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from tqdm.auto import tqdm

from .attributions import compute_attributions, make_gl_cache
from .datasets import DELIMITER_STRS, EvalSample
from .hooks import GPT2HookEngine


def evaluate_token_benchmark(model, tokenizer, dataset: List[EvalSample], device: torch.device):
    vocab_mean_emb = model.transformer.wte.weight.mean(dim=0, keepdim=True).unsqueeze(0).detach()
    gl_cache = make_gl_cache(device)
    records = []

    for idx, sample in enumerate(tqdm(dataset, desc=f"Token [{dataset[0].task.upper()}]")):
        c_ids_list = tokenizer.encode(sample.clean_prompt, add_special_tokens=False)
        x_ids_list = tokenizer.encode(sample.corrupt_prompt, add_special_tokens=False)
        c_ids = torch.tensor([c_ids_list], device=device)
        x_ids = torch.tensor([x_ids_list], device=device)
        T = len(c_ids_list)
        t_id, d_id = sample.target_token_id, sample.distractor_token_id

        clean_emb = model.transformer.wte(c_ids).detach()
        corrupt_emb = model.transformer.wte(x_ids).detach()
        base_emb = vocab_mean_emb.expand(1, T, -1)
        zero_emb = torch.zeros_like(clean_emb)

        methods, clean_ld, base_ld, ig_err, ig_steps = compute_attributions(
            model, c_ids, clean_emb, base_emb, t_id, d_id, gl_cache
        )

        # Single-token causal patching
        causal = {}
        with torch.no_grad():
            diag = torch.arange(T, device=device)
            for mode, repl in [("mean_abl", base_emb), ("zero_abl", zero_emb), ("corrupt_patch", corrupt_emb)]:
                b_emb = clean_emb.expand(T, T, -1).clone()
                b_emb[diag, diag, :] = repl[0, diag, :]
                lds = []
                for s in range(0, T, 32):
                    lg = model(inputs_embeds=b_emb[s : s + 32], use_cache=False).logits[:, -1, :]
                    lds.append((lg[:, t_id] - lg[:, d_id]).cpu().numpy())
                causal[mode] = clean_ld - np.concatenate(lds)

        # Comprehensiveness & Sufficiency (position-preserving vocab_mean substitution)
        rng = np.random.default_rng(1000 + idx)
        score_map = {**methods, "oracle_mean": causal["mean_abl"], "random": rng.random(T)}
        k_fracs = (0.10, 0.20, 0.30)
        k_counts = [max(1, int(math.ceil(T * f))) for f in k_fracs]

        masked_batches, batch_keys = [], []
        for m_name, scores in score_map.items():
            order = np.argsort(-scores)
            for frac, k in zip(k_fracs, k_counts):
                top_k = order[:k]
                comp_emb = clean_emb[0].clone()
                comp_emb[top_k] = base_emb[0, top_k]
                masked_batches.append(comp_emb)
                batch_keys.append(("comp", m_name, frac))

                suff_emb = base_emb[0].clone()
                suff_emb[top_k] = clean_emb[0, top_k]
                masked_batches.append(suff_emb)
                batch_keys.append(("suff", m_name, frac))

        comp_scores = {m: {} for m in score_map}
        suff_scores = {m: {} for m in score_map}
        with torch.no_grad():
            all_masked = torch.stack(masked_batches, dim=0)
            masked_lds = []
            for s in range(0, all_masked.shape[0], 32):
                lg = model(inputs_embeds=all_masked[s : s + 32], use_cache=False).logits[:, -1, :]
                masked_lds.append((lg[:, t_id] - lg[:, d_id]).cpu().numpy())
            masked_lds = np.concatenate(masked_lds)

        for (kind, m_name, frac), ld_val in zip(batch_keys, masked_lds):
            drop = clean_ld - float(ld_val)
            (comp_scores if kind == "comp" else suff_scores)[m_name][frac] = drop

        # Spearman rank correlation
        spearman_mag, spearman_signed = {}, {}
        for m_name, scores in methods.items():
            spearman_mag[m_name], spearman_signed[m_name] = {}, {}
            for c_name, c_vals in causal.items():
                r_m = spearmanr(np.abs(scores), np.abs(c_vals)).statistic
                r_s = spearmanr(scores, c_vals).statistic
                spearman_mag[m_name][c_name] = 0.0 if np.isnan(r_m) else float(r_m)
                spearman_signed[m_name][c_name] = 0.0 if np.isnan(r_s) else float(r_s)

        # Role mass leakage
        tok_strs = [tokenizer.decode([tid]) for tid in c_ids_list]
        delim_idx = [i for i, s in enumerate(tok_strs) if s in DELIMITER_STRS and i != 0]
        if sample.task == "ioi":
            crit_idx = list(set(sample.meta["io_pos"] + sample.meta["s_pos"]))
        else:
            crit_idx = list({
                sample.meta["target_key_pos"],
                sample.meta["target_val_pos"],
                sample.meta["query_key_pos"],
            })

        mass_shares = {}
        for name, arr in {**methods, **causal}.items():
            abs_arr = np.abs(arr)
            denom = float(abs_arr.sum()) + 1e-12
            mass_shares[name] = {
                "sink_pos0": float(abs_arr[0] / denom),
                "delimiters": float(abs_arr[delim_idx].sum() / denom) if delim_idx else 0.0,
                "task_critical": float(abs_arr[crit_idx].sum() / denom) if crit_idx else 0.0,
            }

        records.append({
            "task": sample.task,
            "clean_ld": clean_ld,
            "base_ld": base_ld,
            "correct": int(clean_ld > 0),
            "meta": sample.meta,
            "ig_err": ig_err,
            "ig_steps": ig_steps,
            "attributions": methods,
            "causal": causal,
            "spearman_mag": spearman_mag,
            "spearman_signed": spearman_signed,
            "comp": comp_scores,
            "suff": suff_scores,
            "mass_shares": mass_shares,
        })

    return records


@torch.no_grad()
def run_head_patching(
    engine: GPT2HookEngine,
    tokenizer,
    dataset: List[EvalSample],
    device: torch.device,
    n_prompts: int = 160,
    batch_size: int = 32,
) -> Dict:
    if dataset[0].task == "retrieval":
        per_slot = n_prompts // 8
        subset = [s for slot in range(8) for s in [x for x in dataset if x.meta["key_slot"] == slot][:per_slot]]
    else:
        subset = dataset[:n_prompts]

    L, H = engine.n_layer, engine.n_head
    causal_signed = np.zeros((L, H), dtype=np.float64)
    causal_abs = np.zeros((L, H), dtype=np.float64)
    sink_last = np.zeros((L, H), dtype=np.float64)
    sink_all = np.zeros((L, H), dtype=np.float64)
    delim_last = np.zeros((L, H), dtype=np.float64)
    crit_last = np.zeros((L, H), dtype=np.float64)

    by_len = defaultdict(list)
    for s in subset:
        by_len[s.meta["seq_len"]].append(s)
    batches = [grp[i : i + batch_size] for grp in by_len.values() for i in range(0, len(grp), batch_size)]

    pbar = tqdm(total=len(batches) * L, desc=f"Head [{dataset[0].task.upper()}]")
    for batch in batches:
        B = len(batch)
        c_lists = [tokenizer.encode(s.clean_prompt, add_special_tokens=False) for s in batch]
        x_lists = [tokenizer.encode(s.corrupt_prompt, add_special_tokens=False) for s in batch]
        c_ids = torch.tensor(c_lists, device=device)
        x_ids = torch.tensor(x_lists, device=device)
        T = c_ids.shape[1]

        t_ids = torch.tensor([s.target_token_id for s in batch], device=device)
        d_ids = torch.tensor([s.distractor_token_id for s in batch], device=device)
        b_idx = torch.arange(B, device=device)

        delim_mask = torch.zeros((B, T), device=device)
        crit_mask = torch.zeros((B, T), device=device)
        for i, (s, ids_l) in enumerate(zip(batch, c_lists)):
            for pos, tid in enumerate(ids_l):
                if pos != 0 and tokenizer.decode([tid]) in DELIMITER_STRS:
                    delim_mask[i, pos] = 1.0
            c_pos = (
                set(s.meta["io_pos"] + s.meta["s_pos"])
                if s.task == "ioi"
                else {s.meta["target_key_pos"], s.meta["target_val_pos"], s.meta["query_key_pos"]}
            )
            for pos in c_pos:
                crit_mask[i, pos] = 1.0

        out_clean = engine.model(c_ids, output_attentions=True, use_cache=False)
        clean_ld = out_clean.logits[b_idx, -1, t_ids] - out_clean.logits[b_idx, -1, d_ids]
        attns = torch.stack(out_clean.attentions, dim=0)
        attns_last = attns[:, :, :, -1, :]

        sink_last += attns_last[:, :, :, 0].sum(dim=1).cpu().numpy()
        sink_all += attns[:, :, :, 1:, 0].mean(dim=-1).sum(dim=1).cpu().numpy()
        delim_last += (attns_last * delim_mask[None, :, None, :]).sum(dim=-1).sum(dim=1).cpu().numpy()
        crit_last += (attns_last * crit_mask[None, :, None, :]).sum(dim=-1).sum(dim=1).cpu().numpy()
        del out_clean, attns, attns_last

        _, corrupt_cache = engine.run_with_cache(x_ids, cache_names=[f"attn_z.{l}" for l in range(L)])
        for l in range(L):
            cz = corrupt_cache[f"attn_z.{l}"]
            key = f"attn_z.{l}"
            for h in range(H):
                def _patch(z, _h=h, _cz=cz):
                    z[:, :, _h, :] = _cz[:, :, _h, :]
                    return z

                with engine.hooks(patch_fns={key: _patch}):
                    p_logits = engine.model(c_ids, use_cache=False).logits[:, -1, :]
                eff = clean_ld - (p_logits[b_idx, t_ids] - p_logits[b_idx, d_ids])
                causal_signed[l, h] += eff.sum().item()
                causal_abs[l, h] += eff.abs().sum().item()
            pbar.update(1)
        del corrupt_cache
        torch.cuda.empty_cache()

    pbar.close()
    n = len(subset)
    return {
        "n_prompts": n,
        "causal_signed": causal_signed / n,
        "causal_abs": causal_abs / n,
        "sink_last": sink_last / n,
        "sink_all": sink_all / n,
        "delim_last": delim_last / n,
        "crit_last": crit_last / n,
    }


def compute_wilcoxon_summary(records: List[Dict]) -> Dict:
    out = {}
    metrics = [
        ("Spearman |ρ| (MeanAbl)", lambda r, m: r["spearman_mag"][m]["mean_abl"]),
        ("Comp@10% (↑ better)",    lambda r, m: r["comp"][m][0.10]),
        ("Suff@30% (↓ better)",    lambda r, m: r["suff"][m][0.30]),
    ]
    for name, fn in metrics:
        ig_vals = np.array([fn(r, "ig") for r in records])
        out[name] = {}
        for other in ("raw_attn", "grad_x_input", "rollout"):
            ot_vals = np.array([fn(r, other) for r in records])
            diff = ig_vals - ot_vals
            _, pval = wilcoxon(diff)
            out[name][other] = {
                "ig_mean": float(ig_vals.mean()),
                "other_mean": float(ot_vals.mean()),
                "delta": float(diff.mean()),
                "p_value": float(pval),
            }
    return out