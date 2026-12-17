from typing import Dict, Tuple
import numpy as np
import torch


def make_gl_cache(device: torch.device, step_counts: Tuple[int, ...] = (48, 128)):
    cache = {}
    for n in step_counts:
        nodes, weights = np.polynomial.legendre.leggauss(n)
        cache[n] = (
            torch.tensor(0.5 * (nodes + 1.0), device=device, dtype=torch.float32).view(n, 1, 1),
            torch.tensor(0.5 * weights, device=device, dtype=torch.float32).view(n, 1, 1),
        )
    return cache


def run_ig_gl(model, clean_emb, base_emb, t_id: int, d_id: int, alphas, weights, chunk_size: int = 32) -> np.ndarray:
    n_steps = alphas.shape[0]
    delta = clean_emb - base_emb
    grads = []
    for start in range(0, n_steps, chunk_size):
        a_chunk = alphas[start : start + chunk_size]
        interp = (base_emb + a_chunk * delta).detach().requires_grad_(True)
        logits = model(inputs_embeds=interp, use_cache=False).logits[:, -1, :]
        ld_sum = (logits[:, t_id] - logits[:, d_id]).sum()
        g = torch.autograd.grad(ld_sum, interp)[0]
        grads.append(g.detach())
    interp_grads = torch.cat(grads, dim=0)
    weighted_grads = (interp_grads * weights).sum(dim=0)
    return (delta[0] * weighted_grads).sum(dim=-1).cpu().numpy()


def compute_attributions(
    model,
    c_ids: torch.Tensor,
    clean_emb: torch.Tensor,
    base_emb: torch.Tensor,
    t_id: int,
    d_id: int,
    gl_cache: Dict,
    err_tol: float = 0.05,
):
    T = c_ids.shape[1]
    device = c_ids.device

    with torch.no_grad():
        out = model(c_ids, output_attentions=True, use_cache=False)
        clean_ld = (out.logits[0, -1, t_id] - out.logits[0, -1, d_id]).item()
        base_logits = model(inputs_embeds=base_emb, use_cache=False).logits
        base_ld = (base_logits[0, -1, t_id] - base_logits[0, -1, d_id]).item()

        attns = torch.stack([a[0] for a in out.attentions], dim=0)
        raw_attn = attns[-1, :, -1, :].mean(dim=0).cpu().numpy()

        A_mean = attns.mean(dim=1).double()
        eye = torch.eye(T, device=device, dtype=torch.float64).unsqueeze(0)
        A_aug = 0.5 * A_mean + 0.5 * eye
        A_aug = A_aug / A_aug.sum(dim=-1, keepdim=True)
        roll = A_aug[0]
        for l in range(1, A_aug.shape[0]):
            roll = A_aug[l] @ roll
        rollout = roll[-1, :].cpu().numpy()

    emb_gxi = clean_emb.clone().requires_grad_(True)
    logits_gxi = model(inputs_embeds=emb_gxi, use_cache=False).logits
    ld_gxi = logits_gxi[0, -1, t_id] - logits_gxi[0, -1, d_id]
    grad_gxi = torch.autograd.grad(ld_gxi, emb_gxi)[0]
    grad_x_input = (grad_gxi * emb_gxi).sum(dim=-1)[0].detach().cpu().numpy()

    ig = run_ig_gl(model, clean_emb, base_emb, t_id, d_id, *gl_cache[48])
    ig_err = abs(float(ig.sum()) - (clean_ld - base_ld))
    ig_steps = 48
    if ig_err > err_tol:
        ig = run_ig_gl(model, clean_emb, base_emb, t_id, d_id, *gl_cache[128])
        ig_err = abs(float(ig.sum()) - (clean_ld - base_ld))
        ig_steps = 128

    methods = {
        "raw_attn": raw_attn,
        "rollout": rollout,
        "grad_x_input": grad_x_input,
        "ig": ig,
    }
    return methods, clean_ld, base_ld, ig_err, ig_steps