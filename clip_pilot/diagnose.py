"""Fixed-batch diagnostic: how far apart are the two places of the clipped term.

For each sampled batch and each arm the model starts from the initial weights and takes K steps
under that arm. Before every step both gradients are computed at the current weights, so the rows
show the difference between the two forms after 0, 1, ..., K updates. No training run: the weights
are reset for every batch and arm.
"""

import argparse
import json

import torch

import common


def both_gradients(model, params, batch, eps):
    grads = {arm: [torch.zeros_like(p) for p in params] for arm in ("joint", "sep")}
    sums = []
    for p in range(len(batch.parts)):
        joint, sep, part_sums = common.part_pass(model, batch, p, eps)
        for arm, surrogate, keep_graph in (("joint", joint, True), ("sep", sep, False)):
            part = torch.autograd.grad(-surrogate / batch.n_tokens, params, retain_graph=keep_graph)
            for total, g in zip(grads[arm], part):
                total += g
        sums.append(part_sums)
    return grads, common.step_stats(sums, batch.n_tokens)


def dot(a, b):
    return sum((x.double() * y.double()).sum() for x, y in zip(a, b)).item()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_setup_args(ap)
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--k", type=int, default=8, help="updates per batch and arm")
    ap.set_defaults(micro=4)  # two gradients per pass need more memory than a training step
    args = ap.parse_args()

    out, tok, model, train = common.start(args)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    for b in range(args.n_batches):
        model.load_state_dict(initial)
        batch = common.Batch(model, tok, train[b * args.prompts:(b + 1) * args.prompts], args)
        for arm in ("joint", "sep"):
            model.load_state_dict(initial)
            opt = torch.optim.AdamW(params, lr=args.lr)
            for updates in range(args.k + 1):
                grads, stats = both_gradients(model, params, batch, args.eps)
                norm_joint = dot(grads["joint"], grads["joint"]) ** 0.5
                norm_sep = dot(grads["sep"], grads["sep"]) ** 0.5
                diff = [x - y for x, y in zip(grads["joint"], grads["sep"])]
                both = norm_joint > 0 and norm_sep > 0
                common.append_jsonl(out / "diagnose.jsonl", {
                    "batch": b, "arm": arm, "updates": updates, **stats, **batch.summary,
                    "cosine": dot(grads["joint"], grads["sep"]) / (norm_joint * norm_sep) if both else None,
                    "rel_diff": dot(diff, diff) ** 0.5 / norm_joint if norm_joint > 0 else None,
                })
                del diff
                if updates < args.k:
                    for p, g in zip(params, grads[arm]):
                        p.grad = g
                    torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                del grads  # free both gradients before the next pass allocates new ones
    (out / "done.json").write_text(json.dumps({"n_batches": args.n_batches}))


if __name__ == "__main__":
    main()
