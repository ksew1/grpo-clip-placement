"""One training run: GRPO with two rewards and K gradient steps per sampled batch.

The arm sets the place of the clipped term: 'joint' clips the summed advantage, 'sep' clips each
reward term. Everything else is the same in both arms.
"""

import argparse
import json
import pathlib
import time

import torch

import common


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_setup_args(ap)
    ap.add_argument("--arm", choices=("joint", "sep"), required=True)
    ap.add_argument("--k", type=int, required=True, help="gradient steps per batch")
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--eval_n", type=int, default=300)
    args = ap.parse_args()

    out, tok, model, train = common.start(args)
    test = common.read_jsonl(pathlib.Path(args.data) / "test.jsonl")[:args.eval_n]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)

    def evaluate(batch_index):
        scores = common.evaluate(model, tok, test, args.max_new_tokens, args.gen_batch)
        common.append_jsonl(out / "eval.jsonl", {"batch": batch_index, **scores})

    evaluate(0)
    for b in range(1, args.batches + 1):
        started = time.time()
        first = (b - 1) * args.prompts
        questions = [train[(first + i) % len(train)] for i in range(args.prompts)]
        batch = common.Batch(model, tok, questions, args)
        steps = []
        for _ in range(args.k):
            opt.zero_grad(set_to_none=True)
            sums = []
            for p in range(len(batch.parts)):
                joint, sep, part_sums = common.part_pass(model, batch, p, args.eps)
                surrogate = joint if args.arm == "joint" else sep
                (-surrogate / batch.n_tokens).backward()
                sums.append(part_sums)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
            opt.step()
            # statistics of a step are taken at the weights before that step
            steps.append({**common.step_stats(sums, batch.n_tokens), "grad_norm": grad_norm})
        opt.zero_grad(set_to_none=True)
        common.append_jsonl(out / "train.jsonl", {"batch": b, **batch.summary, "steps": steps,
                                                  "seconds": time.time() - started})
        if b % args.eval_every == 0 or b == args.batches:
            evaluate(b)
    (out / "done.json").write_text(json.dumps({"batches": args.batches}))


if __name__ == "__main__":
    main()
