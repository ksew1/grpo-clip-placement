"""Shared parts: arguments, sampling, token log-probabilities, one pass over a batch, evaluation."""

import json
import pathlib
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import losses
import rewards

SYSTEM = "You are a helpful assistant."
INSTRUCTION = ("Solve the problem step by step. "
               "Then give the final answer on the last line in the form '#### <number>'.")


def add_setup_args(ap):
    """Arguments shared by the training run and the diagnostic. Defaults are setup A of the README."""
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="directory with train.jsonl and test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", type=int, default=16, help="prompts per batch")
    ap.add_argument("--group", type=int, default=8, help="responses per prompt")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--eps", type=float, default=0.2, help="clip range")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--w_correct", type=float, default=1.0)
    ap.add_argument("--w_brevity", type=float, default=0.5)
    ap.add_argument("--brevity_floor", type=int, default=128, help="no extra reward below this length")
    ap.add_argument("--micro", type=int, default=8, help="responses per forward pass")
    ap.add_argument("--gen_batch", type=int, default=128, help="prompts per generation call")


def start(args):
    """Output directory with the config, seeds, model and the shuffled training problems."""
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # fp32 on purpose: the probability ratios have to be exact
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to("cuda")
    model.eval()
    train = read_jsonl(pathlib.Path(args.data) / "train.jsonl")
    random.Random(args.seed).shuffle(train)
    return out, tok, model, train


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def append_jsonl(path, row):
    with open(path, "a") as handle:
        handle.write(json.dumps(row) + "\n")


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def prompt_text(tok, question):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question + "\n" + INSTRUCTION}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, sample, batch_size):
    """Completions as token id lists, cut after the first end token.

    The sampling policy is the model itself: temperature 1 and no top-k, top-p or repetition
    penalty. Otherwise the ratios of the surrogate would not be valid.
    """
    ends = model.generation_config.eos_token_id
    if ends is None:
        ends = tok.eos_token_id
    ends = {ends} if isinstance(ends, int) else set(ends)
    kwargs = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                  pad_token_id=tok.pad_token_id, eos_token_id=sorted(ends))
    if sample:
        kwargs.update(do_sample=True, temperature=1.0, top_k=0, top_p=1.0)
    else:
        kwargs.update(do_sample=False, temperature=None, top_k=None, top_p=None)
    out = []
    for first in range(0, len(prompts), batch_size):
        enc = tok(prompts[first:first + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        for row in model.generate(**enc, **kwargs)[:, enc.input_ids.shape[1]:].tolist():
            cut = next((i + 1 for i, token in enumerate(row) if token in ends), len(row))
            out.append(row[:cut])
    return out


def token_logp(model, items, pad_id):
    """Log-probability of every completion token of the items, in item order, in float32."""
    width = max(len(item["ids"]) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), width), dtype=torch.long)
    rows, cols, targets = [], [], []
    for b, item in enumerate(items):
        n = len(item["ids"])
        ids[b, :n] = torch.tensor(item["ids"])
        mask[b, :n] = 1
        for pos in range(item["start"], n):
            rows.append(b)
            cols.append(pos - 1)
            targets.append(item["ids"][pos])
    device = model.device
    hidden = model.base_model(input_ids=ids.to(device), attention_mask=mask.to(device),
                              use_cache=False).last_hidden_state
    # the output layer runs only on the completion positions, which saves most of the memory
    picked = hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
    logits = model.get_output_embeddings()(picked).float()
    return -torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device=device),
                                              reduction="none")


class Batch:
    """Sampled responses of one batch, their reward terms and their log-probabilities at sampling time."""

    def __init__(self, model, tok, questions, args):
        prompts = [prompt_text(tok, q["question"]) for q in questions for _ in range(args.group)]
        golds = [rewards.gold_answer(q["answer"]) for q in questions for _ in range(args.group)]
        completions = generate(model, tok, prompts, args.max_new_tokens, True, args.gen_batch)
        self.items = []
        for prompt, completion in zip(prompts, completions):
            head = tok(prompt, add_special_tokens=False).input_ids
            self.items.append({"ids": head + completion, "start": len(head)})
        texts = tok.batch_decode(completions, skip_special_tokens=True)
        correct = [rewards.correctness(text, gold) for text, gold in zip(texts, golds)]
        short = [rewards.brevity(len(c), args.max_new_tokens, args.brevity_floor) for c in completions]
        columns = rewards.channel_terms([correct, short], (args.w_correct, args.w_brevity), args.group)
        self.terms = torch.tensor(columns, dtype=torch.float32, device=model.device).T.contiguous()
        self.lengths = torch.tensor([len(c) for c in completions], device=model.device)
        self.n_tokens = int(self.lengths.sum())
        self.summary = {
            "reward_correct": mean(correct),
            "reward_brevity": mean(short),
            "share_conflict_responses": mean(rewards.sign_conflict(col) for col in zip(*columns)),
            "n_tokens": self.n_tokens,
        }
        # micro-batches of similar length, so little padding
        order = sorted(range(len(self.items)), key=lambda i: len(self.items[i]["ids"]))
        self.parts = [order[i:i + args.micro] for i in range(0, len(order), args.micro)]
        self.pad_id = tok.pad_token_id
        with torch.no_grad():
            self.old = [self.logp(model, part) for part in self.parts]

    def logp(self, model, part):
        return token_logp(model, [self.items[i] for i in part], self.pad_id)

    def token_terms(self, part):
        index = torch.tensor(part, device=self.terms.device)
        return self.terms[index].repeat_interleave(self.lengths[index], dim=0)


def part_pass(model, batch, p, eps):
    """One micro-batch: both surrogate sums (with graph) and the counts behind the step statistics."""
    ratio = torch.exp(batch.logp(model, batch.parts[p]) - batch.old[p])
    terms = batch.token_terms(batch.parts[p])
    joint = losses.joint_term(ratio, terms, eps).sum()
    sep = losses.separate_term(ratio, terms, eps).sum()
    with torch.no_grad():
        dist = losses.clip_distance(ratio, eps)
        mass = losses.cancelled_mass(terms)
        sums = {"joint": joint.item(), "sep": sep.item(), "gap": (mass * dist).sum().item(),
                "out": (dist > 0).sum().item(), "out_conflict": ((dist > 0) & (mass > 0)).sum().item(),
                "log_ratio": torch.log(ratio).sum().item()}
    return joint, sep, sums


def step_stats(parts_sums, n_tokens):
    """Sums over the micro-batches turned into token means of the batch."""
    total = {key: sum(sums[key] for sums in parts_sums) for key in parts_sums[0]}
    return {"joint": total["joint"] / n_tokens, "sep": total["sep"] / n_tokens,
            "gap": total["gap"] / n_tokens,
            "identity_residual": (total["joint"] - total["sep"] - total["gap"]) / n_tokens,
            "share_out": total["out"] / n_tokens,
            "share_out_conflict": total["out_conflict"] / n_tokens,
            "kl": -total["log_ratio"] / n_tokens}


@torch.no_grad()
def evaluate(model, tok, problems, max_new_tokens, gen_batch):
    """Greedy accuracy, mean response length and share of responses cut at the token limit."""
    prompts = [prompt_text(tok, q["question"]) for q in problems]
    completions = generate(model, tok, prompts, max_new_tokens, False, gen_batch)
    texts = tok.batch_decode(completions, skip_special_tokens=True)
    return {
        "accuracy": mean(rewards.correctness(text, rewards.gold_answer(q["answer"]))
                         for text, q in zip(texts, problems)),
        "mean_tokens": mean(len(c) for c in completions),
        "share_at_limit": mean(len(c) >= max_new_tokens for c in completions),
    }
