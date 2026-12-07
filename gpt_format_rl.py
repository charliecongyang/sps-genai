"""Batched REINFORCE for the Module 9 word-level GPT. See train_format_rl()."""

from copy import deepcopy
import math

import torch


def train_format_rl(base_model, vocab, prompts, reward_fn, *, context_len=30,
                    max_new_tokens=12, steps=48, batch_size=16, seed=73,
                    lr=3e-4, device=None):
    """Train a copy; return its unmodified CPU policy and a log of training batches.

    reward_fn takes generated words through the first 'end', excluding the prompt.
    It awards 1 for the opening marker and up to 2 more for the ending/combination.
    All rollouts in one batch share a prompt. Each has its own sampled actions.
    """
    if not prompts or batch_size < 2 or steps < 2 or max_new_tokens < 3 or context_len < 1:
        raise ValueError("Need prompts, a batch of at least 2, and room for a complete reply.")
    device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    groups = torch.Generator(device="cpu").manual_seed(seed + 1)
    policy = deepcopy(base_model).to(device).eval().requires_grad_(True)
    ref = deepcopy(base_model).to(device).eval().requires_grad_(False)
    # eval() disables dropout; gradients still flow through the policy's sampled log probabilities.
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    start_id, end_id = vocab["answer"], vocab["end"]
    word = {i: w for w, i in vocab.items()}
    encoded = [[vocab.get(w, 1) for w in q.lower().split()] for q in prompts]
    if any(not ids for ids in encoded):
        raise ValueError("Training prompts must contain words.")

    def scores(model, ids):
        logits, _ = model(ids[:, -context_len:])
        s = logits[:, -1, :].clone()
        s[:, :2] = -torch.inf  # Match the notebook sampler: omit PAD and UNK.
        return s

    @torch.no_grad()
    def mean_opening_probability(model):
        ps = [scores(model, torch.tensor([ids], device=device)).softmax(-1)[0, start_id]
              for ids in encoded]
        return torch.stack(ps).mean().item()

    def advantage(returns):
        # Each rollout's baseline is the mean of the OTHER rollouts for this prompt.
        return returns - (returns.sum() - returns) / (batch_size - 1)

    initial_p = mean_opening_probability(ref)
    history, order = [], []
    anneal = max(1, 3 * steps // 4)
    print(f"Device: {device} | {steps} batches x {batch_size} replies", flush=True)
    for step in range(steps):
        if not order:
            order = torch.randperm(len(encoded), generator=groups).tolist()
        prefix = encoded[order.pop()]
        ids = torch.tensor([prefix] * batch_size, device=device)
        live = torch.ones(batch_size, dtype=torch.bool, device=device)
        rest_logp = torch.zeros(batch_size, device=device)
        strength = max(0.0, 1.0 - step / anneal)

        for t in range(max_new_tokens):
            s = scores(policy, ids)
            if strength > 0 and (t == 0 or t >= 2):
                # A finite training-only logit bonus. At full strength, at the frozen
                # reference policy, the marker gets at least the stated probability.
                k, target_p = (start_id, .35) if t == 0 else (end_id, .15)
                with torch.no_grad():
                    base = scores(ref, ids)
                    marker = base[:, k].clone()
                    base[:, k] = -torch.inf
                    shift = math.log(target_p / (1 - target_p)) + base.logsumexp(-1) - marker
                s[:, k] += strength * shift.clamp_min(0)

            log_dist = s.log_softmax(-1)
            # Use a local CPU RNG; the probability used to sample is also the one differentiated.
            action = torch.multinomial(log_dist.detach().exp().cpu(), 1, generator=rng).to(device)
            selected = log_dist.gather(1, action).squeeze(1)
            if t == 0:
                first_logp = selected
            else:
                rest_logp = rest_logp + live * selected
            ids = torch.cat((ids, action), dim=1)
            live = live & action.squeeze(1).ne(end_id)
            if not live.any().item():
                break

        replies = []
        for seq in ids[:, len(prefix):].tolist():
            if end_id in seq:
                seq = seq[:seq.index(end_id) + 1]
            replies.append([word[i] for i in seq])
        rewards = torch.tensor([reward_fn(ws) for ws in replies], dtype=torch.float32, device=device)
        opening = ids[:, len(prefix)].eq(start_id).float()
        # First action can affect the entire return. Later actions cannot undo the opening reward.
        a_first, a_rest = advantage(rewards), advantage(rewards - opening)
        updated = bool((a_first.ne(0) | a_rest.ne(0)).any().item())
        if updated:
            loss = -(a_first * first_logp + a_rest * rest_logp).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

        row = dict(batch=step + 1, exploration=strength, mean_reward=rewards.mean().item(),
                   full=int(rewards.eq(3).sum().item()), updated=updated)
        history.append(row)
        if step == 0 or (step + 1) % 12 == 0 or step + 1 == steps:
            print(f"Batch {step+1:3d} | exploration {strength:.2f} | "
                  f"mean reward {row['mean_reward']:.2f} | full {row['full']}/{batch_size}", flush=True)

    final_p = mean_opening_probability(policy)
    print(f"Batches with a gradient update: {sum(r['updated'] for r in history)}/{steps}")
    print(f"Unassisted P(answer first), training prompts: {initial_p:.5%} -> {final_p:.5%}")
    return policy.cpu().eval(), history
