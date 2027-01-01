"""Self-play PPO on pikapro.

    python v2/pokerl/train.py --minutes 10 --kind both --out runs/both

The model plays both sides of every battle and learns from both. Every
``--every`` minutes it plays pikapro's built-in bots, and the results go to
``log.jsonl`` next to the checkpoint. ``--against a.pt b.pt`` plays saved
models against each other.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pikapro import rl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pokerl.model import KINDS, Model, load, masked, player, save  # noqa: E402

FORMAT = "gen9randombattle"
# Row k of the inputs is team position k, and so must the switch actions be.
ENV = {"observation": "pokerl", "switch_by": "position", "masks": "factored"}
BOTS = ("random", "max_base_power", "simple_heuristics")


def versus(model: Model, other, games: int, seed: int = 10_000_019) -> dict:
    """``games`` games (each pair of teams from both seats), best moves only."""
    r = rl.eval.evaluate(player(model), other, FORMAT, games // 2, seed=seed, **ENV)
    low, high = r.wilson()
    return {"win_rate": round(r.win_rate, 4), "low": round(low, 4), "high": round(high, 4), "games": r.games, "errors": r.errors}


def train(args) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")

    def note(**row) -> None:
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    device = args.device
    env = rl.VecEnv(FORMAT, args.battles, opponent="external", seed=args.seed, threads=args.threads, **ENV)
    model = Model(env.observation["columns"], args.kind, args.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    note(kind=args.kind, parameters=sum(p.numel() for p in model.parameters()), **{k: getattr(args, k) for k in ("battles", "steps", "lr", "seed")})

    T, N = args.steps, 2 * args.battles
    size = env.observation["size"]
    obs = torch.zeros((T, N, size), device=device)
    masks = torch.zeros((T, N, 15), dtype=torch.bool, device=device)
    asked, over = (torch.zeros((T + 1, N), dtype=torch.bool, device=device) for _ in range(2))
    actions = torch.zeros((T, N), dtype=torch.long, device=device)
    chance, rewards = (torch.zeros((T, N), device=device) for _ in range(2))
    values = torch.zeros((T + 1, N), device=device)

    def see(t: int):
        s = env.last
        asked[t] = torch.as_tensor(np.array(s["needs_action"])).flatten()
        ended = np.array(s["terminated"]) | np.array(s["truncated"])
        over[t] = torch.as_tensor(np.repeat(ended, 2))
        return (torch.as_tensor(np.array(s["obs"])).view(N, size).to(device),
                torch.as_tensor(np.array(s["masks"])).view(N, 15).to(device))

    env.reset(args.seed)
    started = last_check = time.time()
    spent = 0.0  # on the checks
    decisions = games = updates = 0
    while True:
        minutes = (time.time() - started - spent) / 60
        part = min(minutes / args.minutes, 1.0)
        if part >= 1 or updates == 0 or time.time() - last_check > args.every * 60:
            at = time.time()
            save(model, str(out / "model.pt"))
            n = args.games if part >= 1 else args.games // 5
            results = {bot: versus(model, bot, n) for bot in BOTS}
            note(minutes=round(minutes, 2), updates=updates, decisions=decisions, games=games, against=results)
            last_check = time.time()
            spent += last_check - at
        if part >= 1:
            break
        for g in optimizer.param_groups:
            g["lr"] = args.lr * (1 - 0.9 * part)

        model.eval()
        with torch.no_grad():
            for t in range(T):
                obs[t], masks[t] = see(t)
                scores, values[t] = model(obs[t])
                logp = masked(scores, masks[t])
                actions[t] = torch.multinomial(logp.exp(), 1)[:, 0]
                chance[t] = logp.gather(1, actions[t][:, None])[:, 0]
                s = env.step(actions[t].view(-1, 2).cpu().numpy())
                rewards[t] = torch.as_tensor(np.array(s["reward"])).flatten()
            values[T] = model(see(T)[0])[1]
        # The step after a battle's last one starts the next: nothing was
        # decided there, and nothing flows across it.
        gains = torch.zeros((T, N), device=device)
        ahead = torch.zeros(N, device=device)
        for t in reversed(range(T)):
            goes_on = (~over[t + 1]).float()
            delta = rewards[t] + args.gamma * values[t + 1] * goes_on - values[t]
            ahead = delta + args.gamma * args.trace * goes_on * ahead
            ahead = torch.where(over[t], torch.zeros_like(ahead), ahead)
            gains[t] = ahead
        goals = gains + values[:T]
        pick = (asked[:T] & ~over[:T]).flatten().nonzero()[:, 0]
        decisions += len(pick)
        games += int(over[1:].sum()) // 2
        flat = [x.flatten(0, 1) for x in (obs, masks, actions, chance, gains, goals)]

        model.train()
        sums = np.zeros(4)
        batches = 0
        stop = False
        for _ in range(args.epochs):
            for b in pick[torch.randperm(len(pick), device=device)].split(args.batch):
                x, m, a, old, gain, goal = (f[b] for f in flat)
                scores, v = model(x)
                logp = masked(scores, m)
                new = logp.gather(1, a[:, None])[:, 0]
                ratio = (new - old).exp()
                gain = (gain - gain.mean()) / (gain.std() + 1e-8)
                policy = -torch.min(gain * ratio, gain * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                error = (v - goal).square().mean()
                entropy = -(logp.exp() * logp).sum(-1).mean()
                loss = policy + 0.5 * error - args.entropy * (1 - 0.8 * part) * entropy
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                moved = float((ratio.detach() - 1 - (new - old).detach()).mean())
                sums += [x.item() for x in (policy, error, entropy)] + [moved]
                batches += 1
                if moved > args.kl:
                    stop = True
                    break
            if stop:
                break
        updates += 1
        if updates % 10 == 0:
            p, e, h, kl = sums / batches
            note(update=updates, minutes=round(minutes, 2), decisions=decisions, games=games, value_error=round(e, 4), entropy=round(h, 3), kl=round(kl, 4))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=KINDS, default="both")
    p.add_argument("--minutes", type=float, default=10, help="training time, checks not counted")
    p.add_argument("--out", default="runs/v2")
    p.add_argument("--battles", type=int, default=256)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--trace", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.02)
    p.add_argument("--kl", type=float, default=0.04)
    p.add_argument("--every", type=float, default=2.5, help="minutes between checks")
    p.add_argument("--games", type=int, default=2000, help="games in the last check; a fifth in the others")
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--against", nargs="+", help="saved models to play against each other")
    args = p.parse_args()
    if not args.against:
        return train(args)
    models = [load(path, args.device) for path in args.against]
    for i, a in enumerate(models):
        for j in range(i + 1, len(models)):
            print(json.dumps({"model": args.against[i], "other": args.against[j], **versus(a, player(models[j]), args.games)}), flush=True)


if __name__ == "__main__":
    main()
