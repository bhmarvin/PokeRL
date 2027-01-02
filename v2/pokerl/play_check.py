"""Checks the player of ``play.py`` on a server on this computer.

    python v2/pokerl/play_check.py runs/v2/model.pt --games 100

First that it leaves alone who and what it should, and comes back to a battle
after losing its connection. Then it plays one of pikapro's bots, which reads
and answers the server the same way, or poke-env's own bot (``--against
poke-env``), and says how often it won and whether anything went wrong.
Start the server first (see v2/README.md).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from poke_env import AccountConfiguration
from poke_env.player import SimpleHeuristicsPlayer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pokerl.model import load  # noqa: E402
from pokerl.play import FORMAT, Bot, Built, Mind, server_of  # noqa: E402
from pokerl.search import Search, wilson  # noqa: E402


async def until(what, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while not what() and time.monotonic() < end:
        await asyncio.sleep(0.02)
    return what()


async def manners(model, server, tag: str) -> None:
    """Strangers, other formats, and a lost connection."""
    me, friend, stranger = f"me{tag}", f"friend{tag}", f"stranger{tag}"
    bot = Bot(Mind(Search(model)), me, [friend], server, False, 0.0)
    others = [Bot(Built("simple_heuristics"), name, ["nobody"], server, False, 0.05) for name in (friend, stranger)]
    staying = [asyncio.create_task(b.stay()) for b in (bot, *others)]
    assert await until(lambda: all(b.logged_in.is_set() for b in (bot, *others)), 20), "somebody couldn't sign in"
    await others[1].send_message(f"/challenge {me}, {FORMAT}")
    await others[1].send_message(f"/pm {me}, hello")
    await others[0].send_message(f"/challenge {me}, gen9randomdoublesbattle")
    await asyncio.sleep(1)
    assert not bot.battles, "it took a challenge it shouldn't have"
    await others[0].send_message(f"/cancelchallenge {me}")
    await others[0].send_message(f"/challenge {me}, {FORMAT}")
    assert await until(lambda: any(b.seat.turn > 3 for b in bot.battles.values()), 30), "no battle"
    turn = max(b.seat.turn for b in bot.battles.values())
    await bot.websocket.close()
    assert await until(lambda: bot.played == 1, 90), f"the battle didn't go on: {[b.seat.turn for b in bot.battles.values()]}"
    assert not bot.trouble, bot.trouble
    print(f"It left the stranger and the other format alone, lost its connection on turn {turn} and finished the battle.", flush=True)
    for task in staying:
        task.cancel()


async def battles(model, server, tag: str, games: int, against: str, seconds: float) -> dict:
    me, foe = f"me{tag}x", f"foe{tag}"
    bot = Bot(Mind(Search(model, seed=int(time.time()))), me, [foe], server, False, 0.0, games)
    tasks = [asyncio.create_task(bot.stay())]
    await until(bot.logged_in.is_set, 20)
    other = None
    if against == "poke-env":
        p = SimpleHeuristicsPlayer(account_configuration=AccountConfiguration(foe, None), server_configuration=server,
                                   battle_format=FORMAT, max_concurrent_battles=1, log_level=logging.ERROR)
        tasks.append(asyncio.create_task(p.send_challenges(me, games)))
    else:
        other = Bot(Built(against), foe, ["nobody"], server, False, 0.0, games)
        tasks.append(asyncio.create_task(other.stay()))
        await until(other.logged_in.is_set, 20)

        async def ask() -> None:
            for k in range(games):
                while min(bot.played, other.played) < k:
                    await asyncio.sleep(0.02)
                await other.send_message(f"/challenge {me}, {FORMAT}")

        tasks.append(asyncio.create_task(ask()))
    await until(lambda: bot.played >= games, seconds)
    wins, ms = bot.won + bot.tied / 2, 1000 * np.array(bot.times or [0.0])
    low, high = wilson(wins, max(bot.played, 1))
    return {"against": against, "games": bot.played, "win_rate": round(wins / max(bot.played, 1), 4), "low": round(low, 4),
            "high": round(high, 4), "ms": round(float(ms.mean()), 1), "ms_95": round(float(np.percentile(ms, 95)), 1),
            "moves": len(ms), "hidden_traps": bot.unavailable, "blind": bot.mind.player.blind,
            "trouble": bot.trouble[:10] + (other.trouble[:10] if other else [])}


async def check(args) -> None:
    model, (server, _) = load(args.model, "cpu"), server_of(args.server)
    tag = str(os.getpid())
    if not args.skip_manners:
        try:
            await manners(model, server, tag)
        except AssertionError as e:
            print("It failed:", e, flush=True)
            os._exit(1)
    if args.games:
        print(json.dumps(await battles(model, server, tag, args.games, args.against, args.seconds)), flush=True)
    os._exit(0)  # (poke-env's own thread would keep it alive.)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--server", default="local", help="'local' or a ws:// address")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--against", default="simple_heuristics", help="a pikapro bot, or poke-env")
    p.add_argument("--seconds", type=float, default=3600, help="stop after this long")
    p.add_argument("--skip-manners", action="store_true", help="only play")
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = p.parse_args()
    if args.server == "official":
        p.error("this is for a server of your own")
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(args.threads)
    asyncio.run(check(args))


if __name__ == "__main__":
    main()
