"""Plays a person on a Showdown server: the network, with its search.

    python v2/pokerl/play.py runs/v2/model.pt --accept YourName
    python v2/pokerl/play.py runs/v2/model.pt --accept YourName --server official

The first plays on a server on this computer (``--server`` also takes another
address). The second joins Pokémon Showdown itself, without an account: it
takes a name nobody has registered, and if Showdown won't give it one it stops
and says so. Either way the bot takes gen 9 random battle challenges from the
named players and from nobody else, never looks for a game itself, and stays
for the next one when a battle ends. Ctrl+C stops it.

poke-env keeps the connection. What the bot sees comes from the server's own
text through the code that trained it (``v2/pokerl-core/src/live.rs``, whose
test plays battles both ways and finds the same numbers).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
import torch
from pikapro import _pikapro
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration, ShowdownServerConfiguration
from poke_env.ps_client import PSClient
from websockets.exceptions import ConnectionClosed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pokerl.model import load  # noqa: E402
from pokerl.search import Net, Search, Settings  # noqa: E402

FORMAT = "gen9randombattle"
log = logging.getLogger("play")


def to_id(name: str) -> str:
    """How Showdown tells names apart."""
    return re.sub("[^a-z0-9]", "", name.lower())


class NoName(Exception):
    """The server won't let the bot use its name."""


class Live:
    """A seat in a battle on a server, to a player that plays arenas
    (`Search`, `Net`)."""

    def __init__(self, arena, seat):
        self.arena, self.seat = arena, seat
        self.play_out, self.see, self.go_on = arena.play_out, arena.see, arena.go_on

    def look(self, who, seeds, worlds, clues):
        return self.arena.look_live(self.seat, seeds[0], worlds, clues)


class Mind:
    """Decides. It thinks about one battle at a time."""

    def __init__(self, player):
        self.player, self.arena = player, _pikapro._Arena([], torch.get_num_threads())

    def choose(self, seat) -> str:
        obs, masks = self.arena.observe_live(seat)
        who = np.zeros(1, dtype=np.int64)
        try:
            action = self.player.act(Live(self.arena, seat), who, obs, masks)[0]
        except Exception:
            log.exception("the search failed, so the network chooses alone")
            action = Net.act(self.player, None, who, obs, masks)[0]
        return self.arena.choose_live(seat, int(action))


class Built:
    """One of pikapro's built-in bots in the mind's place, to test the rest."""

    def __init__(self, name: str):
        self.name, self.arena = name, _pikapro._Arena([], 1)

    def choose(self, seat) -> str:
        return seat.builtin(self.name, 1)


@dataclass
class Battle:
    room: str
    seat: object
    rqid: int = 0
    refused: int = 0
    over: bool = False
    times: list[float] = field(default_factory=list)


class Bot(PSClient):
    """Takes the challenges of `accept`, and plays them."""

    def __init__(self, mind, name: str, accept: list[str], server: ServerConfiguration, guest: bool, pause: float = 0.1,
                 stop_after: int = 0):
        super().__init__(AccountConfiguration(name, None), server_configuration=server, start_listening=False,
                         log_level=logging.WARNING, loop=asyncio.get_running_loop())
        self.mind, self.accept, self.guest, self.pause, self.stop_after = mind, {to_id(a) for a in accept}, guest, pause, stop_after
        self.battles: dict[str, Battle] = {}
        self.unfinished: set[str] = set()  # battles to go back to after a lost connection
        self.won = self.lost = self.tied = 0
        self.trouble: list[str] = []
        self.unavailable = 0
        self.times: list[float] = []
        self.failed: Exception | None = None
        # One thread for the thinking, so the connection stays alive meanwhile.
        self.thinking = ThreadPoolExecutor(1)
        # Whoever holds it has the mind to itself. It lets everyone in by turns,
        # so what the server says stays in order.
        self.lock = asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()

    # Coming and staying.

    async def stay(self) -> None:
        """Stays on the server, and comes back when the connection drops."""
        wait = 2
        while not self.failed and not self.done:
            began = time.monotonic()
            self.logged_in.clear()
            self.unfinished |= set(self.battles)
            self.battles.clear()
            try:
                await self.listen()
            except Exception as e:  # (poke-env logs most of them itself.)
                log.warning("the connection failed: %s", e)
            if self.failed or self.done:
                break
            wait = 2 if time.monotonic() - began > 60 else min(2 * wait, 120)
            log.warning("not connected: trying again in %s seconds", wait)
            await asyncio.sleep(wait)
        self.thinking.shutdown()
        if self.failed:
            raise self.failed

    @property
    def played(self) -> int:
        return self.won + self.lost + self.tied

    @property
    def done(self) -> bool:
        return 0 < self.stop_after <= self.played

    async def log_in(self, split_message: list[str]) -> None:
        assertion = ""
        if self.guest:
            challenge = "|".join(split_message[2:4])
            assertion = await asyncio.to_thread(guest_pass, self.server_configuration.authentication_url, self.username, challenge)
        await self.send_message(f"/trn {self.username},0,{assertion}")

    async def give_up(self, why: Exception) -> None:
        self.failed = why
        await self.websocket.close()

    # Listening.

    async def _handle_message(self, message: str) -> None:
        try:
            await self.hear(message)
        except NoName as e:
            await self.give_up(e)
        except requests.RequestException as e:
            log.warning("the login server didn't answer: %s", e)
            await self.websocket.close()  # and try again
        except Exception:
            log.exception("couldn't handle: %s", message[:500])

    async def hear(self, message: str) -> None:
        first, *rest = message.split("\n")
        if first.startswith(">"):
            if first.startswith(">battle-"):
                await self.hear_battle(first[1:].strip(), rest)
            return
        for line in (first, *rest):
            parts = line.split("|")
            match parts[1] if len(parts) > 1 else "":
                case "challstr":
                    await self.log_in(parts)
                case "updateuser":
                    if to_id(parts[2].split("@")[0]) == to_id(self.username) and not self.logged_in.is_set():
                        self.logged_in.set()
                        log.info("here as %r, waiting for a %s challenge from %s", self.username, FORMAT, " or ".join(sorted(self.accept)))
                        await self.go_back()
                case "nametaken":
                    raise NoName(f"the server says of the name {parts[2]!r}: {' '.join(parts[3:])}")
                case "updatesearch":
                    self.unfinished |= {room for room in json.loads("|".join(parts[2:])).get("games") or {}
                                        if room.startswith(f"battle-{FORMAT}-") and room not in self.battles}
                    await self.go_back()
                case "pm":
                    await self.hear_pm(parts)
                case "popup":
                    log.warning("the server says: %s", "|".join(parts[2:]))

    async def go_back(self) -> None:
        if self.logged_in.is_set():
            rooms, self.unfinished = self.unfinished, set()
            for room in rooms:
                await self.send_message(f"/join {room}")

    async def hear_pm(self, parts: list[str]) -> None:
        """Only a challenge matters. Nothing anyone writes is answered."""
        who, text = to_id(parts[2].split("@")[0]), parts[4] if len(parts) > 4 else ""
        # (`/challenge` alone takes one back.)
        if who == to_id(self.username) or not text.startswith("/challenge "):
            return
        wanted = text.split()[1]
        if who not in self.accept:
            log.info("left a challenge from %r alone", who)
        elif wanted != FORMAT:
            log.info("%r asked for %s: this bot only plays %s", who, wanted, FORMAT)
        elif not self.done:
            log.info("took the challenge from %r", who)
            await self.send_message("/utm null")
            await self.send_message(f"/accept {who}")

    # Playing.

    async def hear_battle(self, room: str, lines: list[str]) -> None:
        async with self.lock:
            fresh = any(line.startswith("|init|battle") for line in lines)
            if room not in self.battles:
                if not fresh:
                    return
                self.battles[room] = Battle(room, self.mind.arena.seat(self.username))
            b = self.battles[room]
            if fresh and b.rqid:
                b.seat, b.rqid = self.mind.arena.seat(self.username), 0  # the whole battle again
            self.mind.arena.feed(b.seat, lines)
            for line in lines:
                parts = line.split("|")
                kind = parts[1] if len(parts) > 1 else ""
                if kind == "request" and parts[2]:
                    b.rqid, b.refused = json.loads("|".join(parts[2:])).get("rqid", 0), 0
                elif kind == "error":
                    await self.refused(b, "|".join(parts[2:]))
                elif kind in ("win", "tie") and not b.over:
                    await self.end(b, parts[2] if kind == "win" else None)
            if b.seat.asks and not b.over:
                task = asyncio.create_task(self.decide(b))
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)

    async def decide(self, b: Battle) -> None:
        # Showdown says what happened before it asks; a moment more makes sure.
        await asyncio.sleep(self.pause)
        async with self.lock:
            if not b.seat.asks or b.over or self.battles.get(b.room) is not b:
                return
            t = time.perf_counter()
            try:
                choice = await asyncio.get_running_loop().run_in_executor(self.thinking, self.mind.choose, b.seat)
            except Exception:
                log.exception("couldn't choose, so the server does")
                self.trouble.append("a default choice")
                choice = "default"
            b.times.append(time.perf_counter() - t)
            try:
                await self.send_message(f"/choose {choice}|{b.rqid}", b.room)
            except ConnectionClosed:
                pass  # It comes back to the battle, and decides again.

    async def refused(self, b: Battle, why: str) -> None:
        """A hidden trap comes with a new request. Anything else is a
        mistake, and the server chooses, so that nobody waits."""
        if why.startswith("[Unavailable choice]"):
            self.unavailable += 1
            return
        log.warning("%s: %s", b.room, why)
        self.trouble.append(why)
        if why.startswith("[Invalid choice]") and b.refused == 0 and "nothing to choose" not in why and "too late" not in why:
            b.refused += 1
            await self.send_message(f"/choose default|{b.rqid}", b.room)

    async def end(self, b: Battle, winner: str | None) -> None:
        b.over = True
        if winner is None:
            self.tied += 1
        elif to_id(winner) == to_id(self.username):
            self.won += 1
        else:
            self.lost += 1
        for what in b.seat.trouble():
            log.warning("%s: %s", b.room, what)
            self.trouble.append(what)
        ms = 1000 * np.array(b.times or [0.0])
        self.times += b.times
        log.info("%s: %s after %d turns (%.0f ms a move, %.0f at most). Won %d, lost %d, tied %d", b.room,
                 "a tie" if winner is None else f"{winner} won", b.seat.turn, ms.mean(), ms.max(), self.won, self.lost, self.tied)
        await self.send_message(f"/leave {b.room}")
        self.battles.pop(b.room, None)
        if self.done:
            await self.websocket.close()


def guest_pass(url: str, name: str, challenge: str) -> str:
    """Showdown's login server's word that nobody has registered `name`
    (`getassertion` in its source). `;` and `;;why` are its refusals."""
    r = requests.post(url, data={"act": "getassertion", "userid": to_id(name), "challstr": challenge}, timeout=15)
    r.raise_for_status()
    text = r.text.strip()
    if text.startswith(";;"):
        raise NoName(text[2:])
    if text == ";":
        raise NoName(f"the name {name!r} is registered to someone: choose another with --name")
    if not text or "<" in text or "\n" in text:
        raise NoName("the login server's answer makes no sense")
    return text


def server_of(name: str) -> tuple[ServerConfiguration, bool]:
    """The server, and whether it wants a guest's pass."""
    if name == "official":
        return ShowdownServerConfiguration, True
    if name == "local":
        return LocalhostServerConfiguration, False
    return ServerConfiguration(name, LocalhostServerConfiguration.authentication_url), False


async def run(args, mind) -> Bot:
    server, guest = server_of(args.server)
    bot = Bot(mind, args.name, args.accept, server, guest, args.pause, args.games)
    await bot.stay()
    return bot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a saved model")
    p.add_argument("--accept", nargs="+", required=True, metavar="NAME", help="whose challenges to take")
    p.add_argument("--server", default="local", help="'local', 'official' or a ws:// address")
    p.add_argument("--name", default="Sparring Bot v2", help="the bot's name on the server, 18 letters at most")
    p.add_argument("--games", type=int, default=0, help="stop after this many (0: never)")
    p.add_argument("--plain", action="store_true", help="the network alone, without the search")
    p.add_argument("--worlds", type=int, default=Settings.worlds, help="how many guesses the search looks into")
    p.add_argument("--threads", type=int, default=min(torch.get_num_threads(), 4))
    p.add_argument("--pause", type=float, default=0.1, help="seconds before it thinks about a move")
    args = p.parse_args()
    if not 1 <= len(to_id(args.name)) <= 18:
        p.error("--name needs 1 to 18 letters and digits")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    torch.set_num_threads(args.threads)
    model = load(args.model, "cpu")
    mind = Mind(Net(model) if args.plain else Search(model, Settings(worlds=args.worlds)))
    try:
        asyncio.run(run(args, mind))
    except NoName as e:
        sys.exit(f"The bot has no name to play under: {e}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
