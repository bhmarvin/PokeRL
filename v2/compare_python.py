"""Compares PokeRL's Python damage calculator with the simulator.

    damage_check writes the positions (JSON=cases.jsonl ./damage_check 2000),
    python v2/compare_python.py cases.jsonl

Every position is one attack the simulator ran, with all facts known, so
both calculators see the same stats. What the simulator dealt decides who is
right. Critical hits are left out, and multi-hit moves are compared by hit.
"""

import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poke_env.battle.field import Field
from poke_env.battle.move import Move
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.status import Status
from poke_env.battle.weather import Weather
from poke_env.data import GenData, to_id_str

from brent_agent import BrentObservationVectorBuilder

WEATHER = {"Sun": Weather.SUNNYDAY, "Rain": Weather.RAINDANCE, "Sand": Weather.SANDSTORM, "Snow": Weather.SNOW,
           "HarshSun": Weather.DESOLATELAND, "HeavyRain": Weather.PRIMORDIALSEA, "StrongWinds": Weather.DELTASTREAM}
TERRAIN = {"Electric": Field.ELECTRIC_TERRAIN, "Grassy": Field.GRASSY_TERRAIN, "Psychic": Field.PSYCHIC_TERRAIN,
           "Misty": Field.MISTY_TERRAIN}
STATUS = {"Burn": Status.BRN, "Poison": Status.PSN, "Toxic": Status.TOX, "Paralysis": Status.PAR,
          "Sleep": Status.SLP, "Freeze": Status.FRZ}


def mon(d):
    m = Pokemon(gen=9, species=to_id_str(d["species"]))
    m._level = d["level"]
    m._stats = dict(zip(("atk", "def", "spa", "spd", "spe"), d["stats"]), hp=d["max_hp"])
    m._max_hp, m._current_hp = d["max_hp"], d["hp"]
    for name, stage in zip(("atk", "def", "spa", "spd", "spe", "accuracy", "evasion"), d["boosts"]):
        m._boosts[name] = stage
    m._ability = to_id_str(d["ability"])
    m._item = to_id_str(d["item"]) if d["item"] else None
    m._status = STATUS.get(d["status"])
    if d["tera"]:
        m._terastallized_type = PokemonType[d["tera"].upper()]
        m._terastallized = True
    return m


def main(path):
    builder = BrentObservationVectorBuilder.__new__(BrentObservationVectorBuilder)
    builder._gen_data = GenData.from_gen(9)
    moves = {}
    n = inside = 0
    close = Counter()
    by_move, low_or_high = defaultdict(list), Counter()
    by_fact = defaultdict(lambda: [0, 0])
    for line in open(path):
        c = json.loads(line)
        name = to_id_str(c["move"])
        move = moves.setdefault(name, Move(name, gen=9))
        att, dfn = mon(c["att"]), mon(c["def"])
        on = {s: 1 for s, up in zip((SideCondition.REFLECT, SideCondition.LIGHT_SCREEN, SideCondition.AURORA_VEIL), c["screens"]) if up}
        battle = types.SimpleNamespace(
            weather={WEATHER[c["weather"]]: 1} if c["weather"] else {},
            fields={TERRAIN[c["terrain"]]: 1} if c["terrain"] else {},
            active_pokemon=att, opponent_active_pokemon=dfn, side_conditions={}, opponent_side_conditions=on, gen=9)
        lo, hi = builder._manual_damage_calc(att, dfn, move, battle, att.stats, dfn.stats)
        hits = max(float(getattr(move, "expected_hits", 1) or 1), 1.0)
        lo, hi = lo / hits, hi / hits
        dealt = c["dealt"]
        n += 1
        # A few points of rounding don't count as a miss.
        ok = lo * 0.98 - 2 <= dealt <= hi * 1.02 + 2
        inside += ok
        # How far its middle roll is from the simulator's, in parts.
        mine, real = (lo + hi) / 2, max(sum(c["calc"]) / 2, 1)
        ratio = mine / real
        for edge in (1.05, 1.25, 2):
            close[edge] += 1 / edge - 1e-9 <= ratio <= edge + 1e-9 or abs(mine - real) <= 2
        by_move[c["move"]].append((ok, ratio))
        if not ok:
            low_or_high["low" if mine < real else "high"] += 1
        for fact in ("its ability " + c["att"]["ability"], "their ability " + c["def"]["ability"],
                     "its item " + str(c["att"]["item"]), "their item " + str(c["def"]["item"]),
                     "it Terastallized" if c["att"]["tera"] else "it did not Terastallize"):
            by_fact[fact][0] += 1
            by_fact[fact][1] += not ok
    for fact in ("it did not Terastallize", "it Terastallized"):
        total, bad = by_fact.pop(fact, (1, 0))
        print(f"{fact}: {total} attacks, {1 - bad / total:.1%} in PokeRL's range")
    print(f"{n} attacks: the simulator's damage is in PokeRL's range in {inside / n:.1%}")
    print("its average roll is", ", ".join(f"within {e - 1:.0%} in {k / n:.1%}" for e, k in sorted(close.items())))
    print("misses:", dict(low_or_high))
    print("\nmoves that miss most (misses, attacks, its average over the real one):")
    table = sorted(((sum(not o for o, _ in v), len(v), sorted(r for _, r in v)[len(v) // 2], k) for k, v in by_move.items()), reverse=True)
    for bad, total, ratio, name in table[:30]:
        print(f"{bad:6} {total:6} {ratio:5.2f}  {name}")
    always = {k for bad, total, _, k in table if bad > 0.9 * total}
    print(f"\n{len(always)} of {len(by_move)} moves miss nearly always: {', '.join(sorted(always))}")
    print("\nfacts that miss most, by rate (200 attacks or more):")
    rates = sorted(((b / t, t, k) for k, (t, b) in by_fact.items() if t >= 200), reverse=True)
    for rate, total, name in rates[:30]:
        print(f"{rate:6.1%} {total:6}  {name}")


if __name__ == "__main__":
    main(sys.argv[1])
