"""Tests for the damage calculation, on poke-env's own Pokemon and Move.

No Showdown server and no randbats data file needed:

    python -m pytest test_damage_calc.py
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from poke_env.battle.move import Move
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.pokemon_type import PokemonType
from poke_env.data import GenData

from brent_agent import BrentObservationVectorBuilder, _stab_multiplier


def mon(species: str, tera: str | None = None) -> Pokemon:
    pokemon = Pokemon(gen=9, species=species)
    if tera is not None:
        pokemon.terastallize(tera)
    return pokemon


@pytest.mark.parametrize("tera, move_type, expected", [
    (None, PokemonType.DRAGON, 1.5),
    (None, PokemonType.FIRE, 1.0),
    ("Fairy", PokemonType.FAIRY, 1.5),    # the new type, not one it had
    ("Fairy", PokemonType.DRAGON, 1.5),   # a type it had keeps its bonus
    ("Fairy", PokemonType.FLYING, 1.5),
    ("Fairy", PokemonType.FIRE, 1.0),
    ("Dragon", PokemonType.DRAGON, 2.0),  # the same type twice
    ("Dragon", PokemonType.FLYING, 1.5),
])
def test_same_type_bonus(tera, move_type, expected):
    assert _stab_multiplier(mon("dragonite", tera), move_type) == expected


def damage(attacker: Pokemon, move: str, defense: int = 100, special_defense: int = 100) -> float:
    """The highest roll against a neutral target."""
    builder = BrentObservationVectorBuilder.__new__(BrentObservationVectorBuilder)
    builder._gen_data = GenData.from_gen(9)
    defender = mon("blissey")
    battle = SimpleNamespace(
        weather={}, fields={}, side_conditions={}, opponent_side_conditions={},
        active_pokemon=attacker, opponent_active_pokemon=defender, gen=9,
    )
    stats = {"hp": 300, "atk": 250, "def": 100, "spa": 250, "spd": 100, "spe": 200}
    target = {**stats, "def": defense, "spd": special_defense}
    return builder._manual_damage_calc(attacker, defender, Move(move, gen=9), battle, stats, target)[1]


def test_terastallizing_keeps_the_old_bonus():
    before = damage(mon("dragonite"), "dragonclaw")
    assert damage(mon("dragonite", "Fairy"), "dragonclaw") == pytest.approx(before)
    assert damage(mon("dragonite", "Dragon"), "dragonclaw") == pytest.approx(before * 2.0 / 1.5)


@pytest.mark.parametrize("move, hits_defense", [("psyshock", True), ("psychic", False)])
def test_which_defense_a_special_move_hits(move, hits_defense):
    usual = damage(mon("alakazam"), move)
    sturdy = damage(mon("alakazam"), move, defense=300)
    assert (sturdy < usual / 2) == hits_defense
    shielded = damage(mon("alakazam"), move, special_defense=300)
    assert (shielded < usual / 2) != hits_defense
