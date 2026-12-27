import random

import pytest

from catanatron.game import Game
from catanatron.models.enums import BRICK, ORE, RESOURCES, SHEEP, WHEAT, WOOD
from catanatron.models.map import build_map, number_probability
from catanatron.models.player import Color, SimplePlayer
from catanatron.players.value import base_fn, initial_resource_weights


def test_initial_weights_favor_scarce_resources_and_discount_sheep():
    random.seed(1)
    catan_map = build_map("BASE")
    production = dict.fromkeys(RESOURCES, 0)
    for tile in catan_map.land_tiles.values():
        if tile.resource is not None:
            production[tile.resource] += number_probability(tile.number)

    weights = initial_resource_weights(catan_map)

    others = [WOOD, BRICK, WHEAT, ORE]
    assert sorted(others, key=weights.get) == sorted(
        others, key=production.get, reverse=True
    )
    # weight^2 * production is the same for all, except for the sheep discount
    level = weights[WOOD] ** 2 * production[WOOD]
    assert weights[ORE] ** 2 * production[ORE] == pytest.approx(level)
    assert weights[SHEEP] ** 2 * production[SHEEP] == pytest.approx(level * 0.75**2)


def test_resources_missing_from_the_map_do_not_break_weights():
    initial_resource_weights(build_map("MINI"))


def test_weights_only_apply_to_initial_placements():
    game = Game([SimplePlayer(c) for c in (Color.RED, Color.BLUE)], seed=1)
    color = game.state.current_color()
    game.play_tick()  # first settlement

    initial = base_fn()(game, color)
    game.state.is_initial_build_phase = False
    assert base_fn()(game, color) != initial
