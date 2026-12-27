import pytest

from catanatron.game import Game
from catanatron.models.enums import BRICK, CITY, ORE, SETTLEMENT, SHEEP, WOOD
from catanatron.models.player import Color, SimplePlayer
from catanatron.players.value import DEFAULT_WEIGHTS, base_fn
from catanatron.state_functions import (
    get_player_freqdeck,
    player_deck_replenish,
    player_freqdeck_subtract,
    player_key,
)
from tests.utils import build_initial_placements


@pytest.fixture
def game():
    game = Game([SimplePlayer(c) for c in (Color.RED, Color.BLUE)], seed=1)
    build_initial_placements(game)
    color = game.state.colors[0]
    player_freqdeck_subtract(game.state, color, get_player_freqdeck(game.state, color))
    assert not game.state.board.buildable_node_ids(color)
    return game


def gain(game, resource):
    """How much the hand is better with one more card, besides its count."""
    color = game.state.colors[0]
    before = base_fn()(game, color)
    game = game.copy()
    player_deck_replenish(game.state, color, resource)
    return base_fn()(game, color) - before - DEFAULT_WEIGHTS["hand_resources"]


def test_settlement_cards_without_a_place_to_settle(game):
    assert gain(game, WOOD) == gain(game, BRICK) > 1
    assert gain(game, SHEEP) == pytest.approx(0, abs=0.1)

    color = game.state.colors[0]
    game.state.board.build_road(color, (2, 3))
    game.state.board.build_road(color, (3, 4))
    assert game.state.board.buildable_node_ids(color)
    assert gain(game, SHEEP) == gain(game, WOOD) > 1


def test_settlement_cards_without_settlements_left(game):
    color = game.state.colors[0]
    key = player_key(game.state, color)
    game.state.player_state[f"{key}_SETTLEMENTS_AVAILABLE"] = 0
    assert gain(game, WOOD) == pytest.approx(0, abs=0.1)


def test_city_cards_without_a_settlement_to_upgrade(game):
    assert gain(game, ORE) > 1

    color = game.state.colors[0]
    buildings = game.state.buildings_by_color[color]
    buildings[CITY], buildings[SETTLEMENT] = buildings[SETTLEMENT], []
    assert gain(game, ORE) == pytest.approx(0, abs=0.1)


@pytest.mark.parametrize("piece,resource", [("CITIES", ORE), ("ROADS", WOOD)])
def test_exhausted_pieces(game, piece, resource):
    key = player_key(game.state, game.state.colors[0])
    game.state.player_state[f"{key}_{piece}_AVAILABLE"] = 0
    assert gain(game, resource) == pytest.approx(0, abs=0.1)
