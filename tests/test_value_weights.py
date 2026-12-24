import pytest

from catanatron.game import Game
from catanatron.models.player import Color, SimplePlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.value import (
    CONTENDER_WEIGHTS,
    DEFAULT_WEIGHTS,
    ValueFunctionPlayer,
    base_fn,
    get_value_fn,
)


def evaluate(player, game):
    """Score the game the way the player does when deciding."""
    value_fn = get_value_fn(player.value_fn_builder_name, player.params.weights)
    return value_fn(game, player.color)


@pytest.fixture
def game():
    game = Game([SimplePlayer(Color.RED), SimplePlayer(Color.BLUE)], seed=1)
    for _ in range(20):
        game.play_tick()
    return game


@pytest.mark.parametrize("player_class", [ValueFunctionPlayer, AlphaBetaPlayer])
@pytest.mark.parametrize("value_fn", ["base", "contender"])
def test_custom_weights_are_used(player_class, value_fn, game):
    weights = {**DEFAULT_WEIGHTS, "public_vps": 1}
    params = player_class.Params(value_fn=value_fn, weights=weights)
    player = player_class(Color.RED, params)

    assert evaluate(player, game) == base_fn(weights)(game, Color.RED)
    assert evaluate(player, game) != base_fn(DEFAULT_WEIGHTS)(game, Color.RED)


@pytest.mark.parametrize("player_class", [ValueFunctionPlayer, AlphaBetaPlayer])
@pytest.mark.parametrize(
    "value_fn,weights", [("base", DEFAULT_WEIGHTS), ("contender", CONTENDER_WEIGHTS)]
)
def test_value_fn_picks_its_own_default_weights(player_class, value_fn, weights, game):
    player = player_class(Color.RED, player_class.Params(value_fn=value_fn))

    assert evaluate(player, game) == base_fn(weights)(game, Color.RED)
