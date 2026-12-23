from catanatron.game import Game
from catanatron.models.enums import ORE, SHEEP, WHEAT, ActionType
from catanatron.models.player import Color, SimplePlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.models.actions import generate_playable_actions
from catanatron.state_functions import (
    get_player_freqdeck,
    player_deck_replenish,
    player_freqdeck_subtract,
)
from tests.utils import advance_to_play_turn, build_initial_placements


def test_buys_development_card_even_if_it_delays_a_city():
    game = Game([ValueFunctionPlayer(Color.RED), SimplePlayer(Color.BLUE)], seed=1)
    build_initial_placements(game)
    advance_to_play_turn(game)
    color = game.state.current_color()
    player_freqdeck_subtract(game.state, color, get_player_freqdeck(game.state, color))
    for resource, amount in [(SHEEP, 2), (WHEAT, 2), (ORE, 1)]:
        player_deck_replenish(game.state, color, resource, amount)
    game.playable_actions = generate_playable_actions(game.state)

    action = ValueFunctionPlayer(color).decide(game, game.playable_actions)

    assert action.action_type == ActionType.BUY_DEVELOPMENT_CARD
