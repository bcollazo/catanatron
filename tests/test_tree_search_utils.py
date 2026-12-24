from unittest.mock import patch

import pytest

from catanatron.features import build_production_features
from catanatron.game import Game
from catanatron.models.enums import Action, ActionType
from catanatron.models.player import Color, SimplePlayer
from catanatron.players.tree_search_utils import prune_robber_actions
from catanatron.players.value import value_production

# First and second (settlement, road) per seat. No two seats share a tile.
PLACEMENTS = [
    [(27, (27, 28)), (30, (30, 31))],
    [(34, (34, 35)), (38, (38, 39))],
    [(40, (40, 42)), (47, (45, 47))],
    [(49, (49, 50)), (53, (52, 53))],
]


def game_with_robber_moved_by(seat):
    """4-player game where the player in the given seat just rolled a 7."""
    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    game = Game([SimplePlayer(color) for color in colors], seed=1)
    for turn, order in enumerate([[0, 1, 2, 3], [3, 2, 1, 0]]):
        for i in order:
            node, edge = PLACEMENTS[i][turn]
            color = game.state.colors[i]
            game.execute(Action(color, ActionType.BUILD_SETTLEMENT, node))
            game.execute(Action(color, ActionType.BUILD_ROAD, edge))

    game.state.current_player_index = game.state.current_turn_index = seat
    with patch("catanatron.apply_action.roll_dice", return_value=(3, 4)):
        roll = Action(game.state.colors[seat], ActionType.ROLL, None)
        game.execute(roll, validate_action=False)
    return game


def seats_on_tile(game, action):
    tile = game.state.board.map.land_tiles[action.value[0]]
    owners = [game.state.board.get_node_color(n) for n in tile.nodes.values()]
    return {game.state.colors.index(c) for c in owners if c is not None}


@pytest.mark.parametrize("seat", range(4))
def test_pruned_robber_move_hits_the_opponent_it_is_scored_against(seat):
    # Tiles are scored by the production of "P1", the next player in turn order.
    game = game_with_robber_moved_by(seat)
    color = game.state.colors[seat]

    pruned = list(prune_robber_actions(color, game, game.playable_actions))

    assert len(pruned) == 1
    assert seats_on_tile(game, pruned[0]) == {(seat + 1) % 4}


@pytest.mark.parametrize("seat", range(4))
def test_pruned_robber_move_costs_the_opponent_the_most(seat):
    game = game_with_robber_moved_by(seat)
    color = game.state.colors[seat]

    def opponent_production_after(action):
        game_copy = game.copy()
        game_copy.execute(action)
        sample = build_production_features(True)(game_copy, color)
        return value_production(sample, "P1")

    pruned = list(prune_robber_actions(color, game, game.playable_actions))
    left = [opponent_production_after(a) for a in game.playable_actions]

    assert len(pruned) == 1
    assert min(left) < max(left)
    assert opponent_production_after(pruned[0]) == min(left)


@patch("catanatron.players.tree_search_utils.value_production", return_value=0)
def test_equally_good_robber_moves_are_pruned_by_action_order(_):
    # Hash order would change from one Python process to the next.
    game = game_with_robber_moved_by(0)
    color = game.state.colors[0]
    actions = game.playable_actions
    tied = [action for action in actions if 1 in seats_on_tile(game, action)]
    assert len(tied) > 1

    assert list(prune_robber_actions(color, game, actions)) == [tied[0]]
    assert list(prune_robber_actions(color, game, actions[::-1])) == [tied[-1]]
