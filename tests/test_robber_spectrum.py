"""Regression test for MOVE_ROBBER chance branches in execute_spectrum."""

import pytest

from catanatron.game import Game
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color, RandomPlayer
from catanatron.players.tree_search_utils import execute_spectrum
from catanatron.state_functions import player_key

COLORS = (Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE)


def test_move_robber_branches_weight_by_victim_hand_and_move_robber():
    game = Game([RandomPlayer(c) for c in COLORS], seed=7)
    while game.state.is_initial_build_phase or not any(
        a.action_type == ActionType.ROLL for a in game.playable_actions
    ):
        game.play_tick()

    color = game.state.current_color()
    victim = next(c for c in COLORS if c != color)
    vkey = player_key(game.state, victim)
    for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"):
        game.state.player_state[f"{vkey}_{r}_IN_HAND"] = 0
    game.state.player_state[f"{vkey}_WOOD_IN_HAND"] = 3
    game.state.player_state[f"{vkey}_ORE_IN_HAND"] = 1

    game.state.current_prompt = ActionPrompt.MOVE_ROBBER
    tile_coord = next(
        coord
        for coord, tile in game.state.board.map.land_tiles.items()
        if coord != game.state.board.robber_coordinate
        and any(
            game.state.board.buildings.get(nid, (None,))[0] == victim
            for nid in tile.nodes.values()
        )
    )
    action = Action(color, ActionType.MOVE_ROBBER, (tile_coord, victim))
    outcomes = execute_spectrum(game, action)
    by_card = {g.state.action_records[-1].result: (g, p) for g, p in outcomes}
    assert set(by_card) == {"WOOD", "ORE"}
    assert by_card["WOOD"][1] == pytest.approx(0.75)
    assert by_card["ORE"][1] == pytest.approx(0.25)
    for g, _ in outcomes:
        assert g.state.board.robber_coordinate == tile_coord
        assert g.state.current_prompt == ActionPrompt.PLAY_TURN
