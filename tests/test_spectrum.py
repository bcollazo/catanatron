"""The search's chance nodes: each branch must really be its outcome."""

import pytest

from catanatron.game import Game
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color, RandomPlayer
from catanatron.players.tree_search_utils import execute_spectrum
from catanatron.state_functions import player_key

COLORS = (Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE)


def _game_at_roll():
    game = Game([RandomPlayer(c) for c in COLORS], seed=7)
    while game.state.is_initial_build_phase or not any(
        a.action_type == ActionType.ROLL for a in game.playable_actions
    ):
        game.play_tick()
    return game


def test_roll_branches_show_each_sum_and_leave_the_dice_alone():
    game = _game_at_roll()
    roll = next(a for a in game.playable_actions if a.action_type == ActionType.ROLL)
    rng = game.state.random.getstate()
    outcomes = execute_spectrum(game, roll)
    sums = [sum(g.state.action_records[-1].result) for g, _ in outcomes]
    assert sums == list(range(2, 13))
    assert sum(p for _, p in outcomes) == pytest.approx(1.0)
    assert game.state.random.getstate() == rng  # searching drew no real dice


def test_dev_card_branches_do_not_peek_at_the_deck():
    game = _game_at_roll()
    color = game.state.current_color()
    game.execute(next(a for a in game.playable_actions if a.action_type == ActionType.ROLL))
    while game.state.current_color() != color or game.state.current_prompt != ActionPrompt.PLAY_TURN:
        game.play_tick()
    key = player_key(game.state, color)
    for resource in ("SHEEP", "WHEAT", "ORE"):
        game.state.player_state[f"{key}_{resource}_IN_HAND"] += 1

    top = game.state.development_listdeck[-1]
    outcomes = execute_spectrum(game, Action(color, ActionType.BUY_DEVELOPMENT_CARD, None))
    drawn = {g.state.action_records[-1].result: p for g, p in outcomes}
    assert len(drawn) == 5  # every kind of card, not just the real top one
    assert sum(drawn.values()) == pytest.approx(1.0)
    for card, (g, _) in zip(drawn, outcomes):
        assert g.state.player_state[f"{key}_{card}_IN_HAND"] >= 1
    assert game.state.development_listdeck[-1] == top  # untouched

