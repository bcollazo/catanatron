"""Regression tests for trade validation, Friendly Robber, and Knight state."""

from catanatron.apply_action import apply_action
from catanatron.game import Game, is_valid_action, is_valid_trade
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color, RandomPlayer
from catanatron.state_functions import player_key

COLORS = (Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE)


def _played_past_initial(seed=1, **kwargs):
    game = Game([RandomPlayer(c) for c in COLORS], seed=seed, **kwargs)
    while game.state.is_initial_build_phase:
        game.play_tick()
    return game


def test_is_valid_trade_rejects_negatives_bools_and_wrong_length():
    assert not is_valid_trade((-1, 2, 0, 0, 0, 0, 0, 1, 0, 0))
    assert not is_valid_trade((1, 0, 0, 0, 0, -1, 0, 0, 0, 2))
    assert not is_valid_trade((1, 0, 0, 0, 0))
    assert not is_valid_trade((1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0))
    assert not is_valid_trade((True, 0, 0, 0, 0, 0, 0, 0, 0, 1))
    assert is_valid_trade((1, 0, 0, 0, 0, 0, 0, 0, 0, 1))


def test_offer_trade_checks_hand_and_blocks_during_road_building():
    game = _played_past_initial(seed=2)
    color = game.state.current_color()
    key = player_key(game.state, color)
    game.state.player_state[f"{key}_HAS_ROLLED"] = True
    game.state.player_state[f"{key}_WOOD_IN_HAND"] = 0
    game.state.current_prompt = ActionPrompt.PLAY_TURN
    offer = Action(color, ActionType.OFFER_TRADE, (1, 0, 0, 0, 0, 0, 1, 0, 0, 0))

    assert not is_valid_action(game.playable_actions, game.state, offer)

    game.state.player_state[f"{key}_WOOD_IN_HAND"] = 2
    assert is_valid_action(game.playable_actions, game.state, offer)

    game.state.is_road_building = True
    assert not is_valid_action(game.playable_actions, game.state, offer)


def test_friendly_robber_uses_visible_vps_not_hidden_vp_cards():
    game = _played_past_initial(seed=3, friendly_robber=True)
    mover = game.state.current_color()
    target = next(c for c in COLORS if c != mover)
    tkey = player_key(game.state, target)
    assert game.state.player_state[f"{tkey}_VICTORY_POINTS"] == 2
    game.state.player_state[f"{tkey}_VICTORY_POINT_IN_HAND"] += 1
    game.state.player_state[f"{tkey}_ACTUAL_VICTORY_POINTS"] += 1

    game.state.current_prompt = ActionPrompt.MOVE_ROBBER
    actions = generate_playable_actions(game.state)
    robbed_targets = {
        a.value[1] for a in actions if a.action_type == ActionType.MOVE_ROBBER
    }
    assert target not in robbed_targets


def test_play_knight_sets_is_moving_knight():
    game = _played_past_initial(seed=4)
    color = game.state.current_color()
    key = player_key(game.state, color)
    game.state.player_state[f"{key}_KNIGHT_IN_HAND"] = 1
    game.state.player_state[f"{key}_KNIGHT_OWNED_AT_START"] = True
    apply_action(game.state, Action(color, ActionType.PLAY_KNIGHT_CARD, None))
    assert game.state.is_moving_knight is True
    assert game.state.current_prompt == ActionPrompt.MOVE_ROBBER
