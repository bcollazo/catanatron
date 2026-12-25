import time
import os
import json
from collections import defaultdict

from catanatron.game import GameAccumulator, Game
from catanatron.serialization import state_to_json
from catanatron.state_functions import (
    get_actual_victory_points,
    get_dev_cards_in_hand,
    get_largest_army,
    get_longest_road_color,
    get_player_buildings,
)
from catanatron.models.enums import VICTORY_POINT, SETTLEMENT, CITY


class VpDistributionAccumulator(GameAccumulator):
    """
    Accumulates CITIES,SETTLEMENTS,DEVVPS,LONGEST,LARGEST
    in each game per player.
    """

    def __init__(self):
        # These are all per-player. e.g. self.cities['RED']
        self.cities = defaultdict(int)
        self.settlements = defaultdict(int)
        self.devvps = defaultdict(int)
        self.longest = defaultdict(int)
        self.largest = defaultdict(int)

        self.num_games = 0

    def after(self, game: Game):
        winner = game.winning_color()
        if winner is None:
            return  # throw away data

        for color in game.state.colors:
            cities = len(get_player_buildings(game.state, color, CITY))
            settlements = len(get_player_buildings(game.state, color, SETTLEMENT))
            longest = get_longest_road_color(game.state) == color
            largest = get_largest_army(game.state)[0] == color
            devvps = get_dev_cards_in_hand(game.state, color, VICTORY_POINT)

            self.cities[color] += cities
            self.settlements[color] += settlements
            self.longest[color] += longest
            self.largest[color] += largest
            self.devvps[color] += devvps

        self.num_games += 1

    def get_avg_cities(self, color=None):
        if color is None:
            return sum(self.cities.values()) / max(self.num_games, 1)
        else:
            return self.cities[color] / max(self.num_games, 1)

    def get_avg_settlements(self, color=None):
        if color is None:
            return sum(self.settlements.values()) / max(self.num_games, 1)
        else:
            return self.settlements[color] / max(self.num_games, 1)

    def get_avg_longest(self, color=None):
        if color is None:
            return sum(self.longest.values()) / max(self.num_games, 1)
        else:
            return self.longest[color] / max(self.num_games, 1)

    def get_avg_largest(self, color=None):
        if color is None:
            return sum(self.largest.values()) / max(self.num_games, 1)
        else:
            return self.largest[color] / max(self.num_games, 1)

    def get_avg_devvps(self, color=None):
        if color is None:
            return sum(self.devvps.values()) / max(self.num_games, 1)
        else:
            return self.devvps[color] / max(self.num_games, 1)


class StatisticsAccumulator(GameAccumulator):
    def __init__(self):
        self.wins = defaultdict(int)
        self.turns = []
        self.ticks = []
        self.durations = []
        self.games = []
        self.results_by_player = defaultdict(list)

    def before(self, game):
        self.start = time.time()

    def after(self, game):
        duration = time.time() - self.start
        winning_color = game.winning_color()
        if winning_color is None:
            return  # do not track

        self.wins[winning_color] += 1
        self.turns.append(game.state.num_turns)
        self.ticks.append(len(game.state.action_records))
        self.durations.append(duration)
        self.games.append(game)

        for color in game.state.colors:
            points = get_actual_victory_points(game.state, color)
            self.results_by_player[color].append(points)

    def get_avg_ticks(self):
        return sum(self.ticks) / max(len(self.ticks), 1)

    def get_avg_turns(self):
        return sum(self.turns) / max(len(self.turns), 1)

    def get_avg_duration(self):
        return sum(self.durations) / max(len(self.durations), 1)


class JsonDataAccumulator(GameAccumulator):
    def __init__(self, output):
        self.output = output

    def after(self, game):
        filepath = os.path.join(self.output, f"{game.id}.json")
        with open(filepath, "w") as f:
            f.write(json.dumps(state_to_json(game)))
