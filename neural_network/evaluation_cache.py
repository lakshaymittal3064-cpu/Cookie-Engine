import math

from collections import OrderedDict


DEFAULT_CACHE_CAPACITY = 65536


def neural_position_key(board):

    if board.chess960:
        raise ValueError("Chess960 is not supported")

    if not board.is_valid():
        raise ValueError("Cannot cache an invalid board")

    legal_ep = (
        board.ep_square
        if board.has_legal_en_passant()
        else None
    )

    return (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[True],
        board.occupied_co[False],
        board.turn,
        board.has_kingside_castling_rights(True),
        board.has_queenside_castling_rights(True),
        board.has_kingside_castling_rights(False),
        board.has_queenside_castling_rights(False),
        legal_ep,
        min(board.halfmove_clock, 100)
    )


class CachedNeuralEvaluator:

    def __init__(
        self,
        evaluator,
        capacity=DEFAULT_CACHE_CAPACITY
    ):

        if type(capacity) is not int or capacity < 0:
            raise ValueError(
                "Cache capacity must be a non-negative integer"
            )

        self._evaluator = evaluator
        self._capacity = capacity
        self._cache = OrderedDict()

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def capacity(self):

        return self._capacity

    @property
    def size(self):

        return len(self._cache)

    @property
    def hit_rate(self):

        total = self.hits + self.misses

        return self.hits / total if total else 0.0

    def stats(self):

        return {
            "capacity": self.capacity,
            "size": self.size,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate
        }

    def clear(self):

        self._cache.clear()

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def evaluate(self, board):

        key = neural_position_key(board)

        if key in self._cache:

            self.hits += 1

            self._cache.move_to_end(key)

            return self._cache[key]

        self.misses += 1

        prediction = float(
            self._evaluator.evaluate(board)
        )

        if (
            not math.isfinite(prediction)
            or not -1.0 <= prediction <= 1.0
        ):
            raise ValueError(
                "Invalid neural prediction"
            )

        if self._capacity == 0:

            return prediction

        if len(self._cache) >= self._capacity:

            self._cache.popitem(last=False)

            self.evictions += 1

        self._cache[key] = prediction

        return prediction
