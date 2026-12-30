from contextlib import contextmanager
from contextvars import ContextVar

from evaluation import evaluate_position as classical_evaluate

from transposition import clear_table
from killer_moves import clear_killers
from history_moves import clear_history


_active_evaluator = ContextVar(
    "active_search_evaluator",
    default=None
)


def evaluate_position(board):

    evaluator = _active_evaluator.get()

    if evaluator is None:
        return classical_evaluate(board)

    return evaluator(board)


def experimental_evaluation_active():

    return _active_evaluator.get() is not None


def clear_search_memory():

    clear_table()
    clear_killers()
    clear_history()


@contextmanager
def use_search_evaluator(evaluator):

    evaluate = getattr(evaluator, "evaluate", None)

    if not callable(evaluate):
        raise TypeError(
            "Evaluator must provide an evaluate(board) method"
        )

    if experimental_evaluation_active():
        raise RuntimeError(
            "Nested evaluation sessions are not supported"
        )

    # Prevent reuse of scores from another evaluation mode.

    clear_search_memory()

    token = _active_evaluator.set(evaluate)

    try:

        yield evaluator

    finally:

        _active_evaluator.reset(token)

        # Experimental TT entries must not enter
        # subsequent classical searches.

        clear_search_memory()
