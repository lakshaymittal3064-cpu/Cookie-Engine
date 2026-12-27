
import time


class SearchTimeout(Exception):
    pass


def create_deadline(seconds):
    return time.perf_counter() + seconds



def check_time(deadline):

    if deadline is None:
        return

    if isinstance(deadline, tuple):
        deadline, stop_event = deadline

        if stop_event is not None:
            if stop_event.is_set():
                raise SearchTimeout()

    if deadline is not None:
        if time.perf_counter() >= deadline:
            raise SearchTimeout()

def create_search_control(seconds=None, stop_event=None):

    deadline = None

    if seconds is not None:
        deadline = create_deadline(seconds)

    return deadline, stop_event