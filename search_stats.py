
import time

nodes = 0
tt_hits = 0
start_time = time.perf_counter()



def reset_stats():
    global nodes, start_time, tt_hits

    nodes = 0
    tt_hits = 0
    start_time = time.perf_counter()



def record_node():
    global nodes

    nodes += 1


def get_stats():

    elapsed = time.perf_counter() - start_time

    nps = int(nodes / elapsed) if elapsed > 0 else 0

    return {
        "nodes": nodes,
        "nps": nps,
        "time": round(elapsed, 3),
        "tt_hits": tt_hits
    }
    

def record_tt_hit():
    global tt_hits

    tt_hits += 1
