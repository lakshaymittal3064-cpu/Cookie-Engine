
import chess
import time
from iterative import iterative_deepening

board = chess.Board()

depth = 64
thinking_time = 5

print("Starting Position:")
print(board)

start_time = time.perf_counter()

best_move = iterative_deepening(
    board,
    depth,
    verbose=True,
    time_limit=thinking_time
)

end_time = time.perf_counter()

print("\nBest Move:", best_move)
print("Maximum Search Depth:", depth)
print("Allowed Thinking Time:", thinking_time, "seconds")
print("Thinking Time:", round(end_time - start_time, 3), "seconds")

board.push(best_move)

print("\nUpdated Position:")
print(board)
