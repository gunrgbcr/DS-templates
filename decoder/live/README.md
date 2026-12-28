# Decoder for long runs on noisy chips
The decoder in the parent folder treats a whole recording as one puzzle. This one slides along it, so the cost per round stays level from 10 to 250 rounds.

    g++ -O3 -march=native -std=c++20 -o dec main.cpp
    ./dec CASE                                  # fast: a few matchings settle each doubtful window
    CAREFUL=1 HAND=5 MIDDLE=1 ./dec CASE        # middle
    ENS=0 CAREFUL=1 ./dec CASE                  # careful: the thorough sweep on each doubtful window
    LIVE=1 ./dec CASE                           # settles blocks as rounds arrive

CASE needs `truth.npy` with the true answers, used only to count failures at the end. `../bench/willow_case.py` makes one from a Willow recording.
