# Real-time surface-code decoder (work in progress)

Reads a quantum computer's error signals and works out whether the stored bit was flipped. It targets the accuracy of the slow Tesseract decoder in under 1 microsecond per round on one ordinary CPU core.

## Where it stands
A blind exam: fresh simulated shots the builders never saw, answers hidden from the program, noise p = 0.3%, one core of a shared 4-core Xeon.

| Distance | Shots | This decoder | PyMatching with correlations | Tesseract, light (beam 5) | Tesseract, strong (beam 20, 21 orders) |
|---|---|---|---|---|---|
| 7 | 1,000,000 | **483** failures, 0.56 us per round | 799, 1.64 | 529 | about 494 |
| 9 | 2,000,000 | **275**, 0.59 | 460, 3.63 | 397 | **219** |
| 11 | 1,000,000 | **35**, 0.72 | 54, 5.95 | not finished | about 30 |

At p = 0.2%: 161 against 295 for PyMatching with correlations at distance 7 (2,000,000 shots, 0.13 us per round), 21 against 31 at distance 9 (1,000,000 shots, 0.16) and 1 against 2 at distance 11 (500,000 shots, 0.26).

- Strong Tesseract is still clearly better at distance 9: 95% interval 35 to 78 fewer failures. At distance 7 the two tie. At distance 11 the counts are too small to tell.
- Tesseract ran on every shot any decoder got wrong plus ambiguous ones, not on the easy rest. See `bench/tess_ref.py`, `bench/strong_ref.py` and the score scripts.
- Times are averages. The slowest 1 in 1,000 shots take about a millisecond, the very slowest over 10.
- At p = 1% it is far slower, up to milliseconds per shot.
- It needs a processor with AVX-512.

## How it works
1. `fast.hpp` matches detections in pairs, exactly, first in one half of the error model and then in the other, using the first answer as a clue for the second. It also measures how close the opposite answer was.
2. If that margin is small, about 1 shot in 80 at distance 7, `cascade.hpp` looks again with better weights.
3. If it is still small, `hard.hpp` adds up the probability of many possible explanations for each answer and picks the larger total.

## Build and run
Needs an x86-64 CPU with AVX-512BW and g++ with C++20. The test bench needs `pip install stim pymatching tesseract-decoder numpy`.

    g++ -O3 -march=native -std=c++20 -o dec main.cpp
    python3 bench/gen.py case7 7 0.003 1000000 1234
    ./dec case7
    python3 bench/baseline.py case7 corr
