# Real-time surface-code decoder (work in progress)

Reads a quantum computer's error signals and works out whether the stored bit was flipped. It targets the accuracy of the slow Tesseract decoder in under 1 microsecond per round on one ordinary CPU core.

## Where it stands
A blind exam: fresh simulated shots the builders never saw, answers hidden from the program, noise p = 0.3%, one core of a shared 4-core Xeon.

| Distance | Shots | This decoder | PyMatching with correlations | Tesseract, light (beam 5) | Tesseract, strong (beam 20, 21 orders) |
|---|---|---|---|---|---|
| 7 | 1,000,000 | **480** failures, 0.67 us per round | 788, 1.74 | 527 | about 477 |
| 9 | 500,000 | **65**, 0.60 | 112, 3.79 | 102 | about 60 |
| 11 | 300,000 | **11**, 0.80 | 14, 6.92 | not finished | not run |

- At distance 7 it ties strong Tesseract. At distance 9 strong Tesseract is slightly ahead. At distance 11 there are too few failures to compare.
- Tesseract ran on every ambiguous shot, or a sample of them, not on the easy ones. See `bench/tess_ref.py`, `bench/strong_ref.py` and the score scripts.
- Times are averages. The slowest shots take milliseconds.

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
