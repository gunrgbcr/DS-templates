# Real-time surface-code decoder (work in progress)

Reads a quantum computer's error signals and works out whether the stored bit was flipped. It targets the accuracy of the slow Tesseract decoder in under 1 microsecond per round on one ordinary CPU core.

## Where it stands
Fresh simulated shots, never used while building, noise p = 0.3%, one core of a shared 4-core Xeon:

| Distance | Shots | This decoder: failures, us per round | PyMatching with correlations: failures, us per round |
|---|---|---|---|
| 7 | 1,000,000 | 635, 0.30 | 802, 1.60 |
| 9 | 500,000 | 70, 0.42 | 96, 4.07 |
| 11 | 200,000 | 4, 0.56 | 10, 7.24 |

At distance 11 there are too few failures to compare accuracy. Tesseract's accuracy is not reached yet. The slowest 0.1% of shots take 50 to 240 us each.

## Build and run
Needs an x86-64 CPU with AVX-512BW and g++ with C++20. The test bench needs `pip install stim pymatching tesseract-decoder numpy`.

    g++ -O3 -march=native -std=c++20 -o dec main.cpp
    python3 bench/gen.py case7 7 0.003 1000000 1234
    ./dec case7
    python3 bench/baseline.py case7 corr
