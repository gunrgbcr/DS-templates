# Real-time surface-code decoder (work in progress)

Reads a quantum computer's error signals and works out whether the stored bit was flipped. It targets the accuracy of the slow Tesseract decoder in under 1 microsecond per round on one ordinary CPU core.

## Where it stands
Blind exams: fresh simulated shots the builders never saw, answers hidden from the program, the program frozen first. Noise p = 0.3%, one core of a shared 4-core Xeon.

| Distance | Shots | This decoder | PyMatching with correlations | Tesseract, strong (beam 20 with climbing, 21 orders) | Shots only ours / only Tesseract got wrong |
|---|---|---|---|---|---|
| 7 | 2,000,000 | **914** failures, 0.58 us per round | 1,595, 1.6 | 979, 2,300 | 94 / 159, p = 5e-05 |
| 9 | 4,500,000 | **523**, 0.52 | 1,004, 3.0 | 565, 5,500 | 82 / 124, p = 0.004 |
| 11 | 5,300,000 | **164**, 0.66 | 346, 5.4 | 163, 26,000 | 42 / 41, a tie |

Each exam on its own, ours against strong Tesseract: distance 7: 455 to 482, 459 to 497; distance 9: 61 to 58, 215 to 251, 247 to 256; distance 11: 9 to 9, 58 to 54, 97 to 100. The small example below, with 100,000 shots, goes the other way: 49 to 42.

At p = 0.2%, same rules:

| Distance | Shots | This decoder | PyMatching with correlations | Tesseract, strong |
|---|---|---|---|---|
| 7 | 2,000,000 | **152**, 0.14 | 295, 1.25 | 165 |
| 9 | 1,000,000 | **17**, 0.16 | 31, 2.9 | 17 |
| 11 | 500,000 | **0**, 0.27 | 2, 3.3 | 1 |

How to read it:

- Tesseract ran on every shot that this decoder, PyMatching, or this decoder's own confidence marked as difficult, and on a random sample of the other ambiguous shots, where it made no mistakes. The easy rest counts as right for Tesseract, so its totals can only be too low.
- Times are averages. The slowest 1 in 1,000 shots take 0.3 to 0.7 ms, the slowest of a million 12 to 28 ms. A machine that needs an answer for every shot on time needs a cut-off.
- This is one noise model, on simulated shots. It has not run on data from a real chip.
- At p = 1% it is far slower, milliseconds per shot, and no longer tuned.
- It needs a processor with AVX-512.

An earlier version lost to strong Tesseract at distance 9: 275 failures against 219 on 2,000,000 shots. Those shots were then used to find out why, so they are not counted above.

## How it works
1. `fast.hpp` matches detections in pairs, exactly, first in one half of the error model and then in the other, using the first answer as a clue for the second. It also measures how close the opposite answer was.
2. If that margin is small, 1 to 3 shots in 100, `cascade.hpp` finds the best explanation for each of the two answers, each with its own clues, and compares them.
3. If those are still close, about 1 shot in 150 at distance 7 and 1 in 600 at distance 9, `hard.hpp` adds up the probability of many possible explanations for each answer and picks the larger total. It widens its search when it is unsure or disagrees with step 2.

## Build and run
Needs an x86-64 CPU with AVX-512BW and g++ with C++20. The test bench needs `pip install stim pymatching tesseract-decoder numpy`.

    g++ -O3 -march=native -std=c++20 -o dec main.cpp
    python3 bench/gen.py case7 7 0.003 1000000 1234
    ./dec case7
    python3 bench/baseline.py case7 corr

Compare with Tesseract at its strong setting (slow, so it takes a share of the shots; run parts side by side):

    python3 bench/baseline.py case7 plain
    python3 bench/gap.py case7
    ./dec case7 99999999 case7/ours.bin
    CONF=5.5 python3 bench/strong_ref.py case7 case7/ours.bin 0.03 4000 0 1 3000
    python3 bench/strong_score.py case7 case7/ours.bin
    python3 bench/score.py case7 case7/ours.bin

Seeds of the exams: 910071 and 930071 (distance 7), 910091, 930091 and 940091 (9), 910111, 930111 and 940111 (11); at p = 0.2%, 920072, 920092 and 920112. `robust.cpp` feeds it garbage and checks that two decoders in one program agree; build it with `-fsanitize=address,undefined`.
