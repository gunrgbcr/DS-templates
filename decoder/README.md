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
- This is one noise model, on simulated shots. Real chip data is in the next section.
- At p = 1% it is far slower, milliseconds per shot, and no longer tuned.
- It needs a processor with AVX-512.

An earlier version lost to strong Tesseract at distance 9: 275 failures against 219 on 2,000,000 shots. Those shots were then used to find out why, so they are not counted above.

## On Google's Willow chip
The [public recordings](https://zenodo.org/records/13273331) of the 105-qubit chip come with the answers Google's own decoders gave, so every row compares the same shots. This decoder ran as it was, with Google's "RL-optimized" error model and nothing tuned on this data.

| Distance | Rounds | Shots | This decoder | Libra (51 matchings) | Harmony | Google's correlated matching |
|---|---|---|---|---|---|---|
| 3 | 10 | 900,000 | **55,222** failures | 55,861 | 56,777 | 58,351 |
| 5 | 10 | 400,000 | **11,576** | 12,132 | 12,511 | 13,774 |
| 5 | 30 | 400,000 | **40,109** | 42,159 | 43,634 | 47,504 |
| 7 | 10 | 100,000 | **1,209** | 1,314 | 1,372 | 1,644 |
| 7 | 13 | 100,000 | **1,650** | not given | 1,916 | 2,274 |
| 7 | 30 | 100,000 | **4,921** | 5,105 | 5,572 | 6,412 |
| 7 | 50 | 15,000 | 1,203 | **1,196** | 1,351 | 1,459 |

- It beats Libra in 36 of the 38 recordings with 10 or 30 rounds. At 50 rounds they tie. Longer runs, up to 250 rounds, were not tried.
- Tesseract at its strong setting, distance 7, 10 rounds: about 1,307 failures against 1,209. It ran on 7,200 of the 8,837 hard shots, picked at random. On those, 107 were wrong only here and 177 only there (p = 0.00004).
- **It is not real-time here.** Willow is several times noisier than the simulations above, so many more shots need the slow steps: about 20 us per round at distance 7 with 10 rounds, 55 with 30. The chip takes 1.1 us per round. PyMatching with correlations takes 4 to 5.
- Google's paper also reports a trained neural network with a lower error per round than Libra's (0.143% against 0.171% at distance 7). Its answers are not in the recordings, so it is not compared here.

## Related work
The two-stage idea is not new. The closest work found is [arXiv:2612.20553](https://arxiv.org/abs/2612.20553) (December 2026): matching, a confidence gate, then an ensemble. It is reported to need 7 to 14 us per round at p = 0.3%, distances 7 to 11, on one core of other hardware. [arXiv:2612.06400](https://arxiv.org/abs/2612.06400) reports higher accuracy than Tesseract, also at tens of microseconds per round. No report was found of Tesseract's accuracy at under 1 us per round, on average, on one processor core.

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

Score it on a Willow recording, where SRC is an unpacked folder such as `d7_at_q6_7/X/r10`:

    python3 bench/willow_case.py SRC willow rl_optimized
    ./dec willow 50000 willow/ours.bin
    python3 bench/willow_score.py SRC willow willow/ours.bin
    python3 bench/willow_tesseract.py SRC willow 0 1 3000
