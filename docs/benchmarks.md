# Benchmarks

Measured in December 2026. Your numbers will differ; the relations should not.

## Speed

175 s of public English speech in 30 clips, 8 threads, on a current Intel desktop CPU with AVX-VNNI. Median of three runs taken in turns, loading
not counted. The other engines are their published Linux builds with 8-bit weights; Cohere's code runs in PyTorch 2.16 with 32-bit weights.

| | Nano | | 2B | |
|---|---:|---:|---:|---:|
| **longhand** | **1.15 s** | **152x** | **3.98 s** | **44x** |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) 0.8.61 | 4.34 s | 40x | 11.57 s | 15x |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) 0.6.0 | 4.96 s | 35x | 13.96 s | 13x |
| [cohear](https://github.com/5z3f/cohear) 0.1.0 | 5.14 s | 34x | 21.41 s | 8x |
| Cohere's code in transformers 5.27 | 6.87 s | 25x | 20.88 s | 8x |

All five got 23 of 452 words wrong with Nano and 21 with 2B. On an Apple M1 laptop chip, Nano runs at 63x with 6 threads.

Loading takes 0.1 s for Nano and 0.3 s for 2B once the file is in the system's cache.

## Accuracy

Word errors in 96 minutes of English from eight public sets (audiobooks, Common Voice, meetings, earnings calls, financial talks, parliament,
podcasts, Indian accents), counted by the rules of the Open ASR leaderboard:

| | Clean text | Verbatim |
|---|---:|---:|
| 2B | 5.7 % | 5.1 % |
| Nano | 6.3 % | 5.7 % |

Against Cohere's own code:

| | Nano | 2B |
|---|---|---|
| `--exact`, 14 languages (FLEURS) | 56 of 56 texts identical | 28 of 28 texts identical |
| 8-bit weights (the default), 14 languages | 2.28 % wrong letters, Cohere's 2.28 % | 1.30 %, Cohere's 1.30 % |
| 8-bit weights, LibriSpeech | 1.78 % wrong words, Cohere's 1.79 % | 1.50 %, Cohere's 1.50 % |

With `--exact`, every step from the sound to the last layer agrees with Cohere's code to about six digits.

## Word list

150 rare names in the list, of which a clip contains one or none. Names written correctly:

| | Without the list | With it |
|---|---:|---:|
| 2B | 75 % | 82 % |
| Nano | 71 % | 82 % |

Neither wrote more names where there were none.

## Which instructions were tried

AVX2, AVX-VNNI, NEON and NEON with dot products on real chips; AVX-512 VNNI and I8MM in emulators. The tests check that all of them give the
same bits.
