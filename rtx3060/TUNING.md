# What changed on the 12 GiB RTX 3060

All measurements below come from warmed, sequential vLLM requests on Rake. The first comparison holds the 4B Qwen3 verifier fixed. Only the small EAGLE-3 model that proposes tokens changes. The next comparison uses an optional copy with different verifier weights. The last comparison uses the original 4B verifier and the text already in the prompt.

[Methods](METHODS.md) · [Replay](FASTER-REPLAY.md) · [All timings and matched subsets](speed-sweep.csv) · [Original data](results/)

## 1. Proposing new code

Time covers the 11 Python prompts carried forward from the original follow-up. The rightmost column counts byte-identical replies relative to the three-token, uncompressed draft repeat. The decode column gives the median rate after the first token bundle. The next column includes all first-token delays.

| Draft | Total seconds | Decode tok/s | Effective tok/s | Identical replies |
|---|---:|---:|---:|---:|
| None | 17.14 | 103 | 101 | 8/11 |
| Original, three tokens | 11.46 | 165 | 153 | 11/11 |
| Original, four tokens | 11.99 | 156 | 146 | 11/11 |
| INT4, three tokens | 9.05 | 222 | 194 | 11/11 |
| INT4, three tokens again | 9.06 | 221 | 194 | 11/11 |
| INT4, three tokens, smaller groups | 9.27 | 209 | 189 | 11/11 |
| INT4, four tokens | 9.32 | 215 | 193 | 10/11 |
| INT4, five tokens | 9.27 | 223 | 189 | 11/11 |

Using groups of 32 weights instead of 128 increased the draft to 123,189,040 bytes. It preserved the same replies but did not improve total time. The three-token INT4 draft with groups of 128 improved [every one of those 11 response times](pairs-qe3b-int4d3.csv) and saved 21% overall versus the previous three-token draft. Against the server with no draft, the eight prompts returning identical text took 5.29 seconds versus 10.24 seconds. The remaining three had different text in both three-token variants compared to the plain server.

The [duration parser](writing.py) was excluded from this timing comparison before the follow-up. With all twelve requests included, the original three-token draft took 20.92 seconds and its INT4 version took 16.79 seconds. Both produced exactly the same 3,291 tokens in total and each hit the parser limit. With four INT4 draft tokens, the parser finished in 701 tokens but included an assertion that 3 hours 15 minutes equals 1,350 seconds. It equals 11,700 seconds.

## 2. Changing the verifier

The optional `head8` setting uses the same INT4 draft and reduces the main model's final projection from BF16 to INT8. The verifier tensors are staged under a separate directory. The change reduced loaded model memory from 3.38 GiB to 3.03 GiB, including the compressed draft.

On the same 11 prompts this copy took **8.11 seconds**, with a median decode rate of **246 tokens/s** and an effective rate of **215 tokens/s**. Exactly ten replies matched the old draft. The remaining function was unchanged but its sample assertions differed. The ten identical replies took 7.30 seconds versus 10.21 seconds with the old uncompressed draft. On the separately reported parser it also produced the incorrect 1,350-second assertion. A [direct comparison](pairs-int4d3-head8d3.csv) preserves the text and timing differences as separate fields.

## 3. Copying code after a small edit

The 12 edit prompts returned a total of 2,276 tokens. Every row in this table returned exactly the same output strings. Eleven changes matched the requested Python syntax tree. A variable rename introduced the same unintended typo in each run.

| Proposer | Total seconds | Decode tok/s | Effective tok/s | Stream events |
|---|---:|---:|---:|---:|
| None | 23.58 | 103 | 97 | 2,276 |
| Built-in, 12 guesses, 3–8 token match | 4.71 | 620 | 483 | 317 |
| Built-in, 15 guesses, 1–8 token match | 3.69 | 967 | 617 | 231 |
| Built-in, 31 guesses, 1–8 token match | 3.53 | 1,011 | 645 | 165 |
| Alignment, 31 guesses | 3.47 | 1,244 | 656 | 147 |
| Alignment, repeat | 3.27 | 1,238 | 696 | 147 |
| Alignment with gaps, 31 guesses | 3.07 | 1,228 | 742 | 135 |
| Alignment with gaps, repeat | 3.15 | 1,234 | 723 | 135 |
| Alignment with gaps, 47 guesses | 3.56 | 1,166 | 639 | 113 |

The two runs allowing gaps saved [13%](pairs-ng31-gap31.csv) and [11%](pairs-ng31-gap31b.csv) relative to the built-in 31-token setting. A gain on a long snippet can outweigh small losses on shorter ones. On the first run, the six longer inputs accounted for 438 ms of the 466 ms saved. The GPU still processes the supplied prompt before decoding. In the first gap run, the sum of the twelve first-token waits was 1.14 seconds.

The 47-token trial had more disk contention and longer first-token waits. Excluding those waits, it still took 2.08 seconds versus 1.93 and 1.92 seconds with 31 guesses.

The 31-token built-in method took 9.01 seconds on the first six **new** functions, versus 3.70 seconds for compressed EAGLE-3. The fast editing numbers apply to replies with long spans copied from supplied code. They do not imply a comparable gain when writing new code, running tools or completing entire engineering tasks.
