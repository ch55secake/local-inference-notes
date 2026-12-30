# How far can we extend a copy proposal?

This protocol was written after the eight-proposal test and before seeing the original-head results. The [screen on fixed Python answers](screen.csv) estimates 453 weighted verification rounds at length 15 and 295 at length 31 on the 24 functions from the first study. At the longer length a round could take up to 53.6% longer and still cut the interval from first token to last if the replies and round counts held. On the same answers, the estimated native count falls from 489 to 329. Whether either rule gains time depends on the actual GPU cost and the supply of copyable spans.

## New tasks

The [16 additional functions](transfer.jsonl) are taken from the Go command and JavaScript results explorer at Git revision `95caec32121ef80cef4fba748d883bc08bb7d92d`. We alternate languages. Each has two requests to change literals, two to rename identifiers, two to insert a line and two to delete code. These functions are new to the model trials. Like the Python tasks, they are from the same project. [The generator](transfer.py) freezes the original code, operation and rendered input hash. The expected functions parse with `gofmt` or `node --check` as applicable. We evaluate full text after trimming outer whitespace with a natural stop. We never execute a generated answer. Correct indentation and formatting are part of this task.

The primary comparison uses **native GPU lookup at 15 versus 31** on the 16 Go and JavaScript functions. The eight-proposal study gave no clear reason to prefer custom weighted alignment to native n-grams. Also run weighted alignment at both lengths and test both earlier 24-function Python panels as secondary measurements. The target keeps the AWQ checkpoint's original output projection throughout. Compare widths within one process. There is no relaxed acceptance.

## Before measurement

Use four settings per prompt in two balanced rotations. Keep the two passes together when resampling prompts. Report elapsed time, output length, first text, strict passes, changed IDs, block counts, host stalls and streaming gaps. The primary interval uses 10,000 paired draws. To recommend a change require a positive lower bound on time saved and no loss of a previously exact function. Report changes in greedy replies even if the exact score is unchanged. Record the elapsed times of individual pairs even when no improvement is visible.

A long block needs temporary recurrent state for every position. The original GPU has limited space while the regular service stays resident. Use two captured widths with one live request. Try 31 where the measured allocation leaves room. If the memory estimate or actual startup rules that out, record the reason and use 23 as the alternative against 15. Never force a larger allocation by terminating another job or offloading scoring weights.

The longest earlier input needs 1,538 positions when we reserve its full output limit plus a block of 32. Both routes in the new process use a context of 1,600 positions. The earlier 1,536-position experiments keep their original settings.

After the last request, the [driver](wide.py) tests the [edit terminal](editor.py) on four separate examples. These exercise streaming through a callback with Python, Go and JavaScript, including the same Python request under both copy rules. They are recorded separately. Measurement calls have no callback.

## Capacity amendment before the first timed request

The 31-proposal launch stopped before warmup. vLLM 0.36.0 required 2.13 GiB for one request at 1,600 positions. The 1,408 MiB pool exposed 1.35 GiB after its null block. The first estimate incorrectly used two captured widths to count recurrent cache groups. This hybrid model actually has **three** groups of eight recurrent layers plus eight full-attention layers. The maximum width determines the state needed by every group. Changing the number of captured widths does not change this count.

For 23 proposals the corrected minimum is 1,520 MiB including the null block. With the original run's 4,578 MiB peak reservation and 1,080 MiB pool, replacing the pool would raise the estimate to 5,018 MiB. The experiment's allocator cap is 4,948 MiB. We therefore did not launch 23. We use **19 against 15** for the same prompts, policies, endpoint and scoring criteria. The new allocation includes a spare block beyond the minimum. We retained at least 128 MiB of estimated allocator space for shape-dependent changes. The original output and recurrent state precision are unchanged.

The [capacity calculation](capacity.py) reconstructs this estimate, including the blocked attention layout. The [first stage](../provenance/wide-initial.sha256) can be reconstructed with `python3 -SB lookup/wide.py /fresh/path --first-attempt`. It is excluded from all timing tables because no requests ran.
