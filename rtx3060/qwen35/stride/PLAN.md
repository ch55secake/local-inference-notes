# How far ahead should Qwen3.5 draft on Rake?

This plan was recorded before the new server finished loading. It follows the earlier 4B Sprint experiment. The original three code responses accepted position four more often than the three short stories did, 129/344 versus 25/384 steps. Those responses motivate the test and are excluded from its fresh prompts.

## Primary comparison

Use the same Qwen3.5-4B model, English draft vocabulary, output scoring, vLLM block verifier and no prefix cache. Compare 2, 3 and 4 draft tokens on the same server. The default comparator has four. Test one active stream. Measure from sending the request to receiving the last event, with a separate first visible text time. Read engine counters for every request. Verify the requested draft count against the counters. Rotate the six possible orders, balanced within each category.

Use [24 new prompts](contrast.json) split evenly between stories and code. The first pass uses temperature 0.7 and a 256-token cap. Report any early stops. Compare token throughput by category and across the full set. Also run greedy decoding to compare response identity, elapsed time on identical outputs and throughput on all prompts. The verified target still uses Sprint's approximate rescoring, so differences are possible even in greedy decoding.

A length that helps one task may not help another. Evaluate a simple rule learned from the earlier runs, three for stories and four for code. Report how it compares with each fixed width. Choosing the best result after seeing each prompt is not a deployable rule. Log pauses, workload effects and variation between requests. Never silently remove pauses. Repeat in reverse order for confirmation where useful. Look for a gain of at least 3% and a consistent per-prompt direction before making a performance recommendation.

## Additional checks

Keep the six old fixed-length prompts as a compatibility control. The 18 mixed prompts, five essay prompts and [12 more new requests](cases.json) assess usefulness with normal stopping, including the effect of answer length. Check the previous simple exact-answer tasks where appropriate. There is no relaxed verifier, content truncation trick, or response cache. All output is generated afresh. The 256-token trials measure speed on a generated prefix, not completion of a task. The program does not execute model output.

## Secondary code check

Added while the first model was loading, before any measurements. Use [twelve code edits](edits.py) where correctness has a concrete definition. Run sampled and greedy generation. Compare the entire returned snippet with a known transformation, ignoring only leading and trailing whitespace. An alternative correct implementation or an extra code fence can fail this strict test. Generated text is never executed. Report time, passed edits and the number of successful edits per minute, counting the time spent on unsuccessful attempts.

## Follow-up latency and concurrency measurements

Planned after the 24-prompt sampling run, whose proposed rule gained 0.05%. First measure the wait for first text on synthetic requests of 64–4,000 input tokens. Retain the initial visit per size and the median of three further trials. All prompts use the normal verifier and no cached prefix.

Then measure aggregate throughput on 24 greedy 256-token requests grouped into six blocks of four, with two stories and two coding prompts per block. Rotate all six orders of one, two and four concurrent clients. Use no per-request overrides. The server's dynamic schedule uses four draft tokens for one active request, three for two and two for three or four. This compares working service configurations, with both concurrency and draft length changing. Report time to first text, per-request duration, throughput for the whole group and reply identity. A faster batch might slow down each user.

## Confirmation after the greedy results

On all twelve 256-token greedy stories, two drafts improved speed over four, while the opposite held on all twelve coding prompts. Test [twelve new requests for complete stories](fiction.json) with greedy decoding and a 768-token cap. Check elapsed time, equality and stop reasons, including all outliers. Also reverse the order of the sampled code edits. A 322 ms time to first text on one four-draft request coincided with 245 ms of scope I/O stalls and might have changed the ranking.

## Larger coding edits

The small greedy edits accepted position four 106 times in 206 steps, much more frequently than original code generation. Before trying longer drafts, check twelve [edits to real functions](patches.json) from the experiment itself. These are fixed snapshots of code written for this measurement. Require a literal match to the transformed snippet after trimming outer whitespace. None of these prompts include private code. Do not execute responses. A correct response includes a large amount of unchanged code, so speed here may be very different from writing new code.

## Second server plan

The repeatable difference between writing and code suggests testing longer drafts. On 12 small greedy edits, position four survived on 51% of steps. On twelve Python function edits it survived on 57%. The corresponding figures for the first twelve greedy story prefixes and the twelve new complete stories were about 5% and 4%.

Use another private vLLM instance after shutting down the first one. Configure graph sizes for two, four, six and eight drafts. For one unmarked stream retain four drafts. Compare 4/6/8 across the small and larger code edits, plus code generation and story prefixes as a control. Keep greedy output matching, complete answers, strict correctness and end-to-end latency as primary checks for edits. Reverse the order and compare with the original four-draft replies.

Test a separate adaptive option on the same instance. Use no task label or text. Start with four drafts. For each verified step after the initial prefill token, observe whether the visible output-token counter advanced by three or more, which normally means acceptance of the first two proposals. Keep a moving window of at most 32 observations, waiting for eight before making any change. Use two extra hits in four prior observations. With greedy decoding choose two drafts below 38%, four up to 62%, six up to 70%, eight from 70%. For sampling use 30% for the low threshold. These choices are exploratory and derived from the first server's data. Test this against a fixed four on additional unseen tasks before drawing a conclusion.

### Held-out evaluation

Before generating anything with the eight-draft instance, reserve [12 further function edits](updates.json) and [24 open responses](fresh.json), twelve short stories and twelve coding prompts. All are different from the tasks used in choosing the thresholds. Run greedy decoding with natural stopping and caps of 768 tokens per edit and 1,024 for the open questions. Compare four versus automatic on all 36. Include a fixed eight on edits. Count exact responses, total time and any differences between the generated texts. Keep the first set of 12 coding functions and the earlier 24 prefixes as development measurements. [The run list](protocol.json) records the intended order, temperature and length options. The prefixes in the filenames identify the second launch.

### Six-draft confirmation

The first 12 larger edits ran 8.0% faster at six than at four. The original plan for the held-out edits includes four, eight and automatic. Before generating any of those edits, add a separate six-versus-four paired run on the same 12 functions. Use alternating order and greedy generation. Use this paired run for the six-draft estimate on held-out edits. Retain the original four, eight and automatic comparison separately.

## Instruction order and successful edits

Added after examining failures on the first 24 Python functions. Six drafts produced the same answers as four, including missed instructions on six of the last twelve tasks. Test whether placing the editing instruction after the function changes how many edits actually pass. Preserve all bytes of each of the two blocks, change only which goes first and use a blank line as the separator. Do not add a second copy, delimiters or hints. Compare both four and six drafts at temperature zero. Rotate a balanced four-condition order within each set of four prompts. Use the same seed, 768-token limit, uncached input and strict whole-function score as above.

Use the previous 24 only for exploration. Freeze [24 additional functions and requests](placement.json) before measuring either ordering. These are separate functions from this experiment and its predecessor. They tend to ask for multiple changes. For these fresh examples the main outcome is exact edits per minute, including the cost of every failure, with six drafts. Also report which tasks switched from correct to incorrect or vice versa, exact matches across draft lengths and the results with four drafts. These small, hand-written tasks cannot establish how reliably the ordering works on other models, programming languages, or long conversations.
