# Results by topic

[Experiment guide](../README.md#find-an-experiment) · [How to read the columns](../README.md#reading-the-timing-data) · [Protocols](../PROTOCOL.md) · [Raw traces](../data/)

Start with [main.csv](overview/main.csv) for first reads, follow-ups and edits at 32K, 49K and 65K. To inspect an individual answer, match its `profile`, `suite` and `case` in [requests.csv](overview/requests.csv) with the corresponding [trace](../data/). The [offline explorer](../explorer.html) puts selected responses side by side.

## Reading and serving

| Folder | What it measures | Start here |
|---|---|---|
| [Overview](overview/) | First text, streaming rates and reading while the user types | [Run totals](overview/runs.csv) · [Writing](overview/writing_rates.csv) · [Preload](overview/typing_pairs.csv) |
| [Prefix reuse](prefix-reuse/) | CPU tokenization, file boundaries and reusable input | [Tokenization](prefix-reuse/tokenization.csv) · [File endings](prefix-reuse/ending_summary.csv) |
| [Page copy](page-copy/) | How the copy plan affects a follow-up on a shared page | [Isolated copies](page-copy/copy_plan.csv) · [Paired requests](page-copy/within_pairs.csv) |
| [Attention](attention/) | Kernel timings, launch sizes, precision and prefill work | [Kernels](attention/kernels.csv) · [Prefill](attention/head_prefill.csv) |
| [Hardware](hardware/) | Memory, startup, energy and competing host activity | [Capacity](hardware/capacity.csv) · [Session energy](hardware/session_power.csv) |

## Switching files and conversations

| Folder | What it measures | Start here |
|---|---|---|
| [File rotation](file-rotation/) | Reuse when revisiting several edited files | [Three files](file-rotation/project_summary.csv) · [Checkpoint priority](file-rotation/during_summary.csv) |
| [File chats](file-chats/) | Reusing an answer or alternating two attached files | [Chat history](file-chats/chat_summary.csv) · [Two files](file-chats/two_files_summary.csv) |
| [Project switching](project-switching/) | Returning to two Python projects with different cache policies | [Final refresh](project-switching/laststep_summary.csv) · [Second file order](project-switching/final_rotated_summary.csv) |
| [Growing chats](growing-chats/) | Two conversations as their histories pass 70K tokens | [Fixed history](growing-chats/fixed_summary.csv) · [Later turns](growing-chats/return_summary.csv) |
| [Chat alignment](chat-alignment/) | Controlled prompt lengths near checkpoint boundaries | [Boundary tests](chat-alignment/alignment_summary.csv) · [Key offsets](chat-alignment/key_offsets.csv) |

## Python projects and edits

| Folder | What it measures | Start here |
|---|---|---|
| [Project layout](project-layout/) | File order and lists of function declarations | [Planned edits](project-layout/arrange_summary.csv) · [Parameter names](project-layout/declaration_summary.csv) |
| [Function edits](function-edits/) | Instructions, reply formats and exact code matches | [Graded edits](function-edits/practice.csv) · [Output formats](function-edits/output_summary.csv) |
| [Source drafts](source-drafts/) | Proposing unchanged code and falling back to a neural draft | [Terminal edits](source-drafts/terminal_edit_summary.csv) · [Complete sessions](source-drafts/edit_sessions.csv) |
| [Completions](completions/) | How a supplied function name or punctuation affects the answer | [Opening tokens](completions/opening_summary.csv) · [Line checks](completions/line_summary.csv) |

## Rebuild the tables

From the repository root, run `python3 -SB midrange/results.py --out /tmp/qwen-summary` to regenerate these folders separately. For example, the first table will be at `/tmp/qwen-summary/overview/main.csv`. Omitting `--out` writes into this directory. [Offline verification](../../README.md#reproduce-the-results) compares the relative path and bytes of every CSV with a fresh replay.

Older checkouts stored these CSVs directly in `midrange/`. The filenames are unchanged. To locate an old reference, run `find midrange/tables -name 'main.csv'` with the filename you need.
