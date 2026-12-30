"""Unseen Rust and TypeScript tasks. No generated code is executed."""

from measure import a, run

assert not a.output.exists()
specifications = [
    "In stable Rust implement fn partition_runs(xs: &[i32]) -> Vec<&[i32]> which returns contiguous nondecreasing runs borrowing the input. Return an empty vector for empty input. Add a concise unit test.",
    "Write a Rust function fn human_size(n: u64) -> String. Use binary units B, KiB, MiB, GiB and TiB. Keep bytes integral, format the other units with a single decimal place. Include tests for 0 and 1536.",
    "Write a Rust iterator adapter function unique_preserving_order accepting any IntoIterator of String. Return a Vec<String> of first occurrences in original order. Show a test with duplicates and empty strings.",
    "Implement a function mapValues<T, U> in TypeScript accepting a Record<string, T> plus a callback which maps each own enumerable value and its key to a U. Return a new Record<string, U>. Include one typed example.",
    "Write a TypeScript function parsePort(value: string): number that accepts only decimal digits denoting integers 1 through 65535 inclusive. Reject any other input by throwing RangeError. Include a short usage example.",
    "Implement a generic TypeScript function groupBy<T, K>(items: Iterable<T>, select: (item: T) => K): Map<K, T[]> preserving item order in each group. Show how to group three records by department.",
]
for prompt in specifications:
    run(0, 640, 1, natural=prompt + " Use only the standard library. Return code only.")
