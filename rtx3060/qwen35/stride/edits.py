"""Twelve small code edits with known exact text, never executed."""

# Each tuple has a case label, instruction, original snippet and a list of
# literal replacements used solely for the expected output.
CASES = [
    (
        "python",
        "Rename the local variable total to running_sum in both functions. Leave the dictionary key 'total' alone.",
        """def subtotal(items):
    total = 0
    for item in items:
        total += item['price'] * item['quantity']
    return total


def receipt(items):
    total = subtotal(items)
    return {'total': total, 'currency': 'GBP'}""",
        [
            ("    total ", "    running_sum "),
            ("    return total", "    return running_sum"),
            (": total,", ": running_sum,"),
        ],
    ),
    (
        "typescript",
        "Make currency optional with the ? syntax. When reading p.currency in the template, add a nullish fallback to 'GBP' with one space on each side of ??.",
        """type Price = {
  currency: string;
  amount: number;
};

function label(p: Price): string {
  const fixed = (p.amount / 100).toFixed(2);
  return `${p.currency} ${fixed}`;
}""",
        [("currency:", "currency?:"), ("p.currency", "p.currency ?? 'GBP'")],
    ),
    (
        "sql",
        "Exclude cancelled orders in both statements. Append AND cancelled = 0 to each WHERE line.",
        """SELECT customer_id, SUM(cents) AS gross
FROM orders
WHERE cents > 0
GROUP BY customer_id
ORDER BY gross DESC;

SELECT COUNT(*) AS small_orders
FROM orders
WHERE cents BETWEEN 1 AND 500;""",
        [
            ("WHERE cents > 0", "WHERE cents > 0 AND cancelled = 0"),
            ("500;", "500 AND cancelled = 0;"),
        ],
    ),
    (
        "toml",
        "Change only the worker pool to six threads and a timeout of 45. Leave the other section unchanged.",
        """[server]
host = "localhost"
port = 8080
threads = 2
timeout = 20

[workers]
threads = 2
timeout = 20
batch = 16
labels = ["build", "docs"]""",
        [
            (
                "[workers]\nthreads = 2\ntimeout = 20",
                "[workers]\nthreads = 6\ntimeout = 45",
            )
        ],
    ),
    (
        "go",
        "Change the function name to ContainsID and its parameter needle to want throughout. Leave ids unchanged.",
        """package shelf

func Contains(ids []string, needle string) bool {
    for _, id := range ids {
        if id == needle {
            return true
        }
    }
    return false
}""",
        [("Contains(", "ContainsID("), ("needle", "want")],
    ),
    (
        "css",
        "Change only the media query to use 54rem and the gap inside the media query to 1.5rem.",
        """.album {
  display: grid;
  gap: 1rem;
  grid-template-columns: 1fr;
}

@media (min-width: 48rem) {
  .album {
    gap: 1rem;
    grid-template-columns: 1fr 1fr;
  }
}""",
        [("48rem", "54rem"), ("    gap: 1rem;", "    gap: 1.5rem;")],
    ),
    (
        "rust",
        "Rename the struct Reading to Sample everywhere, including its constructor. Do not change the function names.",
        """pub struct Reading {
    pub hour: u8,
    pub celsius: i16,
}

pub fn reading(hour: u8, celsius: i16) -> Reading {
    Reading { hour, celsius }
}

pub fn is_frosty(r: &Reading) -> bool {
    r.celsius < 0
}""",
        [("Reading", "Sample")],
    ),
    (
        "yaml",
        "Add the scalar lint as the first item of the checks list. Use a dash and the same indentation as the other items. Change retries to 3.",
        """worker:
  label: books
  retries: 1
  checks:
    - format
    - test
    - docs
  keep:
    - reports
    - summaries""",
        [("  checks:\n", "  checks:\n    - lint\n"), ("retries: 1", "retries: 3")],
    ),
    (
        "javascript",
        "Replace the two calls to array.map with array.filter only inside keepOpen and keepLate. Leave all callback expressions intact.",
        """export function labels(array) {
  return array.map(row => row.label);
}

export function keepOpen(array) {
  return array.map(row => row.open);
}

export function keepLate(array) {
  return array.map(row => row.hour >= 18);
}""",
        [
            ("array.map(row => row.open)", "array.filter(row => row.open)"),
            ("array.map(row => row.hour", "array.filter(row => row.hour"),
        ],
    ),
    (
        "html",
        "Change the second list item from Tea to Oolong tea and its data-id from t1 to t2. Give the third item the class sold directly after its data-id, using double quotes.",
        """<section>
  <h2>Drinks</h2>
  <ul>
    <li data-id="c1">Coffee</li>
    <li data-id="t1">Tea</li>
    <li data-id="j1">Juice</li>
  </ul>
</section>""",
        [
            ('data-id="t1">Tea', 'data-id="t2">Oolong tea'),
            ('data-id="j1"', 'data-id="j1" class="sold"'),
        ],
    ),
    (
        "java",
        "Change the return type of square to long and cast only the first value in the multiplication using (long) followed by a single space.",
        """public final class Area {
    private Area() {}

    public static int square(int side) {
        if (side < 0) {
            throw new IllegalArgumentException("negative");
        }
        return side * side;
    }
}""",
        [("int square", "long square"), ("return side", "return (long) side")],
    ),
    (
        "python",
        "Sort newest first by adding the keyword argument reverse=True to the sorted call. Then change the default limit to 10.",
        """from operator import itemgetter


def recent(events, limit=5):
    ordered = sorted(events, key=itemgetter('timestamp'))
    return ordered[:limit]


def titles(events):
    return [event['name'] for event in recent(events)]""",
        [
            ("limit=5", "limit=10"),
            ("itemgetter('timestamp'))", "itemgetter('timestamp'), reverse=True)"),
        ],
    ),
]


def edits():
    for kind, instruction, before, changes in CASES:
        after = before
        for old, new in changes:
            if old not in after:
                raise ValueError(kind)
            after = after.replace(old, new)
        prompt = (
            instruction
            + " Return the complete edited snippet only. Preserve indentation, blank lines and all other text exactly. No commentary or Markdown fences.\n\n"
            + before
        )
        yield kind, prompt, after
