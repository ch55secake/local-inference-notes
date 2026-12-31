"""Check every sequence length and supported short-query size on CPU with torch."""

import json
from types import SimpleNamespace

import torch
from pages import recent


def main():
    torch.set_num_threads(1)
    page = 576
    maximum = 131072
    width = (maximum + page - 1) // page
    t = torch.randperm(
        width, generator=torch.Generator().manual_seed(38), dtype=torch.int32
    )
    for keep in (7,):
        for query in (1, 3, 4, 5, 7, 8, 9):
            checks = 0
            for start in range(query, maximum + 1, 1024):
                lengths = torch.arange(
                    start, min(start + 1024, maximum + 1), dtype=torch.int32
                )
                table = t.expand(len(lengths), -1)
                m = SimpleNamespace(
                    block_table=table,
                    seq_lens=lengths,
                    max_query_len=query,
                    max_seq_len=maximum,
                )
                new = recent(m, page, keep)
                assert new is not m
                assert m.max_seq_len == maximum and new.max_seq_len <= maximum
                assert torch.equal(new.block_table[:, 0], table[:, 0])
                assert (new.seq_lens <= new.max_seq_len).all()
                # Every query row must see its own correctly phased KV entry.
                for offset in range(query):
                    before = lengths - query + offset
                    after = new.seq_lens - query + offset
                    assert (after >= 0).all()
                    assert ((before - after) % page == 0).all()
                    assert torch.equal(
                        torch.gather(table, 1, (before[:, None] // page).long()),
                        torch.gather(
                            new.block_table, 1, (after[:, None] // page).long()
                        ),
                    )
                # Walk the clipped suffix backwards independently of the mapping formula.
                last = (lengths - 1) // page
                now = (new.seq_lens - 1) // page
                assert (now < new.block_table.shape[1]).all()
                assert (new.seq_lens <= lengths).all()
                assert (
                    (new.seq_lens == lengths)
                    | (new.seq_lens >= (keep + 1) * page + query)
                ).all()
                for j in range(new.block_table.shape[1]):
                    mask = now > j
                    assert torch.equal(
                        table[mask, last[mask] - j],
                        new.block_table[mask, now[mask] - j],
                    )
                checks += len(lengths)
            print(json.dumps({"recent": keep, "query": query, "checked": checks}))


if __name__ == "__main__":
    main()
