"""Search quality on a small labelled set. Run this file directly to see every miss.

With the default settings the right lesson is first for 25 of 28 queries and in
the first three for 26. Vectors alone reach 22 and 25. Rank fusion with a double
weight for full text, the first design, reached 18 for the first place.
"""

from __future__ import annotations

import unittest

from common import TempDirTestCase
from retrieval_cases import LESSONS, QUERIES, UNRELATED


class RetrievalTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.store = self.open_store()
        self.keys = {
            self.store.lesson_upsert(title=title, content=content, tags=tags)["id"]: key
            for key, (title, content, tags) in LESSONS.items()
        }

    def test_right_lesson_ranks_first(self) -> None:
        first = top3 = 0
        for query, expected in QUERIES.items():
            found = [self.keys[r["id"]] for r in self.store.lesson_search(query, limit=3)]
            first += found[:1] == [expected]
            top3 += expected in found
            if __name__ == "__main__" and found[:1] != [expected]:
                print(f"{query!r}: expected {expected}, found {found}")
        # A little below the measured values, to allow for other platforms.
        self.assertGreaterEqual(first, 24)
        self.assertGreaterEqual(top3, 25)

    def test_unrelated_queries_find_almost_nothing(self) -> None:
        self.assertLessEqual(sum(len(self.store.lesson_search(q)) for q in UNRELATED), 3)


if __name__ == "__main__":
    unittest.main()
