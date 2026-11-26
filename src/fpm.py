"""Frequent pattern mining implemented from scratch: Apriori, FP-Growth and
association-rule generation.

Transactions are an iterable of tuples of hashable items (here: integer venue
codes). Both miners return a dict {frozenset(itemset): absolute support count},
so their outputs can be compared directly.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

import pandas as pd

Itemsets = Dict[FrozenSet, int]


def min_count_for(min_support: float, n_transactions: int) -> int:
    """Smallest absolute count that satisfies a relative minimum support."""
    return max(1, math.ceil(min_support * n_transactions - 1e-9))


# --------------------------------------------------------------------------
# Apriori (Agrawal & Srikant, 1994): level-wise candidate generation and test
# --------------------------------------------------------------------------
def _apriori_gen(prev_level: List[Tuple], k: int) -> List[Tuple]:
    """Join step + prune step.

    prev_level: sorted list of frequent (k-1)-itemsets, each a sorted tuple.
    Two itemsets are joined when they share their first k-2 items; a candidate
    is kept only if every (k-1)-subset is frequent (downward closure).
    """
    prev_set = set(prev_level)
    by_prefix: Dict[Tuple, List] = defaultdict(list)
    for itemset in prev_level:
        by_prefix[itemset[:-1]].append(itemset[-1])
    candidates = []
    for prefix, lasts in by_prefix.items():
        lasts.sort()
        for i in range(len(lasts)):
            for j in range(i + 1, len(lasts)):
                cand = prefix + (lasts[i], lasts[j])
                # prune: all (k-1)-subsets must be frequent
                if all(cand[:m] + cand[m + 1:] in prev_set for m in range(k - 2)):
                    candidates.append(cand)
    return candidates


def apriori(transactions: Sequence[Tuple], min_support: float,
            max_len: int | None = None) -> Itemsets:
    n = len(transactions)
    min_count = min_count_for(min_support, n)

    # Pass 1: count single items.
    c1 = Counter(item for t in transactions for item in t)
    l1 = {item: c for item, c in c1.items() if c >= min_count}
    result: Itemsets = {frozenset([i]): c for i, c in l1.items()}

    # Transaction reduction: keep only frequent items; a transaction with fewer
    # than k frequent items can never contain a k-candidate.
    tx = [tuple(sorted(i for i in t if i in l1)) for t in transactions]
    tx = [t for t in tx if len(t) >= 2]

    prev = sorted((i,) for i in l1)
    k = 2
    while prev and (max_len is None or k <= max_len):
        candidates = _apriori_gen(prev, k)
        if not candidates:
            break
        counts = dict.fromkeys(candidates, 0)
        n_cand = len(candidates)
        for t in tx:
            if len(t) < k:
                continue
            # Enumerate the transaction's k-subsets, or scan the candidates,
            # whichever is cheaper for this transaction.
            if math.comb(len(t), k) <= n_cand:
                for sub in combinations(t, k):
                    if sub in counts:
                        counts[sub] += 1
            else:
                ts = set(t)
                for cand in candidates:
                    if ts.issuperset(cand):
                        counts[cand] += 1
        level = {c: v for c, v in counts.items() if v >= min_count}
        result.update({frozenset(c): v for c, v in level.items()})
        prev = sorted(level)
        tx = [t for t in tx if len(t) > k]
        k += 1
    return result


# --------------------------------------------------------------------------
# FP-Growth (Han, Pei & Yin, 2000): FP-tree + recursive conditional trees
# --------------------------------------------------------------------------
class _Node:
    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item, parent):
        self.item = item
        self.count = 0
        self.parent = parent
        self.children = {}
        self.link = None  # next node carrying the same item


class _FPTree:
    def __init__(self):
        self.root = _Node(None, None)
        self.head: Dict = {}   # item -> first node in its node-link chain
        self.tail: Dict = {}   # item -> last node (O(1) append)
        self.support: Counter = Counter()

    def insert(self, items: Iterable, count: int) -> None:
        node = self.root
        for item in items:
            child = node.children.get(item)
            if child is None:
                child = _Node(item, node)
                node.children[item] = child
                if item in self.tail:
                    self.tail[item].link = child
                else:
                    self.head[item] = child
                self.tail[item] = child
            child.count += count
            self.support[item] += count
            node = child

    def single_path(self) -> List[Tuple] | None:
        """The (item, count) chain if the tree is one path, else None."""
        path, node = [], self.root
        while node.children:
            if len(node.children) > 1:
                return None
            node = next(iter(node.children.values()))
            path.append((node.item, node.count))
        return path


def _build_tree(weighted: Iterable[Tuple[Tuple, int]], min_count: int) -> _FPTree:
    weighted = list(weighted)
    freq = Counter()
    for items, cnt in weighted:
        for i in items:
            freq[i] += cnt
    freq = {i: c for i, c in freq.items() if c >= min_count}
    # order items by descending frequency (ties broken by item id) so that
    # shared prefixes are as long as possible
    rank = {i: r for r, i in enumerate(sorted(freq, key=lambda i: (-freq[i], i)))}
    tree = _FPTree()
    for items, cnt in weighted:
        kept = sorted((i for i in items if i in rank), key=rank.__getitem__)
        if kept:
            tree.insert(kept, cnt)
    return tree


def _mine(tree: _FPTree, min_count: int, suffix: Tuple, out: Itemsets,
          max_len: int | None) -> None:
    path = tree.single_path()
    if path is not None:
        # every combination of a single path is frequent; its support is the
        # count of its deepest (least frequent) node
        for r in range(1, len(path) + 1):
            if max_len is not None and len(suffix) + r > max_len:
                break
            for combo in combinations(path, r):
                out[frozenset(suffix + tuple(i for i, _ in combo))] = min(c for _, c in combo)
        return
    # process items from least to most frequent
    for item in sorted(tree.support, key=lambda i: (tree.support[i], i)):
        sup = tree.support[item]
        new_suffix = suffix + (item,)
        out[frozenset(new_suffix)] = sup
        if max_len is not None and len(new_suffix) >= max_len:
            continue
        # conditional pattern base: prefix paths of every node carrying `item`
        base = []
        node = tree.head[item]
        while node is not None:
            prefix, p = [], node.parent
            while p.item is not None:
                prefix.append(p.item)
                p = p.parent
            if prefix:
                base.append((tuple(reversed(prefix)), node.count))
            node = node.link
        if base:
            cond = _build_tree(base, min_count)
            if cond.support:
                _mine(cond, min_count, new_suffix, out, max_len)


def fpgrowth(transactions: Sequence[Tuple], min_support: float,
             max_len: int | None = None) -> Itemsets:
    n = len(transactions)
    min_count = min_count_for(min_support, n)
    tree = _build_tree(((t, 1) for t in transactions), min_count)
    out: Itemsets = {}
    _mine(tree, min_count, (), out, max_len)
    return out


# --------------------------------------------------------------------------
# Association rules
# --------------------------------------------------------------------------
def association_rules(itemsets: Itemsets, n_transactions: int,
                      min_confidence: float = 0.5) -> pd.DataFrame:
    """All rules A -> C with A ∪ C frequent and confidence >= min_confidence.

    support    = P(A ∪ C)
    confidence = P(C | A) = sup(A ∪ C) / sup(A)
    lift       = confidence / P(C)
    """
    rows = []
    for itemset, cnt in itemsets.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for r in range(1, len(items)):
            for ante in combinations(items, r):
                a = frozenset(ante)
                c = itemset - a
                conf = cnt / itemsets[a]
                if conf >= min_confidence:
                    sup_c = itemsets[c] / n_transactions
                    rows.append((tuple(sorted(a)), tuple(sorted(c)),
                                 cnt / n_transactions, conf, conf / sup_c,
                                 itemsets[a] / n_transactions, sup_c, cnt))
    return pd.DataFrame(rows, columns=["antecedents", "consequents", "support",
                                       "confidence", "lift", "antecedent_support",
                                       "consequent_support", "count"])


def itemsets_to_frame(itemsets: Itemsets, n_transactions: int,
                      names: Sequence[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame({
        "itemset": [tuple(sorted(s)) for s in itemsets],
        "count": list(itemsets.values()),
    })
    df["support"] = df["count"] / n_transactions
    df["length"] = df["itemset"].map(len)
    if names is not None:
        df["venues"] = df["itemset"].map(lambda t: ", ".join(names[i] for i in t))
    return df.sort_values(["support", "length"], ascending=[False, True],
                          ignore_index=True)
