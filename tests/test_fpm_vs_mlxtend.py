import random, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from fpm import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth as mfp, association_rules as mar
random.seed(0)
for trial in range(5):
    n_items = random.randint(8, 30)
    tx = [tuple(sorted(set(random.choices(range(n_items), weights=[1/(i+1) for i in range(n_items)], k=random.randint(1, 8))))) for _ in range(random.randint(200, 3000))]
    for ms in [0.01, 0.03, 0.1]:
        a = apriori(tx, ms); f = fpgrowth(tx, ms)
        te = TransactionEncoder(); df = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
        m = mfp(df, min_support=ms, use_colnames=True)
        ref = {frozenset(s): round(v*len(tx)) for s, v in zip(m.itemsets, m.support)}
        assert a == f == ref, (trial, ms, len(a), len(f), len(ref))
        r = association_rules(a, len(tx), 0.5)
        mr = mar(m, metric="confidence", min_threshold=0.5) if len(m) else []
        assert len(r) == len(mr), (len(r), len(mr))
print("all equal to mlxtend")
