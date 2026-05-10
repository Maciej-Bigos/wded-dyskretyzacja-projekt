import numpy as np
import pandas as pd

def discretization(df):
    """
    algorithm.py:
    0. musi miec funkcję def discretization(df):
    1. ona dokonuje dyskretyzacji danych pod wzgledem najlepszego dopasowania do parametru decyzyjnego, majac jak najwiecej cięć, w jak najszybszym czasie
    2. jako argument dostaje pandasową ramkę danych - na pewno będzie ona miała przynajmniej jedną kolumnę ilościową (dowolne numeryczne pandasowe dtypes, najczesciej float32/64, ewentualnie int32/64) i dokładnie jedną kolumnę decyzyjną typu "str", która dzieli na klasy (tak jak "variety" w iris.csv). One napewno będą, nie trzeba tego sprawdzać. Jedyne co to trzeba będzie sobie sprawdzić która jest decyzyjna (typ inny niz number - df.select_dtypes(exclude="number").columns).
    3. ta funkcja musi zwrócić dla wszystkich możliwych poprawnych danych:
    3.1 zdyskretyzowaną ramkę danych (wszystkie kolumny ilościowe -> jakościowe (typu "str"), konkretne nazwy powstałych klas są dowolne), kolejność rzędów musi być taka jak w oryginale, nazwy kolumn muszą zostać jak w oryginale.
    3.2 słownik który opisuje jakie są cięcia:
    {
        # te "A" i "B" to jest to co faktycznie znajduje sie w rzędach mozna to nazwac byle jak
        "sepal_length": [("A", -2.1), ("B", 5.8), ("C", None)],  
        ...
    }
    każdy klucz, to nazwa kolumny
    każdy klucz ma mieć przypisana liste dwuelementowych krotek. Tych krotek ma być o jedną więcej niż cięć. Ostatnia jako wartość musi mieć None (umawiamy sie ze to jest zawsze do plus nieskonczonosci). Prawostronne domknięcia.
    czyli dla tego przykładu przedziały:
    "A": (-inf, -2.1>
    "B": (2.1, 5.8>
    "C": (5.8, +inf)

    czyli jak dla pierwszego rzędu w oryginale sepal_length był =5.1, a zwracamy słownik jak ten przykładowy, to w zwracanej ramce pierwszy rząd powinien mieć sepal_length=B, bo 5.1 zawiera się w (2.1, 5.8>.
    """

    out_df = df.copy()

    decision_col = df.select_dtypes(exclude="number").columns[0]
    feature_cols = df.select_dtypes(include="number").columns

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[decision_col].to_numpy()

    n = len(df)

    EXACT_LIMIT = 5000
    MAX_PAIRS_LARGE = 300_000
    MAX_CUTS_PER_COL_SMALL = 64
    MAX_CUTS_PER_COL_LARGE = 32

    if n <= EXACT_LIMIT:
        max_pairs = None
        max_cuts_per_col = MAX_CUTS_PER_COL_SMALL
    else:
        max_pairs = MAX_PAIRS_LARGE
        max_cuts_per_col = MAX_CUTS_PER_COL_LARGE

    def generate_label(idx):
        label = ""
        while idx >= 0:
            label = chr(65 + (idx % 26)) + label
            idx = (idx // 26) - 1
        return label

    if max_pairs is None:
        idx_i, idx_j = np.triu_indices(n, k=1)
        mask = y[idx_i] != y[idx_j]
        pairs_i = idx_i[mask]
        pairs_j = idx_j[mask]
    else:
        rng = np.random.default_rng(42)

        pairs_i_list = []
        pairs_j_list = []

        batch = max_pairs * 3

        while len(pairs_i_list) < max_pairs:
            i = rng.integers(0, n, size=batch)
            j = rng.integers(0, n, size=batch)

            mask = (i != j) & (y[i] != y[j])

            good_i = i[mask]
            good_j = j[mask]

            need = max_pairs - len(pairs_i_list)

            pairs_i_list.extend(good_i[:need])
            pairs_j_list.extend(good_j[:need])

        pairs_i = np.asarray(pairs_i_list, dtype=np.int32)
        pairs_j = np.asarray(pairs_j_list, dtype=np.int32)

    pair_count = len(pairs_i)

    if pair_count == 0:
        cuts_output = {}
        for col in feature_cols:
            out_df[col] = "A"
            cuts_output[col] = [("A", None)]
        return out_df, cuts_output

    cut_cols = []
    cut_vals = []

    for col_idx in range(X.shape[1]):
        vals = X[:, col_idx]

        order = np.argsort(vals)
        vals_sorted = vals[order]
        y_sorted = y[order]

        change_idx = np.where(y_sorted[:-1] != y_sorted[1:])[0]

        candidates = []

        for i in change_idx:
            if vals_sorted[i] != vals_sorted[i + 1]:
                candidates.append((vals_sorted[i] + vals_sorted[i + 1]) / 2.0)

        if len(candidates) == 0:
            continue

        candidates = np.unique(np.asarray(candidates, dtype=np.float64))

        if len(candidates) > max_cuts_per_col:
            candidates = np.percentile(
                candidates,
                np.linspace(0, 100, max_cuts_per_col)
            )
            candidates = np.unique(candidates)

        for c in candidates:
            cut_cols.append(col_idx)
            cut_vals.append(c)

    cut_cols = np.asarray(cut_cols, dtype=np.int32)
    cut_vals = np.asarray(cut_vals, dtype=np.float64)

    cut_count = len(cut_vals)

    if cut_count == 0:
        cuts_output = {}
        for col in feature_cols:
            out_df[col] = "A"
            cuts_output[col] = [("A", None)]
        return out_df, cuts_output

    sep_matrix = np.zeros((cut_count, pair_count), dtype=bool)

    for c in range(cut_count):
        col_idx = cut_cols[c]
        cut = cut_vals[c]

        vals = X[:, col_idx]

        left_i = vals[pairs_i] <= cut
        left_j = vals[pairs_j] <= cut

        sep_matrix[c] = left_i ^ left_j

    active_pairs = np.ones(pair_count, dtype=bool)
    active_cuts = np.ones(cut_count, dtype=bool)

    cut_score = sep_matrix.sum(axis=1).astype(np.int64)

    selected = []

    while np.any(active_pairs):
        scores = cut_score.copy()
        scores[~active_cuts] = -1

        best = int(np.argmax(scores))
        best_score = scores[best]

        if best_score <= 0:
            break

        selected.append(best)
        active_cuts[best] = False

        covered = sep_matrix[best] & active_pairs

        active_pairs[covered] = False

        if np.any(covered):
            cut_score -= sep_matrix[:, covered].sum(axis=1)

    final_selected = selected.copy()

    changed = True

    while changed:
        changed = False

        for cut in final_selected.copy():
            test = [c for c in final_selected if c != cut]

            if len(test) == 0:
                continue

            covered_by_others = np.any(sep_matrix[test], axis=0)

            if np.all(covered_by_others):
                final_selected.remove(cut)
                changed = True

    raw_cuts = {col: [] for col in feature_cols}

    for c in final_selected:
        col_idx = cut_cols[c]
        col_name = feature_cols[col_idx]
        raw_cuts[col_name].append(float(cut_vals[c]))

    for col in raw_cuts:
        raw_cuts[col] = sorted(set(raw_cuts[col]))

    cuts_output = {}

    for col_idx, col_name in enumerate(feature_cols):
        vals = X[:, col_idx]
        cuts = raw_cuts[col_name]

        if len(cuts) == 0:
            out_df[col_name] = "A"
            cuts_output[col_name] = [("A", None)]
            continue

        labels = [generate_label(i) for i in range(len(cuts) + 1)]

        interval_idx = np.digitize(vals, cuts, right=True)

        out_df[col_name] = np.asarray(labels, dtype=object)[interval_idx]

        desc = []

        for i, cut in enumerate(cuts):
            desc.append((labels[i], float(cut)))

        desc.append((labels[-1], None))

        cuts_output[col_name] = desc

    return out_df, cuts_output