import pandas as pd
import numpy as np


def discretization(df):
    """
    Algorytm zachłannej dyskretyzacji zgodny ze specyfikacją.
    """
    out_df = df.copy()

    # 2. Znalezienie kolumny decyzyjnej (pierwsza nie-numeryczna)
    decision_col = df.select_dtypes(exclude="number").columns[0]
    decision = df[decision_col].values

    # Znalezienie kolumn ilościowych
    numeric_cols = df.select_dtypes(include="number").columns
    cuts_dict = {}

    def get_conflict(decs):
        """Liczba obiektów w nieczystych zbiorach."""
        if len(decs) == 0: return 0
        return len(decs) if len(np.unique(decs)) > 1 else 0

    def generate_label(idx):
        """Generuje etykiety A, B, C... AA, AB... dla bezpieczeństwa przy wielu cięciach."""
        label = ""
        while idx >= 0:
            label = chr(65 + (idx % 26)) + label
            idx = (idx // 26) - 1
        return label

    for col in numeric_cols:
        vals = df[col].values
        # Sortowanie do szukania kandydatów
        order = np.argsort(vals)
        v_sorted = vals[order]
        d_sorted = decision[order]

        # Kandydaci: środki między obiektami o różnych decyzjach
        change_idx = np.where(d_sorted[:-1] != d_sorted[1:])[0]
        candidates = []
        for i in change_idx:
            if v_sorted[i] != v_sorted[i + 1]:
                candidates.append((v_sorted[i] + v_sorted[i + 1]) / 2)
        candidates = np.unique(candidates)

        selected_cuts = []
        improved = True

        while improved:
            best_cut = None
            max_reduction = 0

            # Aktualne granice przedziałów
            boundaries = sorted([-np.inf] + selected_cuts + [np.inf])

            for c in candidates:
                if c in selected_cuts: continue

                # Znajdź segment, który ten kandydat by podzielił
                idx = np.searchsorted(boundaries, c) - 1
                left_b, right_b = boundaries[idx], boundaries[idx + 1]

                # Oblicz redukcję konfliktu tylko dla tego segmentu (wydajność!)
                mask = (v_sorted > left_b) & (v_sorted <= right_b)
                segment_decs = d_sorted[mask]

                old_conf = get_conflict(segment_decs)

                # Podział segmentu na pół przez cięcie 'c'
                l_mask = (v_sorted > left_b) & (v_sorted <= c)
                r_mask = (v_sorted > c) & (v_sorted <= right_b)

                new_conf = get_conflict(d_sorted[l_mask]) + get_conflict(d_sorted[r_mask])
                reduction = old_conf - new_conf

                if reduction > max_reduction:
                    max_reduction = reduction
                    best_cut = c

            if best_cut is not None and max_reduction > 0:
                selected_cuts.append(best_cut)
                selected_cuts.sort()
            else:
                improved = False

        # 3.2 Budowanie słownika cięć i etykietowanie
        selected_cuts.sort()
        n_cuts = len(selected_cuts)
        col_labels = [generate_label(i) for i in range(n_cuts + 1)]

        # Format: [("A", 2.1), ("B", 5.8), ("C", None)]
        cuts_list = []
        for i in range(n_cuts):
            cuts_list.append((col_labels[i], float(selected_cuts[i])))
        cuts_list.append((col_labels[-1], None))

        cuts_dict[col] = cuts_list

        # 3.1 Przypisanie etykiet do ramki (jako str)
        # np.searchsorted z side='left' dla progów [c1, c2] daje:
        # val <= c1 -> 0,  c1 < val <= c2 -> 1, val > c2 -> 2
        indices = np.searchsorted(selected_cuts, vals, side='left')
        out_df[col] = [col_labels[i] for i in indices]

    return out_df, cuts_dict