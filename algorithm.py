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

    # napisalem losowe petle co zajmuja czas tylko, do usuniecia
    cuts = {
        "sepal_length": [("A", -2.1), ("B", 5.8), ("C", None)]
    }
    for idx, row in df.iterrows():
        for idx, row in df.iterrows():
            pass

    return out_df, cuts