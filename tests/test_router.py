from router import train, route, load_data, DEPARTMENTS

def test_dataset():
    x, y = load_data()
    assert len(x) == len(y) == 40
    assert set(y) == set(DEPARTMENTS)

def test_empty():
    assert route(train(), " ")[0] == "manual_review"

def test_unknown():
    assert route(train(), "zqxv blorf")[0] == "manual_review"

def test_prediction():
    label, department, score = route(train(), "charged twice", threshold=0)
    assert label == "billing"
    assert department == "Finance"
    assert 0 <= score <= 1

def test_threshold():
    assert route(train(), "charged twice", threshold=1)[0] == "manual_review"
