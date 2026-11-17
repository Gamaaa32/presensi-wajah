import math

import numpy as np
import pytest

from app.face.matcher import (
    ConfirmationCounter,
    Gallery,
    UnknownRunTracker,
    cosine_distance,
    cosine_distances,
    decide,
)

X = np.array([1.0, 0.0])  # query vector used in most hand-computed cases
D_45 = 1 - 1 / math.sqrt(2)  # cosine distance between [1, 0] and [1, 1]


# ---- cosine distance --------------------------------------------------------------------------

def test_identical_vectors_have_zero_distance():
    assert cosine_distance([0.3, -0.4, 0.5], [0.3, -0.4, 0.5]) == pytest.approx(0.0, abs=1e-12)


def test_orthogonal_vectors_have_distance_one():
    assert cosine_distance([1, 0], [0, 1]) == 1.0


def test_opposite_vectors_have_distance_two():
    assert cosine_distance([1, 0], [-1, 0]) == pytest.approx(2.0)


def test_distance_ignores_vector_length():
    v = np.array([0.2, 0.7, -0.1])
    assert cosine_distance(v, 5 * v) == pytest.approx(0.0, abs=1e-12)


def test_distance_is_never_negative():
    v = np.random.default_rng(1).normal(size=512).astype(np.float32)
    assert cosine_distance(v, v) >= 0.0


def test_known_45_degree_distance():
    assert cosine_distance([1, 0], [1, 1]) == pytest.approx(D_45)


def test_many_vectors_version_matches_loop():
    rng = np.random.default_rng(0)
    x = rng.normal(size=16).astype(np.float32)
    matrix = rng.normal(size=(7, 16)).astype(np.float32)
    batch = cosine_distances(x, matrix)
    loop = [cosine_distance(x, row) for row in matrix]
    assert batch.shape == (7,)
    assert batch == pytest.approx(loop)


def test_zero_vector_raises():
    with pytest.raises(ValueError):
        cosine_distance([0, 0], [1, 0])
    with pytest.raises(ValueError):
        cosine_distance([1, 0], [0, 0])


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        cosine_distance([1, 0], [1, 0, 0])


# ---- gallery + decide: match / unknown / threshold --------------------------------------------

def _gallery_two_people():
    g = Gallery()
    g.add(1, [[1.0, 0.0], [0.9, 0.1]])  # person 1 points along x
    g.add(2, [[0.0, 1.0]])  # person 2 points along y
    return g


def test_match_returns_closest_person():
    g = _gallery_two_people()
    person_id, nearest = decide(g.distances(np.array([1.0, 0.05])), threshold=0.30)
    assert person_id == 1
    assert nearest < 0.01


def test_far_query_is_unknown_but_reports_nearest_distance():
    g = Gallery()
    g.add(1, [[1.0, 0.0]])
    g.add(2, [[0.0, 1.0]])
    person_id, nearest = decide(g.distances(np.array([-1.0, -1.0])), threshold=0.30)
    assert person_id is None
    assert nearest == pytest.approx(1 + 1 / math.sqrt(2))


def test_distance_exactly_equal_to_threshold_is_unknown():
    g = Gallery()
    g.add(1, [[0.0, 1.0]])  # orthogonal to X -> distance is exactly 1.0
    distances = g.distances(X)
    assert distances[1] == 1.0
    assert decide(distances, threshold=1.0) == (None, 1.0)


def test_distance_just_below_threshold_matches():
    assert decide({1: 0.2999999}, threshold=0.30) == (1, 0.2999999)
    assert decide({1: 0.30}, threshold=0.30) == (None, 0.30)
    assert decide({1: 0.3000001}, threshold=0.30) == (None, 0.3000001)


def test_decide_tie_goes_to_lowest_person_id():
    assert decide({7: 0.1, 3: 0.1, 5: 0.1}, threshold=0.30) == (3, 0.1)


def test_decide_empty_gallery():
    assert decide({}, threshold=0.30) == (None, None)
    assert Gallery().distances(X) == {}


# ---- strategies: min vs top3 ------------------------------------------------------------------

def _gallery_min_vs_top3():
    g = Gallery()
    # Person 1: one perfect embedding and three opposite ones -> min = 0, top3 = (0 + 2 + 2) / 3
    g.add(1, [[1, 0], [-1, 0], [-1, 0], [-1, 0]])
    # Person 2: three embeddings at 45 degrees -> min = top3 = D_45
    g.add(2, [[1, 1], [1, 1], [1, 1]])
    return g


def test_min_strategy_values_and_winner():
    distances = _gallery_min_vs_top3().distances(X, strategy="min")
    assert distances[1] == pytest.approx(0.0, abs=1e-12)
    assert distances[2] == pytest.approx(D_45)
    assert decide(distances, threshold=0.30)[0] == 1


def test_top3_strategy_values_and_winner():
    distances = _gallery_min_vs_top3().distances(X, strategy="top3")
    assert distances[1] == pytest.approx(4 / 3)
    assert distances[2] == pytest.approx(D_45)
    assert decide(distances, threshold=0.30)[0] == 2


def test_top3_with_fewer_than_three_embeddings_averages_what_exists():
    g = Gallery()
    g.add(1, [[1, 0], [0, 1]])  # distances 0 and 1
    assert g.distances(X, strategy="top3")[1] == pytest.approx(0.5)


def test_min_is_default_strategy():
    g = _gallery_min_vs_top3()
    assert g.distances(X) == g.distances(X, strategy="min")


def test_invalid_strategy_raises():
    with pytest.raises(ValueError):
        _gallery_two_people().distances(X, strategy="mean")


# ---- gallery management -----------------------------------------------------------------------

def test_gallery_add_appends_for_same_person():
    g = Gallery()
    g.add(1, [[1, 0]])
    g.add(1, [[0, 1]])
    assert len(g) == 1
    assert g.distances(X, "top3")[1] == pytest.approx(0.5)


def test_gallery_remove_and_empty_flags():
    g = _gallery_two_people()
    assert g.person_ids == [1, 2] and not g.is_empty and len(g) == 2
    g.remove(1)
    assert g.person_ids == [2]
    g.remove(2)
    g.remove(2)  # removing twice is harmless
    assert g.is_empty and g.dim is None


def test_gallery_rejects_wrong_dimensions():
    g = Gallery()
    g.add(1, [[1, 0]])
    with pytest.raises(ValueError):
        g.add(2, [[1, 0, 0]])
    with pytest.raises(ValueError):
        g.distances(np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        g.add(3, np.zeros((0, 2)))


def test_gallery_accepts_float32_engine_output():
    g = Gallery()
    g.add(1, [np.ones(512, dtype=np.float32)])
    assert g.distances(np.ones(512, dtype=np.float32))[1] == pytest.approx(0.0, abs=1e-6)
    assert g.dim == 512


# ---- ConfirmationCounter ----------------------------------------------------------------------

def test_counter_reaches_three_with_same_candidate():
    c = ConfirmationCounter(required=3)
    assert [c.update(1), c.update(1)] == [1, 2]
    assert not c.confirmed
    assert c.update(1) == 3
    assert c.confirmed


def test_counter_candidate_change_restarts_at_one():
    c = ConfirmationCounter()
    c.update(1)
    c.update(1)
    assert c.update(2) == 1
    assert c.candidate == 2 and not c.confirmed
    assert c.update(1) == 1  # back to the first person starts over too


def test_counter_resets_to_zero_on_unknown_or_no_face():
    # Both "unknown" and "no_face" are fed to the counter as None.
    c = ConfirmationCounter()
    c.update(1)
    c.update(1)
    assert c.update(None) == 0
    assert c.candidate is None
    assert c.update(1) == 1  # same person after a gap starts at 1, not 3


def test_counter_stays_at_required_when_person_keeps_standing_there():
    c = ConfirmationCounter(required=3)
    counts = [c.update(1) for _ in range(6)]
    assert counts == [1, 2, 3, 3, 3, 3]
    assert c.confirmed


def test_counter_works_with_person_id_zero():
    c = ConfirmationCounter()
    assert [c.update(0), c.update(0), c.update(0)] == [1, 2, 3]


def test_counter_required_one_confirms_immediately():
    c = ConfirmationCounter(required=1)
    assert c.update(5) == 1 and c.confirmed


def test_counter_reset_method():
    c = ConfirmationCounter()
    c.update(1)
    c.reset()
    assert c.count == 0 and c.candidate is None


@pytest.mark.parametrize("bad", [0, -1])
def test_counter_rejects_invalid_required(bad):
    with pytest.raises(ValueError):
        ConfirmationCounter(required=bad)


# ---- UnknownRunTracker ------------------------------------------------------------------------

def test_unknown_event_fires_on_third_frame_with_smallest_distance_of_run():
    t = UnknownRunTracker(required=3)
    assert t.update_unknown(0.50) is None
    assert t.update_unknown(0.42) is None
    assert t.update_unknown(0.47) == 0.42


def test_unknown_event_fires_only_once_per_run():
    t = UnknownRunTracker()
    results = [t.update_unknown(0.5) for _ in range(6)]
    assert results == [None, None, 0.5, None, None, None]


def test_unknown_run_broken_by_reset_needs_three_new_frames():
    t = UnknownRunTracker()
    for _ in range(3):
        t.update_unknown(0.5)
    t.reset()  # e.g. no_face or a member recognised
    assert t.update_unknown(0.6) is None
    assert t.update_unknown(0.6) is None
    assert t.update_unknown(0.6) == 0.6


def test_unknown_run_interrupted_before_three_never_fires():
    t = UnknownRunTracker()
    t.update_unknown(0.5)
    t.update_unknown(0.5)
    t.reset()
    assert t.update_unknown(0.5) is None
    assert t.update_unknown(0.5) is None


def test_unknown_second_event_does_not_inherit_previous_minimum():
    t = UnknownRunTracker()
    for d in (0.10, 0.50, 0.50):
        t.update_unknown(d)
    t.reset()
    assert [t.update_unknown(0.60), t.update_unknown(0.65), t.update_unknown(0.70)] == [None, None, 0.60]


def test_unknown_tracker_rejects_invalid_required():
    with pytest.raises(ValueError):
        UnknownRunTracker(required=0)


# ---- the two helpers together, as the endpoint will drive them --------------------------------

def test_frame_sequence_member_then_unknown_then_no_face():
    counter, tracker = ConfirmationCounter(), UnknownRunTracker()
    events = []

    def frame(kind, person=None, distance=None):
        if kind == "member":
            counter.update(person)
            tracker.reset()
        elif kind == "unknown":
            counter.update(None)
            events.append(tracker.update_unknown(distance))
        else:  # no_face
            counter.update(None)
            tracker.reset()

    for _ in range(3):
        frame("member", person=1)
    assert counter.confirmed
    for d in (0.4, 0.35, 0.5, 0.45):
        frame("unknown", distance=d)
    assert not counter.confirmed and counter.count == 0
    assert events == [None, None, 0.35, None]
    frame("no_face")
    for d in (0.6, 0.6, 0.6):
        frame("unknown", distance=d)
    assert events[-3:] == [None, None, 0.6]
