import numpy as np

from phone_usage.rules import LEFT_WRIST, NOSE, Person, is_phone_in_use


def person(x=0.0, size=400.0, **points):
    keypoints = np.zeros((17, 3))
    for index, value in points.values():
        keypoints[index] = value
    return Person(np.array([x, 0, x + size / 2, size]), keypoints)


def phone(x, y):
    return (x - 10, y - 10, x + 10, y + 10)


def test_phone_near_wrist_is_in_use():
    assert is_phone_in_use(phone(110, 200), [person(w=(LEFT_WRIST, (100, 200, 0.9)))])


def test_phone_near_face_is_in_use():
    assert is_phone_in_use(phone(100, 60), [person(n=(NOSE, (100, 40, 0.9)))])


def test_phone_on_a_table_is_not_in_use():
    assert not is_phone_in_use(phone(900, 900), [person(w=(LEFT_WRIST, (100, 200, 0.9)))])


def test_every_person_is_checked_not_only_the_first():
    first = person(w=(LEFT_WRIST, (100, 200, 0.9)))
    second = person(x=800, w=(LEFT_WRIST, (900, 200, 0.9)))
    assert is_phone_in_use(phone(905, 200), [first, second])


def test_low_confidence_keypoints_are_ignored():
    assert not is_phone_in_use(phone(100, 200), [person(w=(LEFT_WRIST, (100, 200, 0.1)))])


def test_threshold_grows_with_the_person():
    near, far = phone(140, 200), [person(size=100, w=(LEFT_WRIST, (100, 200, 0.9)))]
    assert not is_phone_in_use(near, far)
    assert is_phone_in_use(near, [person(size=400, w=(LEFT_WRIST, (100, 200, 0.9)))])


def test_no_people():
    assert not is_phone_in_use(phone(0, 0), [])
