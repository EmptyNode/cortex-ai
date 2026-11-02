import pytest
from cortex.batch import batched


def test_batched_splits_evenly_and_validates_size():
    assert [list(b) for b in batched([1, 2, 3, 4, 5], 2)] == [[1, 2], [3, 4], [5]]
    with pytest.raises(ValueError):
        list(batched([1], 0))
