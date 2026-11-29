import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from hybrid import rrf_fuse, tokenize


def test_rrf_fuse_ranked_first_in_both_wins():
    list1 = [42, 10, 20, 30]
    list2 = [42, 50, 60, 70]
    result = rrf_fuse([list1, list2], k=60)
    assert len(result) > 0
    assert result[0] == 42


def test_rrf_fuse_item_present_in_only_one_list_returned():
    list1 = [10, 11]
    list2 = [20, 99]
    result = rrf_fuse([list1, list2], k=60)
    assert 99 in result
    assert 11 in result
    assert set(result) == {10, 11, 20, 99}


def test_rrf_fuse_no_duplicates():
    list1 = [1, 2, 3, 4, 5]
    list2 = [3, 4, 1, 6, 7]
    result = rrf_fuse([list1, list2], k=60)
    assert len(result) == len(set(result))
    assert set(result) == {1, 2, 3, 4, 5, 6, 7}


def test_rrf_fuse_tie_breaking_by_lower_index():
    result = rrf_fuse([[10, 20], [20, 10]], k=60)
    assert result == [10, 20]

