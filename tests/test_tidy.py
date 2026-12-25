from thundertalk.core.tidy import tidy


def test_a_removed_filler_leaves_one_mark():
    assert tidy("都要说清楚，啊。新航道") == "都要说清楚。新航道"
    assert tidy("说完了，呃。然后") == "说完了。然后"
    assert tidy("真的吗，嗯？是") == "真的吗？是"
    assert tidy("好。啊。对") == "好。对"
    assert tidy("你说呢？！我不信……算了。") == "你说呢？！我不信……算了。"
