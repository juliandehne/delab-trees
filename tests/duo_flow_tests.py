import unittest

from delab_trees.delab_tree import DelabTree
from delab_trees.test_data_manager import get_social_media_trees, get_sample_flow_test_tree


class DuoFlowAlgorithmTestCase(unittest.TestCase):

    def setUp(self):
        self.manager = get_social_media_trees(n=10)

    def test_load_trees(self):
        # issue #12: n was overwritten with a random integer
        n_trees_loaded = len(self.manager.trees)
        assert n_trees_loaded == 10

    def test_tree_structures(self):
        for tree_id, tree in self.manager.trees.items():
            tree2: DelabTree = tree
            tree2.as_tree()

    def test_flow_computation(self):
        test_tree = self.manager.random()
        print("loading:flow")
        flows, longest = test_tree.get_conversation_flows()
        assert len(flows[longest]) > 0

    def test_simple_flow_computation(self):
        test_tree = self.manager.random()
        print("loading simple:flow")
        flows = test_tree.get_conversation_flows(as_list=True)
        assert len(flows) > 0

    def test_duo_flow_computation(self):
        test_tree = self.manager.random()
        flow_duo = test_tree.as_flow_duo()
        if flow_duo is not None:
            assert len(flow_duo.posts1) > 0 and len(flow_duo.posts2) > 0
            assert flow_duo.toxic_delta > 0

    def test_sample_flow_computation(self):
        forest = get_sample_flow_test_tree()
        tree: DelabTree = forest.trees[1]
        flows = tree.get_flow_candidates(5)
        assert len(flows) == 1
        candidate_flow = flows[0]
        assert len(candidate_flow) == 6


def _get_branching_tree(sentiment=True):
    """
    A tree with a common trunk 1-2-3 that branches into 4-5-6 (positive) and 7-8-9 (negative), so
    that as_flow_duo() finds one qualifying pair of flows (issue #5).
    """
    import pandas as pd
    from delab_trees import TreeManager
    d = {'tree_id': [1] * 9,
         'post_id': [1, 2, 3, 4, 5, 6, 7, 8, 9],
         'parent_id': [None, 1, 2, 3, 4, 5, 3, 7, 8],
         'author_id': ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
         'text': ["post"] * 9,
         'created_at': [pd.Timestamp('2017-01-01T01') + pd.Timedelta(hours=i) for i in range(9)]}
    if sentiment:
        d['sentiment_value'] = [0.0, 0.0, 0.0, 0.9, 0.8, None, -0.9, -0.8, -0.7]
    return TreeManager(pd.DataFrame(data=d)).single()


class DuoFlowSentimentTestCase(unittest.TestCase):

    def test_flow_duo_with_sentiment(self):
        flow_duo = _get_branching_tree().as_flow_duo(min_length_flows=6, min_post_branching=3, min_pre_branching=3)
        assert flow_duo is not None
        assert {flow_duo.name1, flow_duo.name2} == {"1.0_6.0", "1.0_9.0"}
        assert flow_duo.toxic_delta > 0

    def test_flow_duo_without_sentiment_column(self):
        tree = _get_branching_tree(sentiment=False)
        with self.assertRaises(ValueError):
            tree.as_flow_duo(min_length_flows=6, min_post_branching=3, min_pre_branching=3)
