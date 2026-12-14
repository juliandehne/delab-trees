import unittest

from delab_trees.test_data_manager import get_test_manager


class TreeManagerRemoveTestCase(unittest.TestCase):

    def test_remove_drops_tree_and_rows(self):
        # issue #11: remove() dropped the rows but left the tree in self.trees
        manager = get_test_manager()
        manager.remove(1)
        assert 1 not in manager.trees
        assert 1 not in set(manager.df["tree_id"])
        assert len(manager.trees) == 5

    def test_remove_invalid_keeps_valid_rows(self):
        # issue #11: remove_invalid() dropped every row of the dataframe
        manager = get_test_manager()
        manager.remove_invalid()
        assert 6 not in manager.trees  # tree 6 is not connected
        assert len(manager.trees) > 0
        assert set(manager.df["tree_id"]) == set(manager.trees.keys())
