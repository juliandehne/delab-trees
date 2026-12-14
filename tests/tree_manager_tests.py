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


class ImportTestCase(unittest.TestCase):

    def test_import_does_not_load_tensorflow(self):
        # TensorFlow is only needed for get_rb_vision() / get_pb_vision()
        import subprocess
        import sys
        code = "import sys, delab_trees; sys.exit('tensorflow' in sys.modules or 'keras' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code])
        assert result.returncode == 0

    def test_vision_without_tensorflow_names_the_extra(self):
        # tensorflow is an optional extra: without it, get_rb_vision() says how to install it
        import subprocess
        import sys
        code = ("import sys; sys.modules['tensorflow'] = None; sys.modules['keras'] = None\n"
                "from delab_trees.test_data_manager import get_test_manager\n"
                "try:\n"
                "    get_test_manager().get_rb_vision()\n"
                "except ImportError as e:\n"
                "    sys.exit(0 if 'delab_trees[vision]' in str(e) else 1)\n"
                "sys.exit(2)")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        assert result.returncode == 0, result.stderr.decode(errors="replace")[-2000:]
