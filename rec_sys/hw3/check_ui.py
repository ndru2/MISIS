from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class InterfaceTests(unittest.TestCase):
    def test_calculate_change_threshold_and_reset(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
        self.assertFalse(app.exception)
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["hw3_result"].matrix.shape, (3, 4))
        app.radio[-1].set_value("Исходная").run()
        self.assertFalse(app.exception)
        app.number_input(key="threshold").set_value(5.).run()
        self.assertNotIn("hw3_result", app.session_state)
        app.button[-1].click().run()
        self.assertEqual(app.session_state["hw3_result"].matrix.shape, (1, 4))
        app.button[0].click().run()
        self.assertEqual(app.number_input(key="threshold").value, 4.)
        self.assertNotIn("hw3_result", app.session_state)
        self.assertFalse(app.exception)

    def test_create_zero_matrix_and_empty_result(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
        app.number_input(key="products").set_value(2).run()
        app.number_input(key="users").set_value(3).run()
        self.assertTrue(app.button[-1].disabled)
        app.button[1].click().run()
        self.assertFalse(app.button[-1].disabled)
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["hw3_result"].matrix.shape, (0, 0))

    def test_upload_requires_file(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
        app.radio[0].set_value("Загрузить файл").run()
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 1)


if __name__ == "__main__":
    unittest.main()
