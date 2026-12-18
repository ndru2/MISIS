from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class InterfaceTests(unittest.TestCase):
    def app(self):
        return AppTest.from_file(str(Path(__file__).with_name('app.py'))).run()

    def test_calculate_and_invalidate(self):
        app = self.app()
        self.assertFalse(app.exception)
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['hw4_result'].decisions), 5)
        self.assertEqual(len(app.selectbox), 1)  # Only the detail pair selector.
        app.number_input(key='count').set_value(2).run()
        self.assertNotIn('hw4_result', app.session_state)
        app.button[-1].click().run()
        self.assertEqual(len(app.session_state['hw4_result'].decisions[0]['neighbours']), 2)
        self.assertFalse(app.exception)

    def test_cold_start_details(self):
        app = self.app()
        app.button[1].click().run()
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        app.selectbox(key='detail_pair').set_value(5).run()
        self.assertTrue(app.session_state['hw4_result'].decisions[5]['new'])
        self.assertFalse(app.exception)

    def test_resize_and_zero_matrix(self):
        app = self.app()
        app.number_input(key='products').set_value(2).run()
        self.assertTrue(app.button[-1].disabled)
        app.button[2].click().run()
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state['hw4_result'].popular)

    def test_upload_requires_file(self):
        app = self.app()
        app.radio[0].set_value('Загрузить файл').run()
        app.button[-1].click().run()
        self.assertEqual(len(app.error), 1)
        self.assertFalse(app.exception)


if __name__ == '__main__':
    unittest.main()
