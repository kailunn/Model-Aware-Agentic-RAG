from __future__ import annotations

import unittest

from streamlit.testing.v1 import AppTest


Q002 = "What is the name of the daughter of the Irish entertainer in the girl band Maxi, Dick and Twink?"
Q003 = "What movie was released at a later date, My Dog Tulip or Monsters vs. Aliens?"


def button_with_label(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


class DemoAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file("demo/app.py", default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def run_question(self, text: str) -> AppTest:
        self.app.text_area[0].set_value(text)
        button_with_label(self.app, "Run Question").click()
        self.app.run()
        self.assertFalse(self.app.exception)
        return self.app

    def test_results_are_submit_driven_and_unknown_questions_are_rejected(self) -> None:
        self.assertEqual(self.app.text_area[0].label, "Ask a Question")
        self.assertEqual(len(self.app.metric), 0)
        self.run_question("This is not one of the frozen HotpotQA Test questions.")
        self.assertTrue(any("150 previously evaluated" in warning.value for warning in self.app.warning))
        self.assertEqual(len(self.app.metric), 0)

    def test_question_002_routes_b_then_c(self) -> None:
        self.run_question(f"  {Q002}\n")
        self.assertTrue(any("B — Single-step Retrieval" in markdown.value for markdown in self.app.markdown))

        self.app.selectbox[1].select_index(1).run()
        button_with_label(self.app, "Run Question").click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("C — Iterative Multi-step Retrieval" in markdown.value for markdown in self.app.markdown))

    def test_question_003_routes_without_redistributing_cached_answer_text(self) -> None:
        self.app.selectbox[0].select_index(1).run()
        self.app.selectbox[1].select_index(1).run()
        self.run_question(Q003)
        self.assertTrue(any("A — No Retrieval" in markdown.value for markdown in self.app.markdown))
        self.assertTrue(any("answer text is not included" in info.value for info in self.app.info))
        metrics = {metric.label: metric.value for metric in self.app.metric}
        self.assertEqual(metrics["Answer F1"], "1.000")
        self.assertEqual(metrics["Retrieval calls"], "0")


if __name__ == "__main__":
    unittest.main()
