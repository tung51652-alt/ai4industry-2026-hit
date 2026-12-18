"""Run with python -m unittest discover -s thi/app."""
import json
import unittest

from server import parse_item
from vision_ocr import to_text


class TestSlide(unittest.TestCase):
    def test_multiple_choice_uses_labels(self):
        item = {"heading": "CHỌN NHIỀU ĐÁP ÁN", "question": "Giao thức nào?",
                "options": {"A": "CAN", "C": "Đồng", "B": "Modbus", "D": "Quang"}}
        text = to_text(json.dumps({"questions": [item]}))
        parsed = parse_item({"text": text})
        self.assertEqual(parsed["question_type"], "multiple_choice")
        self.assertEqual(parsed["options"], item["options"])
        self.assertEqual(list(parsed["options"]), list("ABCD"))

    def test_true_false(self):
        item = {"question": "Một phát biểu.", "options": {"A": "Sai", "B": "Đúng"}}
        parsed = parse_item({"text": to_text(json.dumps({"questions": [item]}))})
        self.assertEqual(parsed["question_type"], "true_false")
        self.assertEqual(parsed["options"], item["options"])

    def test_reject_bad_image(self):
        for opts in ({"A":"1","B":"2"}, {"A":"1","B":"2","C":"3"}, {"A":"1","B":"2","C":"3","D":""}):
            with self.assertRaises(ValueError):
                to_text(json.dumps({"questions":[{"question":"Câu hỏi", "options":opts}]}))
        for raw in ('{"questions":[{},{}]}', '{"questions":[]}', '{}', 'text', None):
            with self.assertRaises(ValueError):
                to_text(raw)
