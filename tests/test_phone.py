"""Run with: python -m unittest discover tests"""

import unittest

from phone import normalize_indian_mobile, read_back, spoken_to_digits


class SpokenToDigits(unittest.TestCase):
    def test_formats(self):
        cases = {
            "98765 43210": "9876543210",
            "+91 98765-43210": "919876543210",
            "nine eight seven six five four three two one zero": "9876543210",
            "double five triple nine": "55999",
            "ninety eight seventy six": "9876",
            "nau aath saat chhe paanch": "98765",
            "नौ आठ सात छह पाँच चार तीन दो एक शून्य": "9876543210",
            "९८७६५ ४३२१०": "9876543210",
            "मेरा नंबर है 98765 43210": "9876543210",
            "डबल नौ": "99",
            "my number is nine double eight 7 6": "98876",
        }
        for spoken, digits in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(spoken_to_digits(spoken), digits)


class IndianMobile(unittest.TestCase):
    def test_valid(self):
        for spoken in [
            "9876543210",
            "+91 98765 43210",
            "098765 43210",
            "nau aath saat chhe paanch chaar teen do ek shunya",
        ]:
            with self.subTest(spoken=spoken):
                self.assertEqual(normalize_indian_mobile(spoken), "9876543210")

    def test_invalid(self):
        for spoken in ["98765", "1234567890", "", "I don't know", "98765432101234"]:
            with self.subTest(spoken=spoken):
                self.assertIsNone(normalize_indian_mobile(spoken))


class ReadBack(unittest.TestCase):
    def test_english_and_hindi(self):
        self.assertEqual(read_back("9876543210"), "nine eight seven six five, four three two one zero")
        self.assertEqual(read_back("9876543210", "hi"), "नौ आठ सात छह पाँच, चार तीन दो एक शून्य")


if __name__ == "__main__":
    unittest.main()
