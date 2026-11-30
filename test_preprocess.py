import csv
import tempfile
import unittest
from pathlib import Path

from preprocess import extract_headline, get_label, prepare_data


class PreprocessTests(unittest.TestCase):
    def test_course_example(self):
        url = (
            'https://www.nbcnews.com/politics/2024-elections/'
            'new-york-us-house-district-3-results'
        )
        self.assertEqual(
            extract_headline(url), 'new york us house district results'
        )

    def test_train_test_match(self):
        full = 'https://www.nbcnews.com/politics/2024-elections/new-york-us-house-district-3-results'
        hidden = '/new-york-us-house-district-results'
        self.assertEqual(extract_headline(full), extract_headline(hidden))

    def test_remove_every_word_with_digits(self):
        self.assertEqual(
            extract_headline('/2024-election-covid19-3-stories-on-abc12.html'),
            'election stories on',
        )

    def test_relative_test_input(self):
        self.assertEqual(
            extract_headline('/new-york-us-house-district-results'),
            'new york us house district results',
        )

    def test_source_labels(self):
        self.assertEqual(get_label('https://www.foxnews.com/us/story'), 0)
        self.assertEqual(get_label('https://www.nbcnews.com/us/story'), 1)
        self.assertIsNone(get_label('/story'))

    def test_test_rows_keep_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_file = Path(tmp) / 'test.csv'
            with open(csv_file, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['url'])
                writer.writerow(['/first-2-headline'])
                writer.writerow(['/second-2024-headline'])
                writer.writerow(['/'])
            X, y = prepare_data(csv_file)
            self.assertEqual(list(X), ['first headline', 'second headline', ''])
            self.assertEqual(y, [])


if __name__ == '__main__':
    unittest.main()
