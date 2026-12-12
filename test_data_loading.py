import tempfile
import unittest
from pathlib import Path

import pandas as pd

import analyze_phl


class DataLoadingTest(unittest.TestCase):
    def test_combined_csv_filters_month_origin_and_cancellations(self):
        rows = [
            [2025, 1, 1, 3, 'AA', 'PHL', 'AUS', '0817', 1, 0],
            [2025, 1, 1, 3, 'AA', 'AUS', 'PHL', '0817', 0, 0],
            [2025, 1, 1, 3, 'AA', 'PHL', 'AUS', '0817', None, 1],
            [2025, 11, 1, 6, 'AA', 'PHL', 'AUS', '1200', 0, 0],
        ]
        cols = ['YEAR','MONTH','DAYOFMONTH','DAYOFWEEK','OPUNIQUECARRIER',
                'ORIGIN','DEST','CRSDEPTIME','DEPDEL15','CANCELLED']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'PHL_2025_raw_departures.csv'
            pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
            jan = analyze_phl.load([1], path)
            nov = analyze_phl.load([11], path)
        self.assertEqual(len(jan), 1)
        self.assertEqual(len(nov), 1)
        self.assertEqual(int(jan.Y.iloc[0]), 1)
        self.assertEqual(int(nov.Y.iloc[0]), 0)


if __name__ == '__main__':
    unittest.main()
