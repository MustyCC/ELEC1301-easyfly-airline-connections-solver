import unittest

import numpy as np

from data_parsing import (
    _merge_duplicate_cities,
    _validate_airline_data,
    _validate_connections_sheet,
)


class TestValidateAirlineData(unittest.TestCase):
    """Tests for _validate_airline_data, ensuring it catches all edge-cases."""

    def test_erroneous_data_raises_error(self):
        """Test for incorrect data types in Airline Data"""
        bad_airline_data = {
            "Airlines": "Blue Global",
            "Speed": "Slow",
            "f": "lots",
            "p": "3",
        }

        with self.assertRaises(ValueError):
            _validate_airline_data(bad_airline_data)

    def test_zero_speed_raises_error(self):
        """Test for airlines with 0 speed"""
        bad_airline_data = {
            "Airlines": "Golden Jets",
            "Speed": "0",
            "f": "3.5",
            "p": "19.2",
        }

        with self.assertRaises(ValueError):
            _validate_airline_data(bad_airline_data)

    def test_no_raise_on_valid_data(self):
        """Test that valid Airline data is accepted"""
        good_airline_data = {
            "Airlines": "Golden Jets",
            "Speed": "731",
            "f": "3.5",
            "p": "19.2",
        }

        _validate_airline_data(good_airline_data)


class TestMergeDuplicateCities(unittest.TestCase):
    """Tests for _merge_duplicate_cities"""

    def test_duplicate_data_is_merged(self):
        """Test that duplicate cities data is merged correctly"""
        cities = ["A", "B", "C", "B"]
        data = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [1, 1, 1, 1], [1, 0, 0, 0]])

        correct_cities = ["A", "B", "C"]
        correct_data = np.array([[0, 1, 0], [1, 0, 1], [1, 1, 1]])

        merged_cities, merged_data = _merge_duplicate_cities(cities, data)

        self.assertEqual(merged_cities, correct_cities)
        np.testing.assert_array_equal(merged_data, correct_data)


class TestValidateConnectionsSheet(unittest.TestCase):
    """Tests for _validate_connections_sheet, ensuring it catches all edge-cases."""

    def test_asymmetric_city_names_raises_value_error(self):
        """Test for asymmetric city names in Connections data"""
        test_sheet_title = "Test Airline 1"
        asymmetric_sheet_data = [
            ["", "City1", "City2", "City3"],
            ["City1", 0, 1, 1],
            ["City3", 0, 0, 1],
            ["City2", 1, 0, 0],
        ]
        with self.assertRaises(ValueError):
            _validate_connections_sheet(asymmetric_sheet_data, test_sheet_title)

    def test_asymmetric_data_shape_raises_value_error(self):
        """Test for asymmetric data in Connections data"""
        test_sheet_title = "Test Airline 2"
        asymmetric_shape_sheet_data = [
            ["", "City1", "City2", "City3"],
            ["City1", 0, 1],
            ["City2", 0, 0],
            ["City3", 1, 0],
        ]
        with self.assertRaises(ValueError):
            _validate_connections_sheet(asymmetric_shape_sheet_data, test_sheet_title)

    def test_non_boolean_data_raises_value_error(self):
        """Test for non-boolean data in Connections data"""
        test_sheet_title = "Test Airline 3"
        non_boolean_sheet_data = [
            ["", "City1", "City2", "City3"],
            ["City1", 0, 1, 5.5],
            ["City2", 0, 2, 1],
            ["City3", "1", 0, 0],
        ]
        with self.assertRaises(ValueError):
            _validate_connections_sheet(non_boolean_sheet_data, test_sheet_title)

    def test_valid_data_does_not_raise(self):
        """Test that valid Connections data is accepted"""
        test_sheet_title = "Test Airline 4"
        good_sheet_data = [
            ["", "City1", "City2", "City3"],
            ["City1", 0, 1, 1],
            ["City2", 0, 0, 1],
            ["City3", 1, 0, 0],
        ]
        _validate_connections_sheet(good_sheet_data, test_sheet_title)


if __name__ == "__main__":
    unittest.main(verbosity=2)
