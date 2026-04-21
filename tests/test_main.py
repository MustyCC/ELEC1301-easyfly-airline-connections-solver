import unittest

import numpy as np

from main import _calculate_airport_distance, calculate_flight_costs


class TestCalculateAirportDistance(unittest.TestCase):
    """Tests for the Haversine formula used in calculating distances between airports."""

    def test_no_distance_for_same_location(self):
        """Test for the same location returning 0 distance"""
        lat = 7.12355
        lon = -19.137942
        coords_rad = np.array([[lat, lon]])

        self.assertAlmostEqual(
            _calculate_airport_distance(lat, lon, coords_rad), 0, delta=2
        )

    def test_accurate_haversine_calculation(self):
        """Testing Haversine calculation against known distance"""
        leeds_lat, leeds_lon = np.radians(53.8008), np.radians(-1.5491)
        barcelona_coords_rad = np.radians(np.array([[41.3784, 2.174]]))

        correct_distance = 1408.74

        self.assertAlmostEqual(
            _calculate_airport_distance(leeds_lat, leeds_lon, barcelona_coords_rad)[0],
            correct_distance,
            delta=2,
        )


class TestCalculateFlightCosts(unittest.TestCase):
    """Tests for given formula to calculate flight parameters."""

    def test_flight_costs_calculated_correctly(self):
        """Test for accurate calculation of flight costs"""
        distance = np.array([5])
        speed = 2
        fuel_f = 1.5
        price_f = 2.5

        correct_flight_time = 2.5
        correct_fuel_price = 7.5
        correct_ticket_price = 12.5

        calc_flight_time, calc_fuel_price, calc_ticket_price = calculate_flight_costs(
            distance, speed, fuel_f, price_f
        )

        self.assertEqual(calc_flight_time, correct_flight_time)
        self.assertEqual(calc_fuel_price, correct_fuel_price)
        self.assertEqual(calc_ticket_price, correct_ticket_price)


if __name__ == "__main__":
    unittest.main(verbosity=2)
