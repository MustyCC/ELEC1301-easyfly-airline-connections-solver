import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from city_selector import select_city
from data_parsing import get_airline_data, get_airport_data, get_connections_data

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"


def verify_city_data_consistency(cities_CHECK_airport, cities_CHECK_connections):
    if cities_CHECK_airport != cities_CHECK_connections:
        raise ValueError(
            "Airport data and Connections data are not aligned. Check that both data sources refer to the same cities."
        )


def calculate_distances_from_origin(
    origin_airport: str, airport_data: dict, airport_coordinates: np.ndarray
) -> tuple[np.ndarray | list, dict[str, np.float64 | float]]:
    distances_from_origin_array = _calculate_airport_distance(
        airport_data[origin_airport]["Latitude"],
        airport_data[origin_airport]["Longitude"],
        airport_coordinates,
    )
    distances_from_origin_dict = {}
    for city, distance in zip(list(airport_data.keys()), distances_from_origin_array):
        distances_from_origin_dict[city] = distance

    return distances_from_origin_array, distances_from_origin_dict


def _calculate_airport_distance(
    origin_lat: float, origin_lon: float, coords_rad: np.ndarray
) -> np.ndarray:
    # Haversine formula
    dlat = coords_rad[:, 0] - origin_lat
    dlon = coords_rad[:, 1] - origin_lon
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(origin_lat) * np.cos(coords_rad[:, 0]) * np.sin(dlon / 2) ** 2
    )
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    # Earth radius in kilometers
    R = 6371.0
    distances = R * c
    return distances


def calculate_flight_costs(
    distance: float, speed: int, fuel_f: float, price_f: float
) -> tuple[float, float, float]:
    """Calculates time of flight, fuel price and ticket price, given airline parameters.

    Args:
        distance:
    """

    flight_time = distance / speed
    fuel_price = distance * fuel_f
    ticket_price = distance * price_f

    return flight_time, fuel_price, ticket_price


def construct_time_of_flight_matrix(
    airlines: list[str],
    airline_data: dict[str, dict],
    cities: list[str],
    connections_data: dict,
    distances_from_origin: np.ndarray | list,
    origin: str,
) -> np.ndarray:
    time_of_flight_matrix = np.full((len(airlines), len(cities)), np.inf)

    for i, airline in enumerate(airlines):
        origin_airport_connection_data = connections_data[airline][cities.index(origin)]
        for j in range(len(origin_airport_connection_data)):
            if origin_airport_connection_data[j]:
                time_of_flight_matrix[i][j] = (
                    distances_from_origin[j] / airline_data[airline]["Speed"]
                )

    return time_of_flight_matrix


def calculate_airline_fuel_price(
    airlines: list[str],
    airline_data: dict[str, dict[str, int | float]],
    distances: dict[str, np.float64 | float],
    cities: list[str],
    optimal_indices: np.ndarray | list,
) -> dict[str, dict[str, np.float64 | float]]:
    """Calculates fuel and ticket prices for a set of optimal routes.

    Uses the given fuel/ticket price formulae to calculate fuel
    and ticket prices for a given set of routes. Routes will generally
    be the optimal route calculated for each airline.

    Args:
        airlines: A list of strings of all airlines considered valid
            from the dataset.
        airline_data: A dict of every airline from the provided data
            file, alongside its corresponding speed/fuel/price parameters.
        distances: Dict of distances to every cities' airport
            relative to the origin city.
        cities: List of every valid city from the dataset.
        optimal_indices: Array of indicies, assigning the optimal
            route to every airline, as calculated by the Hungarian
            Algorithm to minimise time-of-flight.

    Returns:
        A dict mapping airlines to their final fuel and ticket prices,
        after having minimised time-of-flight. Example:

        {'Golden Global': {'Fuel': 5.5, 'Price': 16.3},
         'Blue Wings': {'Fuel': 3, 'Price': 77.4},
         'Air Travels': {'Fuel': 8.1, 'Price': 12.2}}

        Fuel and Price values should be of type np.float64.
    """
    airline_costs = {}
    for i, airline in enumerate(airlines):
        airline_costs[airline] = {
            "Fuel": (
                distances[cities[optimal_indices[i]]] * airline_data[airline]["f"]
            ),
            "Price": (
                distances[cities[optimal_indices[i]]] * airline_data[airline]["p"]
            ),
        }
    return airline_costs


def compute_optimal_airline_costs(
    origin_city: str,
    cities: list[str],
    airport_data: dict[str, dict[str, float]],
    airport_coords: np.ndarray,
    airline_data: dict[str, dict[str, int | float]],
    valid_airlines: list[str],
    connections_data: dict[str, np.ndarray],
) -> dict[str, dict[str, np.float64 | float]]:
    """Computes optimal fuel and ticket costs for each airline from a given origin.

    Connects the full cost-optimisation pipeline for a single origin city:
    calculates distances to all destinations, constructs the time-of-flight
    cost matrix, applies the Hungarian Algorithm to assign each airline to
    its optimal destination, then evaluates the resulting fuel and ticket
    prices for each airline's destination.

    Args:
        origin_city: Name of the city being treated as the origin airport.
        cities: List of every valid city from the dataset.
        airport_data: Dict mapping each city to its latitude and longitude
            coordinates (in radians).
        airport_coords: Array of shape (num_cities, 2) containing
            latitude/longitude pairs in radians, index-aligned with `cities`.
        airline_data: Dict of every airline alongside its corresponding
            speed, fuel factor (f), and price factor (p).
        valid_airlines: List of airlines present in both the airline data
            and the connections data; only these are assigned routes.
        connections_data: Dict mapping each airline to its connections
            matrix, where a value of 1 indicates a route exists.

    Returns:
        A dict mapping each valid airline to its optimal fuel and ticket
        prices. Example:

        {'Golden Global': {'Fuel': 5.5, 'Price': 16.3},
         'Blue Wings': {'Fuel': 3, 'Price': 77.4},
         'Air Travels': {'Fuel': 8.1, 'Price': 12.2}}
    """
    distances_from_origin_array, distances_from_origin_dict = (
        calculate_distances_from_origin(origin_city, airport_data, airport_coords)
    )

    time_of_flight_matrix = construct_time_of_flight_matrix(
        valid_airlines,
        airline_data,
        cities,
        connections_data,
        distances_from_origin_array,
        origin_city,
    )

    # Hungarian Algorithm minimises total time-of-flight across all airline assignments
    row_indices, col_indices = linear_sum_assignment(time_of_flight_matrix)

    airline_costs = calculate_airline_fuel_price(
        valid_airlines,
        airline_data,
        distances_from_origin_dict,
        cities,
        col_indices,
    )

    return airline_costs


def plot_airline_costs(airline_costs, origin_city):
    airlines = list(airline_costs.keys())
    fuel = [airline_costs[a]["Fuel"] for a in airlines]
    prices = [airline_costs[a]["Price"] for a in airlines]

    x = np.arange(len(airlines))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(14, 6))

    ax1.bar(x - width / 2, prices, width, color="steelblue", label="Ticket Price")
    ax1.set_ylabel("Ticket Price")
    ax1.set_xlabel("Airlines")
    ax1.set_xticks(x)
    ax1.set_xticklabels(airlines, rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, fuel, width, color="coral", label="Fuel Consumption")
    ax2.set_ylabel("Fuel Consumption")

    fig.legend(loc="upper right", bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)
    fig.suptitle(f"Total Ticket Price and Fuel Consumption for Airport: {origin_city}")
    fig.tight_layout()
    plt.show()


def main():
    try:
        # Parsing airport, airline, and connections data
        cities_check_airport, airport_data, airport_coordinates_rad = get_airport_data()
        airlines_check_airlines, airline_data = get_airline_data()
        airlines_check_connections, cities_check_connections, connections_data = (
            get_connections_data()
        )
        # Verifying city data is consistent between airport and connections data
        verify_city_data_consistency(cities_check_airport, cities_check_connections)
    except ValueError as e:
        print(e)
        exit()
    except FileNotFoundError as e:
        print(e)
        exit()
    except Exception as e:
        print(e)
        exit()

    origin_airport_city = select_city(cities_check_connections)

    if origin_airport_city is None:
        print("No city selected.")
        exit()

    # Only constructing time-of-flight/cost matrices for airlines that have both Airline and Connections data
    valid_airlines = [
        a for a in airlines_check_airlines if a in airlines_check_connections
    ]

    airline_costs = compute_optimal_airline_costs(
        origin_airport_city,
        cities_check_connections,
        airport_data,
        airport_coordinates_rad,
        airline_data,
        valid_airlines,
        connections_data,
    )

    plot_airline_costs(airline_costs, origin_airport_city)


if __name__ == "__main__":
    main()
