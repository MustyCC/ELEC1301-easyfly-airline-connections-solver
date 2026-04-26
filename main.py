import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from city_selector import select_city
from data_parsing import (
    get_airline_data,
    get_airport_data,
    get_connections_data,
    verify_city_data_consistency,
)


def check_user_city_selection_valid(
    origin_city_selected: str | None, cities: list[str]
) -> str:
    """Validates user input for origin city.

    User is prompted to input an origin city in select_city. If input is
    non-existent (i.e. user hit Ctrl-C in terminal), or the city name
    input does not exist in the dataset, an error is raised.s

    Args:
        origin_city_selected: Origin city name from user input.
        cities: Validated list of cities from dataset.
    Raises:
        ValueError: Raises if origin_city_selected is None, or does not
        exist in cities.
    """
    if origin_city_selected is None:
        raise ValueError("No city selected.")
    if origin_city_selected not in cities:
        raise ValueError("City does not exist in dataset. Invalid selection.")
    return origin_city_selected


def calculate_distances_from_origin(
    origin_airport: str,
    airport_data: dict,
    airport_coordinates: np.ndarray,
    return_dictionary: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.float64 | float]]:
    """Calculates distances from a given origin airport to every other city.

    Applies the Haversine formula to the full airport coordinates array
    to produce distances (in km) from the origin to every city,
    index-aligned with airport_data. Optionally also returns a city-keyed
    dict for easy reference by name.

    Args:
        origin_airport: Name of the city being treated as the origin airport.
        airport_data: Dict mapping each city to its latitude and longitude
            coordinates (in radians).
        airport_coordinates: Array of shape (num_cities, 2) containing
            latitude/longitude pairs in radians, index-aligned with
            airport_data.
        return_dictionary: If True, also returns a city-keyed dict
            alongside the array. Defaults to False.

    Returns:
        If return_dictionary is False (default):

        - distances_from_origin_array: Array of distances from the
            origin to every city, in kilometres, index-aligned with
            airport_data.

        If return_dictionary is True, a tuple
        (distances_from_origin_array, distances_from_origin_dict)
        containing the same distances, structured differently:

        - distances_from_origin_array: Array of distances from the
            origin to every city, in kilometres.
        - distances_from_origin_dict: Dict mapping each city to its
            distance from the origin, in kilometres.
    """
    distances_from_origin_array = _calculate_airport_distance(
        airport_data[origin_airport]["Latitude"],
        airport_data[origin_airport]["Longitude"],
        airport_coordinates,
    )

    if return_dictionary:
        distances_from_origin_dict = {}
        for city, distance in zip(
            list(airport_data.keys()), distances_from_origin_array
        ):
            distances_from_origin_dict[city] = distance
        return distances_from_origin_array, distances_from_origin_dict

    return distances_from_origin_array


def _calculate_airport_distance(
    origin_lat: float, origin_lon: float, coords_rad: np.ndarray
) -> np.ndarray:
    """Calculates distances between 2 sets of radian coordinates via the Haversine formula.

    Given some origin coordinates and an array of destination coordinates
    (all in radians), returns the distance in kilometres to each destination.
    Earth radius is taken as 6371.0 km.

    Args:
        origin_lat: Latitude of the origin airport, in radians.
        origin_lon: Longitude of the origin airport, in radians.
        coords_rad: Array of shape (num_cities, 2) containing
            latitude/longitude pairs in radians.

    Returns:
        Array of distances from the origin to every coordinate in
        coords_rad, in kilometres.
    """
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
    distance: np.ndarray,
    speed: int,
    fuel_f: float,
    price_f: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculates time of flight, fuel price and ticket price, given airline parameters.

    Applies the given formulae to calculate the following parameters
    for a given route and airline:
    - flight_time = distance / speed
    - fuel_price = distance * fuel_f,
    - ticket_price = distance * price_f.

    Args:
        distance: Distances of the routes, in kilometres, as a
            numpy array.
        speed: Airline's speed, in km/h. Assumed to be a non-zero integer.
        fuel_f: Airline's fuel factor (fuel cost per km).
        price_f: Airline's ticket price factor (ticket price per km).

    Returns:
        A tuple (flight_time, fuel_price, ticket_price):

        - flight_time: Duration of the flight, in hours.
        - fuel_price: Total fuel cost for the route.
        - ticket_price: Total ticket price for the route.
    """

    flight_time = distance / speed
    fuel_price = distance * fuel_f
    ticket_price = distance * price_f

    return flight_time, fuel_price, ticket_price


def construct_cost_matrices(
    airlines: list[str],
    airline_data: dict[str, dict],
    cities: list[str],
    connections: list[np.ndarray],
    distances_from_origin: np.ndarray,
    origin: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constructs time-of-flight, fuel-price and ticket-price matrices from the origin.

    For each airline, checks the airline's connections data to see which
    routes from the origin exist. For every existing route, computes
    flight time, fuel price and ticket price via calculate_flight_costs.
    Entries for non-existent routes are left as np.inf so that the
    Hungarian Algorithm will ignore those assignments.

    Args:
        airlines: List of valid airlines to include in the matrix,
            index-aligned with 'connections'.
        airline_data: Dict of every airline alongside its corresponding
            speed, fuel factor (f), and price factor (p).
        cities: List of every valid city from the dataset.
        connections: List of per-airline connections matrices, where a
            value of 1 indicates a route exists. Index-aligned with
            'airlines'.
        distances_from_origin: Distances from the origin to every city,
            index-aligned with cities.
        origin: Name of the city being treated as the origin airport.

    Returns:
        A tuple (time_of_flight_matrix, fuel_price_matrix, ticket_price_matrix),
        each of shape (len(airlines), len(cities)):

        - time_of_flight_matrix: Index [i][j] is the flight time for
            airline i to city j, in hours, or np.inf if no direct route
            exists from the origin.
        - fuel_price_matrix: Index [i][j] is the fuel price for
            airline i to city j, or np.inf if no direct route exists.
        - ticket_price_matrix: Index [i][j] is the ticket price for
            airline i to city j, or np.inf if no direct route exists.
    """
    time_of_flight_matrix = np.full((len(airlines), len(cities)), np.inf)
    fuel_price_matrix = np.full((len(airlines), len(cities)), np.inf)
    ticket_price_matrix = np.full((len(airlines), len(cities)), np.inf)

    origin_idx = cities.index(origin)
    for i, (airline, airline_connections) in enumerate(zip(airlines, connections)):
        params = airline_data[airline]
        flight_times, fuel_prices, ticket_prices = calculate_flight_costs(
            distances_from_origin, params["Speed"], params["f"], params["p"]
        )
        mask = airline_connections[origin_idx].astype(bool)
        time_of_flight_matrix[i, mask] = flight_times[mask]
        fuel_price_matrix[i, mask] = fuel_prices[mask]
        ticket_price_matrix[i, mask] = ticket_prices[mask]

    return time_of_flight_matrix, fuel_price_matrix, ticket_price_matrix


def compute_optimal_airline_costs(
    origin_city: str,
    cities: list[str],
    airport_data: dict[str, dict[str, float]],
    airport_coords: np.ndarray,
    airline_data: dict[str, dict[str, int | float]],
    valid_airlines: list[str],
    valid_connections: list[np.ndarray],
) -> dict[str, dict[str, np.float64 | float]]:
    """Computes optimal fuel and ticket costs for each airline from a given origin.

    Connects the full cost-optimisation pipeline for a single origin city:
    calculates distances to all destinations, constructs the time-of-flight,
    fuel-price and ticket-price cost matrices, applies the Hungarian
    Algorithm to assign each airline to its time-optimal destination,
    then reads off the fuel and ticket prices for those assignments.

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
        valid_connections: List of per-airline connections matrices
            corresponding to 'valid_airlines', index-aligned with it.

    Returns:
        A dict mapping each valid airline to its optimal fuel and ticket
        prices. Example:

        {'Golden Global': {'Fuel': 5.5, 'Price': 16.3},
         'Blue Wings': {'Fuel': 3, 'Price': 77.4},
         'Air Travels': {'Fuel': 8.1, 'Price': 12.2}}
    """
    distances_from_origin_array = calculate_distances_from_origin(
        origin_city, airport_data, airport_coords
    )
    # Validates type for returned data from calculate_distances_from_origin,
    # where, by default, RETURN_DICTIONARY is False.
    assert isinstance(distances_from_origin_array, np.ndarray)

    time_of_flight_matrix, fuel_price_matrix, ticket_price_matrix = (
        construct_cost_matrices(
            valid_airlines,
            airline_data,
            cities,
            valid_connections,
            distances_from_origin_array,
            origin_city,
        )
    )

    # Hungarian Algorithm minimises total time-of-flight across all airline assignments
    row_indices, col_indices = linear_sum_assignment(time_of_flight_matrix)

    airline_costs = {}
    for i, airline in enumerate(valid_airlines):
        airline_costs[airline] = {
            "Fuel": fuel_price_matrix[i, col_indices[i]],
            "Price": ticket_price_matrix[i, col_indices[i]],
        }

    return airline_costs


def plot_airline_costs(
    airline_costs: dict[str, dict[str, np.float64 | float]], origin_city: str
) -> None:
    """Plots total ticket price and fuel consumption per airline.

    Produces a bar chart with two y-axis': ticket price on the left
    axis, fuel consumption on the right. Used to visualise the output
    of compute_optimal_airline_costs for a given origin.

    Args:
        airline_costs: Dict mapping each airline to its optimal fuel
            and ticket prices, as returned by compute_optimal_airline_costs.
        origin_city: Name of the origin city, used in the chart title.
    """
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
        airport_cities_CHECK, airport_data, airport_coordinates_rad = get_airport_data()
        airlines_airlines_CHECK, airline_data = get_airline_data()
        connections_airlines_CHECK, connections_cities_CHECK, connections_data = (
            get_connections_data()
        )
        # Verifying city data is consistent between airport and connections data
        verify_city_data_consistency(airport_cities_CHECK, connections_cities_CHECK)
        # Creates canonical, simpler variable to reference for a list of valid cities
        cities = connections_cities_CHECK
    except ValueError as e:
        print(e)
        exit()
    except FileNotFoundError as e:
        print(e)
        exit()
    except Exception as e:
        print(e)
        exit()

    # Calls the questionary-based input module from city_selector.py
    # Validates user input
    try:
        user_input_city = select_city(cities)
        origin_airport_city = check_user_city_selection_valid(user_input_city, cities)
    except ValueError as e:
        print(e)
        exit()
    except Exception as e:
        print(e)
        exit()

    # Only constructing time-of-flight/cost matrices for airlines that have both Airline and Connections data.
    # valid_airlines & valid_connections are kept as parallel, index-aligned lists.
    valid_airlines = []
    valid_connections = []
    for airline in airlines_airlines_CHECK:
        if airline in connections_airlines_CHECK:
            valid_airlines.append(airline)
            valid_connections.append(
                connections_data[connections_airlines_CHECK.index(airline)]
            )

    # Returns fuel & ticket prices for every airline from an origin city,
    # after having minimised time-of-flight for all airlines from the origin
    # airport.
    airline_costs = compute_optimal_airline_costs(
        origin_airport_city,
        cities,
        airport_data,
        airport_coordinates_rad,
        airline_data,
        valid_airlines,
        valid_connections,
    )

    plot_airline_costs(airline_costs, origin_airport_city)


if __name__ == "__main__":
    main()
