import csv

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from scipy.optimize import linear_sum_assignment

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"


def calculate_distances_from_origin(
    origin_airport, airport_data, airport_coordinates
) -> tuple[np.ndarray, dict[str, np.float64]]:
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


def get_airport_data() -> tuple[list[str], dict[str, dict[str, float]], np.ndarray]:
    """
    Parses and returns airport names and location data. Coordinates in radians.
    """
    airport_cities_check = []
    airport_coords_deg = []
    airport_data = {}
    with open(AIRPORTS_DATA_PATH, mode="r") as file:
        raw_airport_data = csv.DictReader(file)
        for i in raw_airport_data:
            if i["City"] not in airport_cities_check:
                airport_cities_check.append(i["City"])
                airport_coords_deg.append([float(i["Latitude"]), float(i["Longitude"])])

    airport_coords_rad = np.radians(np.array(airport_coords_deg))

    for city, coord in zip(airport_cities_check, airport_coords_rad):
        airport_data[city] = {"Latitude": coord[0], "Longitude": coord[1]}

    return airport_cities_check, airport_data, airport_coords_rad


def get_airline_data():
    airline_names = []
    airline_data = {}
    with open(AIRLINE_DATA_PATH, mode="r") as file:
        raw_airline_data = csv.DictReader(file)
        for i in raw_airline_data:
            if i["Airlines"] not in airline_names:
                airline_names.append(i["Airlines"])

            airline_data[i["Airlines"]] = {
                "Speed": int(i["Speed"]),
                "f": float(i["f"]),
                "p": float(i["p"]),
            }
    return airline_names, airline_data


def get_connections_data() -> tuple[list, list, dict]:
    airline_names = []
    connections_cities_check = []
    connections_data = {}
    raw_connections_data = openpyxl.load_workbook(CONNECTIONS_DATA_PATH)
    for sheet in raw_connections_data.worksheets:
        curr_airline = sheet.title.replace("_connections", "")

        if curr_airline not in airline_names:
            airline_names.append(curr_airline)

        cities, curr_connections_data = _deduplicate_connections_sheet(sheet)

        # Checks if each sheet in Connections.xlsx has the same cities & same ordering
        if not connections_cities_check:
            connections_cities_check = cities
        elif cities != connections_cities_check:
            raise ValueError(f"Sheet {sheet.title} has different/improper city data.")

        connections_data[curr_airline] = curr_connections_data

    return airline_names, connections_cities_check, connections_data


def _deduplicate_connections_sheet(sheet):
    rows = sheet.max_row
    cols = sheet.max_column

    cities = [sheet.cell(1, c).value for c in range(2, cols + 1)]

    data = np.array(
        [
            [sheet.cell(r, c).value for c in range(2, cols + 1)]
            for r in range(2, rows + 1)
        ]
    )

    return _merge_duplicate_cities(cities, data)


def _merge_duplicate_cities(cities, data):
    """
    Merges rows & columns for cities that appear more than once.
    """
    unique_cities = {}
    duplicates = []
    # Generating a list of duplicate pairs to merge, using the first instance of a city as the canonical reference to merge into
    for idx, city in enumerate(cities):
        if city in unique_cities:
            duplicates.append((unique_cities[city], idx))
        else:
            unique_cities[city] = idx

    # Iterate through all duplicate pairs; merge and delete. Duplicates sorted so it begins merging & deleting from the bottom of data,
    # to not shift earlier indexes
    for first_inst_idx, dup_inst_idx in sorted(
        duplicates, key=lambda x: x[1], reverse=True
    ):
        data[first_inst_idx] = np.maximum(data[first_inst_idx], data[dup_inst_idx])
        data[:, first_inst_idx] = np.maximum(
            data[:, first_inst_idx], data[:, dup_inst_idx]
        )
        data = np.delete(data, dup_inst_idx, axis=0)
        data = np.delete(data, dup_inst_idx, axis=1)
        cities.pop(dup_inst_idx)

    return cities, data


def calculate_flight_costs(
    distance: float, speed: int, fuel_f: float, price_f: float
) -> tuple[float, float, float]:
    """
    Calculates time of flight, fuel price and ticket price, given airline parameters.
    """

    flight_time = distance / speed
    fuel_price = distance * fuel_f
    ticket_price = distance * price_f

    return flight_time, fuel_price, ticket_price


def construct_time_of_flight_matrix(
    airlines, airline_data, cities, connections_data, distances_from_origin, origin
):
    time_of_flight_matrix = np.full((len(airlines), len(cities)), np.inf)

    for i, airline in enumerate(airlines):
        origin_airport_connection_data = connections_data[airline][cities.index(origin)]
        for j in range(len(origin_airport_connection_data)):
            if origin_airport_connection_data[j]:
                time_of_flight_matrix[i][j] = (
                    distances_from_origin[j] / airline_data[airline]["Speed"]
                )

    return time_of_flight_matrix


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


def calculate_airline_costs(i, j):
    pass


def main():
    cities_check_airport, airport_data, airport_coordinates_rad = get_airport_data()
    airlines_check_airlines, airline_data = get_airline_data()
    airlines_check_connections, cities_check_connections, connections_data = (
        get_connections_data()
    )

    origin_airport_city = "Oslo"

    assert cities_check_airport == cities_check_connections, (
        "Airport data and Connections data are not aligned. Check that both data sources refer to the same cities."
    )
    # Only constructing time-of-flight/cost matrices for airlines that have both Airline and Connections data
    valid_airlines = [
        a for a in airlines_check_airlines if a in airlines_check_connections
    ]

    distances_from_origin_array, distances_from_origin_dict = (
        calculate_distances_from_origin(
            origin_airport_city, airport_data, airport_coordinates_rad
        )
    )

    time_of_flight_matrix = construct_time_of_flight_matrix(
        valid_airlines,
        airline_data,
        cities_check_connections,
        connections_data,
        distances_from_origin_array,
        origin_airport_city,
    )

    row_indices, col_indices = linear_sum_assignment(time_of_flight_matrix)

    airline_costs = {}
    for i, airline in enumerate(valid_airlines):
        print(airline, cities_check_connections[col_indices[i]])
        airline_costs[airline] = {
            "Fuel": (
                distances_from_origin_dict[cities_check_connections[col_indices[i]]]
                * airline_data[airline]["f"]
            ),
            "Price": (
                distances_from_origin_dict[cities_check_connections[col_indices[i]]]
                * airline_data[airline]["p"]
            ),
        }

    plot_airline_costs(airline_costs, origin_airport_city)


if __name__ == "__main__":
    main()
