import csv
import math

import numpy as np
import openpyxl

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"


def calculate_airport_distance(lat1, lon1, lat2, lon2):
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    # Earth radius in kilometers
    R = 6371.0
    distance = R * c
    return distance


def get_airport_data() -> tuple[list[str], dict[str, dict[str, float]]]:
    """
    Parses and returns airport names and location data. Coordinates in degrees.
    """
    airport_data = {}
    with open(AIRPORTS_DATA_PATH, mode="r") as file:
        raw_airport_data = csv.DictReader(file)
        for i in raw_airport_data:
            if i["City"] not in airport_data:
                airport_data[i["City"]] = {
                    "Latitude": float(i["Latitude"]),
                    "Longitude": float(i["Longitude"]),
                }
    airport_cities_check = list(airport_data.keys())
    return airport_cities_check, airport_data


def _convert_degrees_to_radians_coordinates(lat_deg, lon_deg):
    return math.radians(lat_deg), math.radians(lon_deg)


def get_airline_data():
    airline_data = {}
    with open(AIRLINE_DATA_PATH, mode="r") as file:
        raw_airline_data = csv.DictReader(file)
        for i in raw_airline_data:
            airline_data[i["Airlines"]] = {
                "Speed": int(i["Speed"]),
                "f": float(i["f"]),
                "p": float(i["p"]),
            }
    return airline_data


def get_connections_data():
    connections_data = {}
    connections_cities_check = None
    raw_connections_data = openpyxl.load_workbook(CONNECTIONS_DATA_PATH)
    for sheet in raw_connections_data.worksheets:
        cities, curr_connections_data = _deduplicate_connections_sheet(sheet)

        # Checks if each sheet in Connections.xlsx has the same cities & same ordering
        if connections_cities_check is None:
            connections_cities_check = cities
        elif cities != connections_cities_check:
            raise ValueError(f"Sheet {sheet.title} has different/improper city data.")

        connections_data[sheet.title.replace("_connections", "")] = (
            curr_connections_data
        )
    return connections_cities_check, connections_data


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


def calculate_airline_costs(i, j):
    pass


def main():
    cities_check_aiport, airport_data = get_airport_data()
    airline_data = get_airline_data()
    connections_data = get_connections_data()
    origin_airport_city = "London"
    origin_coordinates_rd = _convert_degrees_to_radians_coordinates(
        airport_data[origin_airport_city]["Latitude"],
        airport_data[origin_airport_city]["Longitude"],
    )
    distances_from_origin = {}
    for i in airport_data:
        target_lat = math.radians(airport_data[i]["Latitude"])
        target_lon = math.radians(airport_data[i]["Longitude"])
        distances_from_origin[i] = calculate_airport_distance(
            origin_coordinates_rd[0], origin_coordinates_rd[1], target_lat, target_lon
        )
    print(distances_from_origin)


if __name__ == "__main__":
    main()
