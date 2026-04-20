import csv
from traceback import format_tb

import numpy as np
import openpyxl

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"


def get_airport_data(
    AIRPORTS_DATA_PATH=AIRPORTS_DATA_PATH,
) -> tuple[list[str], dict[str, dict[str, float]], np.ndarray]:
    """
    Parses and returns airport names and location data. Coordinates in radians.
    """
    airport_cities_check = []
    airport_coords_deg = []
    airport_data = {}
    with open(AIRPORTS_DATA_PATH, mode="r") as file:
        raw_airport_data = csv.DictReader(file)
        for i in raw_airport_data:
            _validate_airport_data(i)

            if i["City"] not in airport_cities_check:
                airport_cities_check.append(i["City"])
                airport_coords_deg.append([float(i["Latitude"]), float(i["Longitude"])])

    airport_coords_rad = np.radians(np.array(airport_coords_deg))

    for city, coord in zip(airport_cities_check, airport_coords_rad):
        airport_data[city] = {"Latitude": coord[0], "Longitude": coord[1]}

    return airport_cities_check, airport_data, airport_coords_rad


def _validate_airport_data(airport_data, AIRPORTS_DATA_PATH=AIRPORTS_DATA_PATH):
    """
    Checks that airport location data can be represented as floats.
    """
    try:
        float(airport_data["Latitude"])
        float(airport_data["Longitude"])
    except ValueError as e:
        raise ValueError(
            f"Airport '{airport_data['City']}' has erroneous data. Check '{AIRPORTS_DATA_PATH}'\n"
            + format_tb(e.__traceback__)[0]
            + e.args[0]
            + "\nEnd of error message."
        ) from None


def get_airline_data(
    AIRLINE_DATA_PATH=AIRLINE_DATA_PATH,
) -> tuple[list[str], dict[str, dict]]:
    airline_names = []
    airline_data = {}
    with open(AIRLINE_DATA_PATH, mode="r") as file:
        raw_airline_data = csv.DictReader(file)
        for i in raw_airline_data:
            _validate_airline_data(i)

            if i["Airlines"] not in airline_names:
                airline_names.append(i["Airlines"])

            airline_data[i["Airlines"]] = {
                "Speed": int(i["Speed"]),
                "f": float(i["f"]),
                "p": float(i["p"]),
            }
    return airline_names, airline_data


def _validate_airline_data(airline_data, AIRLINE_DATA_PATH=AIRLINE_DATA_PATH):
    try:
        int(airline_data["Speed"])
        float(airline_data["f"])
        float(airline_data["p"])
    except ValueError as e:
        raise ValueError(
            f"Airline '{airline_data['Airlines']}' has erroneous data. Check '{AIRLINE_DATA_PATH}'\n"
            + format_tb(e.__traceback__)[0]
            + e.args[0]
            + "\nEnd of error message."
        ) from None


def get_connections_data(
    CONNECTIONS_DATA_PATH=CONNECTIONS_DATA_PATH,
) -> tuple[list, list, dict[str, np.ndarray]]:
    airline_names = []
    connections_cities_check = []
    connections_data = {}

    raw_connections_data = _load_connections_workbook(CONNECTIONS_DATA_PATH)

    # Try/Finally block ensures file is closed, required when not using "with" statements
    try:
        for sheet in raw_connections_data.worksheets:
            _validate_connections_sheet(sheet)
            cities, curr_connections_data = _extract_connections_data(sheet)
            cities, curr_connections_data = _merge_duplicate_cities(
                cities, curr_connections_data
            )

            # Checks if each sheet in Connections.xlsx has the same cities & same ordering
            _validate_sheet_cities_consistency(
                sheet.title, cities, connections_cities_check
            )
            if not connections_cities_check:
                connections_cities_check = cities

            # Add new airline to list of airline names
            curr_airline = sheet.title.replace("_connections", "")
            if curr_airline not in airline_names:
                airline_names.append(curr_airline)

            # Assign newly extracted + validated connections data to corresponding airline
            connections_data[curr_airline] = curr_connections_data
    finally:
        raw_connections_data.close()

    return airline_names, connections_cities_check, connections_data


def _load_connections_workbook(filepath):
    """Loads workbook and returns, if it exists at filepath."""
    try:
        return openpyxl.load_workbook(filepath, read_only=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"ERROR: File {filepath} does not exist.")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {e}")


def _validate_connections_sheet(sheet):
    """
    Validates a single sheets structure, shape, and data. Raises ValueError on failure.

    Checks for the following:
    - City names are the same and in the same order across rows & columns.
    - Data shape is symmetric (i.e. n x n matrix)
    - Values are only either 0 or 1.
    """
    rows = list(sheet.iter_rows(values_only=True))

    # Extracts list of cities from sheet from top row (excluding empty top left cell)
    cities = list(rows[0][1:])
    # Extracts all data from sheet, excludes first row/column and returns everything else
    data = np.array([row[1:] for row in rows[1:]])

    # Ensures city names are symmetrical
    if cities != list(i[0] for i in rows[1:]):
        raise ValueError(
            f"ERROR: Sheet '{sheet.title}' has differing city names across rows & columns."
        )

    # Checks data matrix is symmetric, as specified in Mini Project document
    if data.shape[0] != len(cities) or data.shape[1] != len(cities):
        raise ValueError(
            f"Sheet {sheet.title} is not symmetric: {data.shape} size, but there are {len(cities)} cities."
        )

    # Ensures connections data only consists of 0s & 1s (i.e. boolean data)
    if not np.isin(data, [0, 1]).all():
        raise ValueError(f"Sheet {sheet.title} contains non-boolean data.")


def _extract_connections_data(sheet):
    rows = list(sheet.iter_rows(values_only=True))

    # Extracts list of cities from sheet from top row (excluding empty top left cell)
    cities = list(rows[0][1:])
    # Extracts all data from sheet, excludes first row/column and returns everything else
    data = np.array([row[1:] for row in rows[1:]])

    return cities, data


def _validate_sheet_cities_consistency(sheet_title, cities, connections_cities_check):
    """Checks that city names across sheets are consistent."""
    if connections_cities_check and cities != connections_cities_check:
        raise ValueError(
            f"ERROR: Sheet '{sheet_title}' in has different/improper city data."
        )


def _merge_duplicate_cities(cities, data):
    """
    Merges rows & columns for cities that appear more than once.

    Any cities that are seen multiple times in Connections data have
    their connections data merged, under the assumption that a passenger
    could trivially commute between airports in the same city to take
    advantage of the other airports' connections.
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


if __name__ == "__main__":
    exit()
