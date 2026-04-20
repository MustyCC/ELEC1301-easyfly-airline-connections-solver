import csv
from traceback import format_tb

import numpy as np
import openpyxl
from openpyxl.worksheet.worksheet import Worksheet

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"


def get_airport_data(
    AIRPORTS_DATA_PATH=AIRPORTS_DATA_PATH,
) -> tuple[list[str], dict[str, dict[str, float]], np.ndarray]:
    """Loads airport location data from a CSV file.

    Reads each row, validates it, and converts the (latitude, longitude)
    pairs from degrees to radians for  use in the Haversine formula.
    Duplicate city entries are skipped so that only the first occurrence
    of each city is retained.

    Args:
        AIRPORTS_DATA_PATH: Path to the airports CSV file. The file must
            contain the headers 'City', 'Latitude', and 'Longitude'.

    Returns:
        A tuple '(cities, airport_data, airport_coords_rad)':

        - cities: List of unique city names, preserving the order of
          first appearance in the file.
        - airport_data: Dict mapping each city to a dict with keys
          'Latitude' and 'Longitude', both in radians. Example:

            {'London': {'Latitude': 0.899, 'Longitude': -0.002},
             'Paris':  {'Latitude': 0.852, 'Longitude':  0.041}}

        - airport_coords_rad: Array of shape (len(cities), 2) containing
          latitude/longitude pairs in radians, index-aligned with
          'cities'.

    Raises:
        ValueError: If a row contains non-numeric latitude or longitude.
        FileNotFoundError: If 'AIRPORTS_DATA_PATH' does not exist.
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


def _validate_airport_data(
    airport_data: dict[str, str], AIRPORTS_DATA_PATH=AIRPORTS_DATA_PATH
) -> None:
    """Verifies that an airport's coordinates can be represented as floats.

    Attempts to cast the 'Latitude' and 'Longitude' fields of a single
    parsed CSV row to 'float'. On failure, re-raises a 'ValueError'
    containing the city name, the offending file path, and the
    original error message so the cause can be traced back to the
    specific row in the source data.

    Args:
        airport_data: A parsed CSV row mapping column names to their
            raw string values. The keys 'City', 'Latitude', and
            'Longitude' are assigned by csv.DictReader(), which
            are required in order to be referenced here.
        AIRPORTS_DATA_PATH: Path to the source CSV file, included in
            the error message for easier troubleshooting.

    Raises:
        ValueError: If either 'Latitude' or 'Longitude' cannot be
            converted to 'float'.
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
) -> tuple[list[str], dict[str, dict[str, int | float]]]:
    """Loads airline parameter data from a CSV file.

    Reads each row, validates it, and parses the airline's speed, fuel
    factor, and price factor. Duplicate airline names are skipped in
    the returned list so that only the first occurrence is retained.

    Args:
        AIRLINE_DATA_PATH: Path to the airlines CSV file. The file must
            contain the headers 'Airlines', 'Speed', 'f', and 'p'.

    Returns:
        A tuple '(airline_names, airline_data)':

        - airline_names: List of unique airline names, preserving the
          order of first appearance in the file.
        - airline_data: Dict mapping each airline to a dict with keys
          'Speed' (int, km/h), 'f' (float, fuel cost per km), and
          'p' (float, ticket price per km). Example:

            {'Golden Global': {'Speed': 850, 'f': 0.9, 'p': 1.3},
             'Blue Wings':    {'Speed': 780, 'f': 1.1, 'p': 1.2}}

    Raises:
        ValueError: If a row contains a non-integer speed or a
            non-numeric fuel or price factor.
        FileNotFoundError: If 'AIRLINE_DATA_PATH' does not exist.
    """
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


def _validate_airline_data(
    airline_data: dict[str, str], AIRLINE_DATA_PATH=AIRLINE_DATA_PATH
) -> None:
    """Verifies that an airline's parameters have valid numeric types.

    Attempts to cast the 'Speed' field to 'int' and the fuel factor
    'f' and price factor 'p' to 'float'. On failure, re-raises a
    'ValueError' containing the airline name, the offending file
    path, and the original error message so the cause can be traced
    back to the specific row in the source dataset.

    Args:
        airline_data: A parsed CSV row mapping column names to their
            raw string values. Must contain the keys 'Airlines',
            'Speed', 'f', and 'p'.
        AIRLINE_DATA_PATH: Path to the source CSV file, included in
            the error message for easier troubleshooting.

    Raises:
        ValueError: If 'Speed' is not an integer or if 'f' or 'p'
            cannot be converted to 'float'.
    """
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
) -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    """Loads per-airline connection matrices from an Excel workbook.

    Opens the workbook in read-only mode and, for each sheet, validates
    its structure, extracts the city list and connections matrix, and
    merges any duplicate city entries. Every sheet is checked for
    consistency: the set and ordering of cities must match across all
    sheets so that we know the resulting matrices are referencing
    the same cities. The airline name is derived from the sheet title by
    stripping the '_connections' suffix.

    Args:
        CONNECTIONS_DATA_PATH: Path to the connections '.xlsx' file.
            Each sheet must contain a square matrix of 0s and 1s with
            city names as its first row and first column.

    Returns:
        A tuple '(airline_names, cities, connections_data)':

        - airline_names: List of unique airlines, in the order their
          sheets appear in the workbook.
        - cities: List of unique city names, shared by every sheet
          after duplicate merging.
        - connections_data: Dict mapping each airline to its
          connections matrix of shape (len(cities), len(cities)),
          where '1' indicates a route exists between the pair. Example:

            {'Golden Global': array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]),
             'Blue Wings':    array([[0, 0, 1], [0, 0, 1], [1, 1, 0]])}

    Raises:
        ValueError: If a sheet has mismatched row/column city names,
            is non-square, contains non-boolean values, or lists
            cities that differ from those of preceding sheets.
        FileNotFoundError: If 'CONNECTIONS_DATA_PATH' does not exist.
    """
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


def _load_connections_workbook(filepath) -> openpyxl.Workbook:
    """Loads the connections Excel file in read-only mode.

    Wraps 'openpyxl.load_workbook' so that a missing file raises a
    'FileNotFoundError' with a clearer message pointing at the
    source filepath, and any other load-time exception is re-raised as
    a generic 'Exception' with context.

    Args:
        filepath: Path to the connections '.xlsx' file to open.

    Returns:
        The loaded workbook, opened in read-only mode. This function
        does not handle closing the workbook.

    Raises:
        FileNotFoundError: If 'filepath' does not exist.
        Exception: If openpyxl fails to load the workbook for any
            other reason (e.g. the file is corrupted).
    """
    try:
        return openpyxl.load_workbook(filepath, read_only=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"ERROR: File {filepath} does not exist.")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {e}")


def _validate_connections_sheet(sheet: Worksheet) -> None:
    """Validates a single sheet's structure, shape, and data.

    Checks for the following:
    - City names are the same and in the same order across rows & columns.
    - Data shape is symmetric (i.e. n x n matrix).
    - Values are only either 0 or 1.

    Args:
        sheet: A worksheet from the connections workbook, whose top
            row and left column contain city names and whose remaining
            cells contain the connections matrix.

    Raises:
        ValueError: If any of the above checks fail.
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


def _extract_connections_data(sheet: Worksheet) -> tuple[list[str], np.ndarray]:
    """Extracts the city list and connections matrix from a sheet.

    Strips the header row and header column (which list the city
    names) from the worksheet and returns them separately from the
    remaining boolean data.

    Args:
        sheet: A validated worksheet from the connections workbook.
            The top-left cell is assumed empty, the first row and
            first column list the city names, and the remaining cells
            form the connections matrix.

    Returns:
        A tuple '(cities, data)':

        - cities: List of city names taken from the top row,
          index-aligned with the columns of 'data'.
        - data: Connections matrix of shape (len(cities), len(cities))
          with entries of '0' or '1'.
    """
    rows = list(sheet.iter_rows(values_only=True))

    # Extracts list of cities from sheet from top row (excluding empty top left cell)
    cities = [str(c) for c in rows[0][1:]]
    # Extracts all data from sheet, excludes first row/column and returns everything else
    data = np.array([row[1:] for row in rows[1:]])

    return cities, data


def _validate_sheet_cities_consistency(
    sheet_title: str, cities: list[str], connections_cities_check: list[str]
) -> None:
    """Checks that city names across sheets are consistent.

    Used while iterating through the sheets of the connections
    workbook to confirm that every airline's connection matrix is
    indexed by the same cities in the same order. On the first sheet
    'connections_cities_check' will be empty, so no comparison is
    made; all other sheets are validated against this reference list
    from the first sheet.

    Args:
        sheet_title: Name of the sheet currently being validated,
            included in the error message for easier troubleshooting.
        cities: List of city names extracted from the current sheet.
        connections_cities_check: Reference list of city names built
            up from the first sheet encountered. Empty before the
            first sheet has been processed.

    Raises:
        ValueError: If 'connections_cities_check' is non-empty and
            'cities' differs from it in content or ordering.
    """
    if connections_cities_check and cities != connections_cities_check:
        raise ValueError(
            f"ERROR: Sheet '{sheet_title}' in has different/improper city data."
        )


def _merge_duplicate_cities(
    cities: list[str], data: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """Merges rows and columns for cities that appear more than once.

    Any city that appears multiple times in the connections data has its
    rows and columns merged into the first occurrence, under the assumption
    that a passenger could trivially commute between airports in the same
    city to take advantage of the other airports' connections. Merging
    takes the element-wise maximum so that a connection existing on any
    duplicate is preserved. Subsequent duplicate rows and columns are then
    removed, keeping 'cities' and 'data' index-aligned.

    Args:
        cities: List of city names, index-aligned with the rows and
            columns of 'data'. May contain duplicates.
        data: Square connections matrix of shape (len(cities), len(cities))
            whose entries are 0 or 1, indicating whether a route exists
            between the corresponding pair of cities.

    Returns:
        A tuple '(cities, data)' with duplicates removed:

        - cities: List of unique city names, preserving the order of
          first appearance.
        - data: Square connections matrix of shape
          (len(cities), len(cities)) with duplicate rows and columns
          merged into their first occurrence via element-wise maximum.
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
