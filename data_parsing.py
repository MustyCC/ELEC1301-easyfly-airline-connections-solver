"""Functions to handle parsing and validation of airport, airline, and connections datasets."""

import csv
from traceback import format_tb

import numpy as np
import openpyxl

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"


def verify_city_data_consistency(
    airport_cities_CHECK: list[str], connections_cities_CHECK: list[str]
) -> None:
    """Verifies that Airport and Connections data reference the same cities.

    Ensures the city lists extracted from both data sources are identical
    in content and ordering, so that later matrix construction can safely
    assume they are referencing the same cities across both data sources.

    Args:
        airport_cities_CHECK: List of cities extracted from Airport data.
        connections_cities_CHECK: List of cities extracted from Connections data.

    Raises:
        ValueError: If the two city lists differ in content or ordering.
    """
    if airport_cities_CHECK != connections_cities_CHECK:
        raise ValueError(
            "Airport data and Connections data are not aligned. Check that both data sources refer to the same cities."
        )


def get_airport_data(
    airports_data_path=AIRPORTS_DATA_PATH,
) -> tuple[list[str], dict[str, dict[str, float]], np.ndarray]:
    """Loads airport location data from a CSV file.

    Reads each row, validates it, and converts the (latitude, longitude)
    pairs from degrees to radians for  use in the Haversine formula.
    Duplicate city entries are skipped so that only the first occurrence
    of each city is retained.

    Args:
        airports_data_path: Path to the airports CSV file. The file must
            contain the headers 'City', 'Latitude', and 'Longitude'.

    Returns:
        A tuple '(cities, airport_data, airport_coords_rad)':

        - airport_cities_CHECK: List of unique city names extracted from
            the Airports dataset, preserving the order of first appearance
            in the file. Used to cross-check against city lists extracted
            from other data sources.
        - airport_data: Dict mapping each city to a dict with keys
            'Latitude' and 'Longitude', both in radians. Example:

            {'London': {'Latitude': 0.899, 'Longitude': -0.002},
             'Paris':  {'Latitude': 0.852, 'Longitude':  0.041}}

        - airport_coords_rad: Array of shape (len(airport_cities_CHECK), 2)
            containing latitude/longitude pairs in radians, index-aligned
            with 'airport_cities_CHECK'.

    Raises:
        ValueError: If a row contains non-numeric latitude or longitude.
        FileNotFoundError: If 'AIRPORTS_DATA_PATH' does not exist.
    """
    airport_cities_CHECK = []
    airport_coords_deg = []
    airport_data = {}
    with open(airports_data_path, mode="r") as file:
        raw_airport_data = csv.DictReader(file)
        for i in raw_airport_data:
            _validate_airport_data(i)

            if i["City"] not in airport_cities_CHECK:
                airport_cities_CHECK.append(i["City"])
                airport_coords_deg.append([float(i["Latitude"]), float(i["Longitude"])])

    airport_coords_rad = np.radians(np.array(airport_coords_deg))

    for city, coord in zip(airport_cities_CHECK, airport_coords_rad):
        airport_data[city] = {"Latitude": coord[0], "Longitude": coord[1]}

    return airport_cities_CHECK, airport_data, airport_coords_rad


def _validate_airport_data(
    airport_data: dict[str, str], airports_data_path=AIRPORTS_DATA_PATH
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
            f"Airport '{airport_data['City']}' has erroneous data. Check '{airports_data_path}'\n"
            + format_tb(e.__traceback__)[0]
            + e.args[0]
            + "\nEnd of error message."
        ) from None


def get_airline_data(
    airline_data_path=AIRLINE_DATA_PATH,
) -> tuple[list[str], dict[str, dict[str, int | float]]]:
    """Loads airline parameter data from a CSV file.

    Reads each row, validates it, and parses the airline's speed, fuel
    factor, and price factor. Duplicate airline names are skipped in
    the returned list so that only the first occurrence is retained.

    Args:
        airline_data_path: Path to the airlines CSV file. The file must
            contain the headers 'Airlines', 'Speed', 'f', and 'p'.

    Returns:
        A tuple '(airlines_airlines_CHECK, airline_data)':

        - airlines_airlines_CHECK: List of unique airline names
            extracted from the Airlines dataset, preserving the order
            of first appearance in the file. Used to cross-check
            against airline lists extracted from other data sources.
        - airline_data: Dict mapping each airline to a dict with keys
            'Speed' (int, km/h), 'f' (float, fuel cost per km), and
            'p' (float, ticket price per km). Example:

            {'Golden Global': {'Speed': 850, 'f': 0.9, 'p': 1.3},
             'Blue Wings':    {'Speed': 780, 'f': 1.1, 'p': 1.2}}

    Raises:
        ValueError: If a row contains a non-integer speed or a
            non-numeric fuel or price factor.
        FileNotFoundError: If 'airline_data_path' does not exist.
    """
    airlines_airlines_CHECK = []
    airline_data = {}
    with open(airline_data_path, mode="r") as file:
        raw_airline_data = csv.DictReader(file)
        for i in raw_airline_data:
            _validate_airline_data(i)

            if i["Airlines"] not in airlines_airlines_CHECK:
                airlines_airlines_CHECK.append(i["Airlines"])

            airline_data[i["Airlines"]] = {
                "Speed": int(i["Speed"]),
                "f": float(i["f"]),
                "p": float(i["p"]),
            }
    return airlines_airlines_CHECK, airline_data


def _validate_airline_data(
    airline_data: dict[str, str], airline_data_path=AIRLINE_DATA_PATH
) -> None:
    """Verifies that an airline's parameters have valid numeric types.

    Attempts to cast the 'Speed' field to 'int' and the fuel factor
    'f' and price factor 'p' to 'float'. On failure, re-raises a
    'ValueError' containing the airline name, the offending file
    path, and the original error message so the cause can be traced
    back to the specific row in the source dataset.
    Also attempts to divide an integer by the value in the 'Speed'
    field. If 'Speed' is 0, it re-raises the 'ZeroDivisionError' as
    a 'ValueError', alongside the original error message. This is to
    ensure all airlines have non-zero speeds.

    Args:
        airline_data: A parsed CSV row mapping column names to their
            raw string values. Must contain the keys 'Airlines',
            'Speed', 'f', and 'p'.
        airline_data_path: Path to the source CSV file, included in
            the error message for easier troubleshooting.

    Raises:
        ValueError: If 'Speed' is not an integer or if 'f' or 'p'
            cannot be converted to 'float', or if 'Speed' = 0.
    """
    try:
        int(airline_data["Speed"])
        float(airline_data["f"])
        float(airline_data["p"])
        _ = 1 / int(airline_data["Speed"])
    except ValueError as e:
        raise ValueError(
            f"Airline '{airline_data['Airlines']}' has erroneous data. Check '{airline_data_path}'\n"
            + format_tb(e.__traceback__)[0]
            + e.args[0]
            + "\nEnd of error message."
        ) from None
    except ZeroDivisionError as e:
        raise ValueError(
            f"Airline '{airline_data['Airlines']}' has a speed of 0. Check '{airline_data_path}'\n"
            + format_tb(e.__traceback__)[0]
            + e.args[0]
            + "\nEnd of error message."
        )


def get_connections_data(
    connections_data_path=CONNECTIONS_DATA_PATH,
) -> tuple[list[str], list[str], list[np.ndarray]]:
    """Loads per-airline connection matrices from an Excel workbook.

    Opens the workbook in read-only mode and, for each sheet, validates
    its structure, extracts the city list and connections matrix, and
    merges any duplicate city entries. Every sheet is checked for
    consistency: the set and ordering of cities must match across all
    sheets so that we know the resulting matrices are referencing
    the same cities. The airline name is derived from the sheet title by
    stripping the '_connections' suffix.

    Args:
        connections_data_path: Path to the connections '.xlsx' file.
            Each sheet must contain a square matrix of 0s and 1s with
            city names as its first row and first column.

    Returns:
        A tuple '(connections_airlines_CHECK, connections_cities_CHECK, connections_data)':

        - connections_airlines_CHECK: List of unique airlines extracted
            from the Connections dataset, in the order their sheets
            appear in the workbook. Used to cross-check against airline
            lists extracted from other data sources.
        - connections_cities_CHECK: List of unique city names extracted
            from the Connections dataset, shared by every sheet after
            duplicate merging. Used to cross-check against city lists
            extracted from other data sources.
        - connections_data: List of per-airline connections matrices,
            each of shape
            (len(connections_cities_CHECK), len(connections_cities_CHECK)),
            where '1' indicates a route exists between the pair.
            Index-aligned with 'connections_airlines_CHECK'. Example:

            [array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]),  # Golden Global
             array([[0, 0, 1], [0, 0, 1], [1, 1, 0]])]  # Blue Wings

    Raises:
        ValueError: If a sheet has mismatched row/column city names,
            is non-square, contains non-boolean values, or lists
            cities that differ from those of preceding sheets.
        FileNotFoundError: If 'connections_data_path' does not exist.
    """
    connections_airlines_CHECK = []
    connections_cities_CHECK = []
    connections_data = []

    raw_connections_data = _load_connections_workbook(CONNECTIONS_DATA_PATH)

    # Try/Finally block ensures file is closed, required when not using "with" statements
    try:
        for sheet in raw_connections_data.worksheets:
            sheet_data = list(sheet.iter_rows(values_only=True))

            _validate_connections_sheet(sheet_data, sheet.title)
            cities, curr_connections_data = _extract_connections_data(sheet_data)
            cities, curr_connections_data = _merge_duplicate_cities(
                cities, curr_connections_data
            )

            # Checks if each sheet in Connections.xlsx has the same cities & same ordering
            _validate_sheet_cities_consistency(
                sheet.title, cities, connections_cities_CHECK
            )
            if not connections_cities_CHECK:
                connections_cities_CHECK = cities

            # Add new airline & its connections matrix to their parallel lists
            curr_airline = sheet.title.replace("_connections", "")
            if curr_airline not in connections_airlines_CHECK:
                connections_airlines_CHECK.append(curr_airline)
                connections_data.append(curr_connections_data)
    finally:
        raw_connections_data.close()

    return connections_airlines_CHECK, connections_cities_CHECK, connections_data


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


def _validate_connections_sheet(sheet_data: list[tuple], sheet_title: str) -> None:
    """Validates a single sheet's structure, shape, and data.

    Checks for the following:
    - City names are the same and in the same order across rows & columns.
    - Data shape is symmetric (i.e. n x n matrix).
    - Values are only either 0 or 1.

    Args:
        sheet_data: Parsed rows of the worksheet, as returned by
            'list(sheet.iter_rows(values_only=True))'. The top-left
            cell is assumed empty, the first row and first column
            list the city names, and the remaining cells form the
            connections matrix.
        sheet_title: Name of the sheet being validated, included in
            the error message for easier troubleshooting.

    Raises:
        ValueError: If any of the above checks fail.
    """

    # Extracts list of cities from sheet from top row (excluding empty top left cell)
    cities = list(sheet_data[0][1:])
    # Extracts all data from sheet, excludes first row/column and returns everything else
    data = np.array([row[1:] for row in sheet_data[1:]])

    # Ensures city names are symmetrical
    if cities != list(i[0] for i in sheet_data[1:]):
        raise ValueError(
            f"ERROR: Sheet '{sheet_title}' has differing city names across rows & columns."
        )

    # Checks shape of data matrix is symmetric, as specified in Mini Project document
    if data.shape[0] != len(cities) or data.shape[1] != len(cities):
        raise ValueError(
            f"Sheet {sheet_title} is not symmetric: {data.shape} size, but there are {len(cities)} cities."
        )

    # Ensures connections data only consists of 0s & 1s (i.e. boolean data)
    if not np.isin(data, [0, 1]).all():
        raise ValueError(f"Sheet {sheet_title} contains non-boolean data.")


def _extract_connections_data(sheet_data: list[tuple]) -> tuple[list[str], np.ndarray]:
    """Extracts the city list and connections matrix from a sheet.

    Strips the header row and header column (which list the city
    names) from the worksheet and returns them separately from the
    remaining boolean data.

    Args:
        sheet_data: Parsed rows of a validated worksheet, as returned
            by 'list(sheet.iter_rows(values_only=True))'. The top-left
            cell is assumed empty, the first row and first column
            list the city names, and the remaining cells form the
            connections matrix.

    Returns:
        A tuple '(cities, data)':

        - cities: List of city names taken from the top row,
            index-aligned with the columns of 'data'.
        - data: Connections matrix of shape (len(cities), len(cities))
            with entries of '0' or '1'.
    """

    # Extracts list of cities from sheet from top row (excluding empty top left cell)
    cities = [str(c) for c in sheet_data[0][1:]]
    # Extracts all data from sheet, excludes first row/column and returns everything else
    data = np.array([row[1:] for row in sheet_data[1:]])

    return cities, data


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


def _validate_sheet_cities_consistency(
    sheet_title: str, cities: list[str], connections_cities_CHECK: list[str]
) -> None:
    """Checks that city names across sheets are consistent.

    Used while iterating through the sheets of the connections
    workbook to confirm that every airline's connection matrix is
    indexed by the same cities in the same order. On the first sheet
    'connections_cities_CHECK' will be empty, so no comparison is
    made; all other sheets are validated against this reference list
    from the first sheet.

    Args:
        sheet_title: Name of the sheet currently being validated,
            included in the error message for easier troubleshooting.
        cities: List of city names extracted from the current sheet.
        connections_cities_CHECK: Reference list of city names built
            up from the first sheet encountered. Empty before the
            first sheet has been processed.

    Raises:
        ValueError: If 'connections_cities_CHECK' is non-empty and
            'cities' differs from it in content or ordering.
    """
    if connections_cities_CHECK and cities != connections_cities_CHECK:
        raise ValueError(
            f"ERROR: Sheet '{sheet_title}' in has different/improper city data."
        )


if __name__ == "__main__":
    exit()
