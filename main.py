import math
import numpy as np
import csv
import openpyxl

AIRLINE_DATA_PATH = "./data/Airlines.csv"
AIRPORTS_DATA_PATH = "./data/Airports.csv"
CONNECTIONS_DATA_PATH = "./data/Connections.xlsx"

def calculate_airport_distance(lat1, lon1, lat2, lon2):
    # Convert latitude and longitude from degrees to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    # Haversine formula
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    # Earth radius in kilometers
    R = 6371.0
    distance = R * c
    return distance

def get_airport_data():
    airport_data = {}
    with open(AIRPORTS_DATA_PATH, mode="r") as file:
        raw_airport_data = csv.DictReader(file)
        for i in raw_airport_data:
            airport_data[i["City"]] = {
                "Latitude": float(i["Latitude"]),
                "Longitude": float(i["Longitude"])
            }
    return airport_data

def get_airline_data():
    airline_data = {}
    with open(AIRLINE_DATA_PATH, mode="r") as file:
        raw_airline_data = csv.DictReader(file)
        for i in raw_airline_data:
            airline_data[i["Airlines"]] = {
                "Speed": int(i["Speed"]),
                "f": float(i["f"]),
                "p": float(i["p"])
            }
    return airline_data

def get_connections_data():
    connections_data = {}
    raw_connections_data = openpyxl.load_workbook(CONNECTIONS_DATA_PATH)
    for sheet in raw_connections_data.worksheets:
        connections_data[sheet.title.replace("_connections", "")] = np.array([[i.value for i in j] for j in sheet['B2':'AY51']])
    return connections_data
    

def calculate_flight_costs(
    distance: float,
    speed: int,
    fuel_f: float,
    price_f: float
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
    airport_data = get_airport_data()
    print(airport_data)
    airline_data = get_airline_data()
    connections_data = get_connections_data()

if __name__ == "__main__":
    main()
