import questionary


def select_city(cities: list[str]) -> str | None:
    origin_city = questionary.autocomplete(
        "Select an origin airport:",
        choices=sorted(cities),
    ).ask()
    return origin_city
