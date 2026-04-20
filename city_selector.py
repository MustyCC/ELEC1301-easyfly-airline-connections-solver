"""Interactive terminal input to select the origin city.

Provides a small wrapper around questionary's autocomplete prompt
that presents the user with a searchable list of valid cities and
receives back their selection.
"""

import questionary


def select_city(cities: list[str]) -> str | None:
    """Prompts the user to select an origin city from a list.

    Presents the given cities (sorted alphabetically) in a questionary
    autocomplete prompt, which lets the user type, filter, and pick
    an entry.

    Args:
        cities: List of city names to offer as choices.

    Returns:
        The selected city name, or None if the user cancels the prompt.
    """
    origin_city = questionary.autocomplete(
        "Select an origin airport:",
        choices=sorted(cities),
    ).ask()
    return origin_city
