from langchain_core.tools import tool

WEATHER = {
    "lahore": "36°C and sunny",
    "karachi": "31°C and humid",
    "murree": "14°C, cloudy with light rain",
}

# Fake rates: 1 PKR in each currency
RATES = {"USD": 0.0036, "EUR": 0.0033, "GBP": 0.0028}


@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city. Known cities: Lahore, Karachi, Murree."""
    data = WEATHER.get(city.strip().lower())
    if data is None:
        return f"No weather data for '{city}'. Plan for mixed weather."
    return f"Weather in {city.strip().title()}: {data}"


@tool
def convert_currency(amount: float, to: str) -> str:
    """Convert an amount from Pakistani rupees (PKR) to USD, EUR or GBP.
    Arguments: amount (a number in PKR) and to (the target currency code)."""
    code = to.strip().upper()
    if code not in RATES:
        # Return a message instead of raising, so the agent can recover
        return f"Error: unsupported currency '{to}'. Use one of: {', '.join(RATES)}."
    return f"PKR {amount:,.0f} = {code} {amount * RATES[code]:,.2f}"


TOOLS = [get_weather, convert_currency]
