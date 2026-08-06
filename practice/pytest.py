from models import WeatherData


def test_weather():

    data = WeatherData(
        temperature=25.5,
        precipitation_probability=80
    )

    assert data.temperature == 25.5