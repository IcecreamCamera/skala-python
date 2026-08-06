from pydantic import ValidationError

import pytest
from models import (
    CountryData,
    IPData,
    WeatherData,
)

# ==========================
# Weather Model Test
# ==========================

def test_weather_model():

    weather = WeatherData(
        time="2026-08-06T00:00",
        temperature_2m=28.3,
        precipitation_probability=18,
    )

    assert weather.temperature_2m == 28.3
    assert weather.precipitation_probability == 18



def test_weather_invalid_range():

    with pytest.raises(ValidationError):

        WeatherData(
            time="2026-08-06T00:00",
            temperature_2m=28.3,
            precipitation_probability=150,
        )



# ==========================
# Country Model Test
# ==========================

def test_country_model():

    country = CountryData(
        name="Korea (Republic of)",
        nativeName="대한민국",
        capital="Seoul",
        region="Asia",
        subregion="Eastern Asia",
        population=51780579,
        populationDensity=516.72,
        area=100210,
        independent=True,
    )

    assert country.capital == "Seoul"
    assert country.population > 0



def test_country_invalid_population():

    with pytest.raises(ValidationError):

        CountryData(
            name="Korea",
            nativeName="대한민국",
            capital="Seoul",
            region="Asia",
            subregion="Eastern Asia",
            population=-100,
            populationDensity=516.72,
            area=100210,
            independent=True,
        )



# ==========================
# IP Model Test
# ==========================

def test_ip_model():

    ip = IPData(
        status="success",
        country="United States",
        countryCode="US",
        regionName="California",
        city="Mountain View",
        lat=37.4056,
        lon=-122.0775,
        timezone="America/Los_Angeles",
        query="8.8.8.8",
    )

    assert ip.status == "success"
    assert ip.city == "Mountain View"



def test_ip_invalid_latitude():

    with pytest.raises(ValidationError):

        IPData(
            status="success",
            country="United States",
            countryCode="US",
            regionName="California",
            city="Mountain View",
            lat="invalid",
            lon=-122.0775,
            timezone="America/Los_Angeles",
            query="8.8.8.8",
        )