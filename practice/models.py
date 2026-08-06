from pydantic import BaseModel, ConfigDict, Field


class WeatherData(BaseModel):
    time: str
    temperature_2m: float = Field(ge=-50, le=60)
    precipitation_probability: int = Field(ge=0, le=100)


class CountryData(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str
    native_name: str = Field(alias="nativeName")
    capital: str
    region: str
    subregion: str
    population: int = Field(gt=0)
    population_density: float = Field(alias="populationDensity", gt=0)
    area: float = Field(gt=0)
    independent: bool


class IPData(BaseModel):
    status: str
    country: str
    countryCode: str
    regionName: str
    city: str
    lat: float
    lon: float
    timezone: str
    query: str