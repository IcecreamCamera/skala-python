import asyncio

import pandas as pd
from pydantic import ValidationError

from fetch import fetch_all
from models import CountryData, IPData, WeatherData
from storage import (
    read_csv,
    read_parquet,
    save_csv,
    save_parquet,
)


async def main():

    try:
        # ==========================
        # 1. API 비동기 데이터 수집
        # ==========================

        weather_json, country_json, ip_json = await fetch_all()


        # ==========================
        # 2. Pydantic 데이터 검증
        # ==========================

        # Country 검증
        country = CountryData.model_validate(country_json)


        # IP 검증
        if ip_json["status"] != "success":
            raise ValueError(ip_json["message"])

        ip = IPData.model_validate(ip_json)


        # Weather 검증
        weather_list = []

        hourly = weather_json["hourly"]

        for time, temp, rain in zip(
            hourly["time"],
            hourly["temperature_2m"],
            hourly["precipitation_probability"],
        ):

            weather = WeatherData(
                time=time,
                temperature_2m=temp,
                precipitation_probability=rain,
            )

            weather_list.append(weather)



        # ==========================
        # 3. DataFrame 변환
        # ==========================

        weather_df = pd.DataFrame(
            [
                weather.model_dump()
                for weather in weather_list
            ]
        )


        country_df = pd.DataFrame(
            [
                country.model_dump()
            ]
        )


        ip_df = pd.DataFrame(
            [
                ip.model_dump()
            ]
        )



        # ==========================
        # 4. CSV / Parquet 저장 및 성능 측정
        # ==========================

        datasets = {
            "weather": weather_df,
            "country": country_df,
            "ip": ip_df,
        }


        for name, df in datasets.items():

            csv_path = f"output/{name}.csv"
            parquet_path = f"output/{name}.parquet"


            # Write 성능 측정
            csv_write_time = save_csv(
                df,
                csv_path
            )

            parquet_write_time = save_parquet(
                df,
                parquet_path
            )


            # Read 성능 측정
            _, csv_read_time = read_csv(
                csv_path
            )

            _, parquet_read_time = read_parquet(
                parquet_path
            )


            print("\n==============================")
            print(f"{name.upper()} PERFORMANCE")
            print("==============================")

            print(
                f"CSV Write     : {csv_write_time:.6f} sec"
            )

            print(
                f"Parquet Write : {parquet_write_time:.6f} sec"
            )

            print(
                f"CSV Read      : {csv_read_time:.6f} sec"
            )

            print(
                f"Parquet Read  : {parquet_read_time:.6f} sec"
            )



        # ==========================
        # 5. 결과 확인
        # ==========================

        print("\nWeather Data")
        print(weather_df.head())


        print("\nCountry Data")
        print(country_df)


        print("\nIP Data")
        print(ip_df)


        print("\nPipeline Finished Successfully!")



    except ValidationError as e:

        print("Pydantic Validation Error")
        print(e)


    except ValueError as e:

        print("Value Error")
        print(e)



if __name__ == "__main__":

    asyncio.run(main())