# Day 1 종합 실습
import asyncio
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

# 1. 최상위 폴더에 있는 .env 파일의 정확한 절대 경로 계산
current_file = Path(__file__).resolve()    
project_root = current_file.parent.parent        
env_path = project_root / ".env"

# 2. 지정된 경로로 .env 파일 로드
load_dotenv(dotenv_path=env_path)

WEATHER_URL = os.getenv("WEATHER_URL_KEY")
COUNTRY_URL = os.getenv("COUNTRY_URL_KEY")
IP_URL = os.getenv("IP_URL_KEY")


async def fetch(client, url):
    response = await client.get(url)
    response.raise_for_status()
    return response.json()


async def fetch_all():

    async with httpx.AsyncClient(timeout=10) as client:

        weather_task = fetch(client, WEATHER_URL)
        country_task = fetch(client, COUNTRY_URL)
        ip_task = fetch(client, IP_URL)

        weather, country, ip = await asyncio.gather(
            weather_task,
            country_task,
            ip_task
        )

        return weather, country, ip