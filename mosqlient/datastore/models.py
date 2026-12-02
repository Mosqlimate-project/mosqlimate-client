from datetime import date
from typing import Optional

from mosqlient.datastore import schema
from mosqlient import types
from mosqlient.client import get_client


class Vegetation(types.Model):
    _schema: schema.VegetationSchema

    @classmethod
    def get(
        cls,
        start: str | date,
        end: str | date,
        api_key: Optional[str] = None,
        uf: Optional[types.UF] = None,
        geocode: Optional[int] = None,
        collection: Optional[str] = None,
        attribute: Optional[str] = None,
        page: Optional[int] = None,
        adm_1: Optional[types.ADM1] = None,
    ):
        uf = uf if uf is not None else adm_1
        client = get_client(api_key=api_key)
        params = schema.VegetationGETParams(
            start=start,
            end=end,
            uf=uf,
            geocode=geocode,
            collection=collection,
            attribute=attribute,
            page=page,
        )
        return client.get(params=params)


class Infodengue(types.Model):
    _schema: schema.InfodengueSchema

    @classmethod
    def get(
        cls,
        disease: types.DiseaseName,
        start: str | date,
        end: str | date,
        api_key: Optional[str] = None,
        uf: Optional[types.UF] = None,
        geocode: Optional[int] = None,
        page: Optional[int] = None,
        adm_1: Optional[types.ADM1] = None,
    ):
        uf = uf if uf is not None else adm_1
        client = get_client(api_key=api_key)
        params = schema.InfodengueGETParams(
            start=start,
            end=end,
            disease=disease,
            uf=uf,
            geocode=geocode,
            page=page,
        )
        return client.get(params=params)


class Climate(types.Model):
    _schema: schema.ClimateSchema

    @classmethod
    def get(
        cls,
        start: str | date,
        end: str | date,
        api_key: Optional[str] = None,
        uf: Optional[types.UF] = None,
        geocode: Optional[int] = None,
        page: Optional[int] = None,
        adm_1: Optional[types.ADM1] = None,
    ):
        uf = uf if uf is not None else adm_1
        client = get_client(api_key=api_key)
        params = schema.ClimateGETParams(
            start=start, end=end, uf=uf, geocode=geocode, page=page
        )
        return client.get(params=params)


class ClimateWeekly(types.Model):
    _schema: schema.ClimateWeeklySchema

    @classmethod
    def get(
        cls,
        start: str,
        end: str,
        api_key: Optional[str] = None,
        uf: Optional[types.UF] = None,
        geocode: Optional[int] = None,
        macro_health_code: Optional[int] = None,
        page: Optional[int] = None,
        adm_1: Optional[types.ADM1] = None,
    ):
        uf = uf if uf is not None else adm_1
        client = get_client(api_key=api_key)
        params = schema.ClimateWeeklyGETParams(
            start=start,
            end=end,
            uf=uf,
            geocode=geocode,
            macro_health_code=macro_health_code,
            page=page,
        )
        return client.get(params=params)


class Episcanner(types.Model):
    _schema: schema.EpiscannerSchema

    @classmethod
    def get(
        cls,
        disease: types.DiseaseName,
        uf: Optional[types.UF] = None,
        api_key: Optional[str] = None,
        year: Optional[int] = date.today().year,
        adm_1: Optional[types.ADM1] = None,
    ):
        uf = uf if uf is not None else adm_1
        if uf is None:
            uf = "RJ"
        client = get_client(api_key=api_key)
        params = schema.EpiscannerGETParams(disease=disease, uf=uf, year=year)
        return client.get(params=params)


class Mosquito(types.Model):
    _schema: schema.MosquitoSchema

    @classmethod
    def get(
        cls,
        api_key: Optional[str] = None,
        date_start: Optional[types.Date] = None,
        date_end: Optional[types.Date] = None,
        state: Optional[types.UF] = None,
        municipality: Optional[str] = None,
        page: Optional[int] = None,
        uf: Optional[types.UF] = None,
        adm_1: Optional[types.ADM1] = None,
    ):
        state = state if state is not None else uf
        if state is None:
            state = adm_1
        client = get_client(api_key=api_key)
        params = schema.MosquitoGETParams(
            date_start=date_start,
            date_end=date_end,
            state=state,
            municipality=municipality,
            page_=page,
        )
        return client.get(params=params)
