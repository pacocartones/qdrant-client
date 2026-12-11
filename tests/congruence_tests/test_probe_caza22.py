"""Exploratory local-vs-server probes (fork only, never sent upstream)."""

from typing import Any, Callable

import pytest

from qdrant_client import QdrantClient
from qdrant_client.http import models

NAME = "probe_caza22"


def setup(payloads: list[dict]) -> tuple[QdrantClient, QdrantClient]:
    local = QdrantClient(location=":memory:")
    remote = QdrantClient(host="localhost", port=6333, timeout=30)
    for client in (local, remote):
        if client.collection_exists(NAME):
            client.delete_collection(NAME)
        client.create_collection(
            NAME, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
        )
        client.upsert(
            NAME,
            [
                models.PointStruct(id=i + 1, vector=[1.0, 0.0], payload=payload)
                for i, payload in enumerate(payloads)
            ],
            wait=True,
        )
    return local, remote


def outcome(func: Callable[[], Any]) -> Any:
    try:
        return ("ok", func())
    except Exception as error:  # noqa: BLE001
        return ("error", type(error).__name__)


def filter_ids(client: QdrantClient, flt: models.Filter) -> Any:
    def run() -> list:
        points, _ = client.scroll(NAME, scroll_filter=flt, limit=100)
        return sorted(point.id for point in points)

    return outcome(run)


def compare_filter(payloads: list[dict], condition: Any) -> None:
    local, remote = setup(payloads)
    flt = condition if isinstance(condition, models.Filter) else models.Filter(must=[condition])
    remote_result = filter_ids(remote, flt)
    local_result = filter_ids(local, flt)
    assert local_result == remote_result, f"local={local_result} remote={remote_result}"


def field(key: str, **kwargs: Any) -> models.FieldCondition:
    return models.FieldCondition(key=key, **kwargs)


# --- text matching on fields without an index


def test_p01_text_devanagari_mark():
    compare_filter([{"t": "हि"}, {"t": "ह"}, {"t": "हिन्दी"}], field("t", match=models.MatchText(text="ह")))


def test_p02_text_underscore():
    compare_filter([{"t": "foo_bar"}, {"t": "foo"}], field("t", match=models.MatchText(text="foo")))


def test_p03_text_punctuation_only():
    compare_filter([{"t": "!!!"}, {"t": "a"}], field("t", match=models.MatchText(text="!!!")))


def test_p04_text_any_empty():
    compare_filter([{"t": "a b"}], field("t", match=models.MatchTextAny(text_any="")))


def test_p05_text_combining_accent():
    # "e" + U+0301 combining acute
    compare_filter([{"t": "café"}, {"t": "cafe"}], field("t", match=models.MatchText(text="cafe")))


def test_p06_text_superscript_digit():
    compare_filter([{"t": "x²"}, {"t": "x"}], field("t", match=models.MatchText(text="x")))


# --- counts, emptiness and nulls on nested paths


def test_p07_values_count_nested_sum():
    compare_filter(
        [{"a": [{"b": [1, 2]}, {"b": 3}]}, {"a": [{"b": [1, 2, 3]}]}],
        field("a[].b", values_count=models.ValuesCount(gte=3)),
    )


def test_p08_values_count_null():
    compare_filter([{"x": None}, {"y": 1}], field("x", values_count=models.ValuesCount(lt=1)))


def test_p09_is_empty_nested():
    compare_filter(
        [{"a": [{"b": []}, {"b": 1}]}, {"a": [{"b": []}]}, {"a": []}],
        models.IsEmptyCondition(is_empty=models.PayloadField(key="a[].b")),
    )


def test_p10_is_null_nested():
    compare_filter(
        [{"a": [{"b": None}, {"b": 1}]}, {"a": [{"b": 1}]}],
        models.IsNullCondition(is_null=models.PayloadField(key="a[].b")),
    )


def test_p11_is_empty_array_of_null():
    compare_filter(
        [{"x": [None]}, {"x": []}, {"x": None}],
        models.IsEmptyCondition(is_empty=models.PayloadField(key="x")),
    )


# --- match operators


def test_p12_match_any_empty():
    compare_filter([{"x": 1}, {"x": "a"}], field("x", match=models.MatchAny(any=[])))


def test_p13_match_except_empty():
    compare_filter([{"x": 1}, {"y": 1}, {"x": []}], field("x", match=models.MatchExcept(**{"except": []})))


def test_p14_match_except_array():
    compare_filter(
        [{"x": [1, 2]}, {"x": [1]}, {"x": []}, {"y": 1}],
        field("x", match=models.MatchExcept(**{"except": [1]})),
    )


def test_p15_match_nested_array_of_arrays():
    compare_filter([{"x": [[1]]}, {"x": [1]}], field("x", match=models.MatchValue(value=1)))


def test_p16_match_float_integral():
    compare_filter([{"x": 1.0}, {"x": 1}], field("x", match=models.MatchValue(value=1)))


def test_p17_range_integral_float_string():
    compare_filter([{"x": "5"}, {"x": 5}], field("x", range=models.Range(gte=5)))


# --- geo edges


def test_p18_geo_radius_zero():
    compare_filter(
        [{"g": {"lat": 10.0, "lon": 10.0}}],
        field("g", geo_radius=models.GeoRadius(center=models.GeoPoint(lat=10.0, lon=10.0), radius=0.0)),
    )


def test_p19_geo_box_on_edge():
    compare_filter(
        [{"g": {"lat": 10.0, "lon": 10.0}}, {"g": {"lat": 5.0, "lon": 0.0}}],
        field(
            "g",
            geo_bounding_box=models.GeoBoundingBox(
                top_left=models.GeoPoint(lat=10.0, lon=0.0),
                bottom_right=models.GeoPoint(lat=0.0, lon=20.0),
            ),
        ),
    )


def test_p20_geo_polygon_on_edge():
    ring = [
        models.GeoPoint(lat=0.0, lon=0.0),
        models.GeoPoint(lat=0.0, lon=10.0),
        models.GeoPoint(lat=10.0, lon=10.0),
        models.GeoPoint(lat=10.0, lon=0.0),
        models.GeoPoint(lat=0.0, lon=0.0),
    ]
    compare_filter(
        [{"g": {"lat": 0.0, "lon": 5.0}}, {"g": {"lat": 0.0, "lon": 0.0}}, {"g": {"lat": 5.0, "lon": 5.0}}],
        field("g", geo_polygon=models.GeoPolygon(exterior=models.GeoLineString(points=ring))),
    )


def test_p21_geo_string_coordinates():
    compare_filter(
        [{"g": {"lat": "10", "lon": "10"}}, {"g": {"lat": 10, "lon": 10}}],
        field("g", geo_radius=models.GeoRadius(center=models.GeoPoint(lat=10.0, lon=10.0), radius=1000.0)),
    )


def test_p22_geo_extra_keys():
    compare_filter(
        [{"g": {"lat": 10, "lon": 10, "alt": 3}}],
        field("g", geo_radius=models.GeoRadius(center=models.GeoPoint(lat=10.0, lon=10.0), radius=1000.0)),
    )


# --- keys


def test_p23_quoted_key():
    compare_filter([{"a.b": 1}, {"a": {"b": 1}}], field('"a.b"', match=models.MatchValue(value=1)))


def test_p24_index_key():
    compare_filter([{"a": [5, 6]}], field("a[0]", match=models.MatchValue(value=5)))


def test_p25_nested_condition_non_array():
    compare_filter(
        [{"a": {"b": 1}}, {"a": [{"b": 1}]}],
        models.NestedCondition(
            nested=models.Nested(key="a", filter=models.Filter(must=[field("b", match=models.MatchValue(value=1))]))
        ),
    )


def test_p26_min_should_above_len():
    compare_filter(
        [{"x": 1}],
        models.Filter(
            min_should=models.MinShould(conditions=[field("x", match=models.MatchValue(value=1))], min_count=2)
        ),
    )


def test_p27_must_not_empty_list():
    compare_filter([{"x": 1}], models.Filter(must_not=[]))


# --- payload updates


def compare_payloads(payloads: list[dict], action: Callable[[QdrantClient], Any]) -> None:
    local, remote = setup(payloads)
    remote_action = outcome(lambda: action(remote))
    local_action = outcome(lambda: action(local))
    ids = list(range(1, len(payloads) + 1))
    remote_payloads = [p.payload for p in remote.retrieve(NAME, ids)]
    local_payloads = [p.payload for p in local.retrieve(NAME, ids)]
    assert (local_action[0], local_payloads) == (remote_action[0], remote_payloads), (
        f"local={local_action} {local_payloads} remote={remote_action} {remote_payloads}"
    )


def test_s01_set_nested_array_key():
    compare_payloads(
        [{"a": [{"b": 1}, {"c": 2}, 3]}],
        lambda c: c.set_payload(NAME, {"z": 1}, points=[1], key="a[].b", wait=True),
    )


def test_s02_set_key_on_scalar():
    compare_payloads([{"a": 5}], lambda c: c.set_payload(NAME, {"z": 1}, points=[1], key="a", wait=True))


def test_s03_set_key_missing_path():
    compare_payloads([{"x": 1}], lambda c: c.set_payload(NAME, {"z": 1}, points=[1], key="a.b", wait=True))


def test_s04_delete_nested_array_key():
    compare_payloads(
        [{"a": [{"b": 1, "c": 2}, {"b": 3}]}],
        lambda c: c.delete_payload(NAME, keys=["a[].b"], points=[1], wait=True),
    )


def test_s05_delete_array_brackets():
    compare_payloads([{"a": [1, 2], "b": 1}], lambda c: c.delete_payload(NAME, keys=["a[]"], points=[1], wait=True))


def test_s06_set_key_on_array_of_objects():
    compare_payloads(
        [{"a": [{"b": 1}, {"b": 2}]}],
        lambda c: c.set_payload(NAME, {"z": 1}, points=[1], key="a[]", wait=True),
    )


def test_s07_set_key_index():
    compare_payloads(
        [{"a": [{"b": 1}, {"b": 2}]}],
        lambda c: c.set_payload(NAME, {"z": 1}, points=[1], key="a[1]", wait=True),
    )


def test_s08_delete_quoted_key():
    compare_payloads([{"a.b": 1, "a": {"b": 2}}], lambda c: c.delete_payload(NAME, keys=['"a.b"'], points=[1], wait=True))


def test_s09_set_key_array_of_scalars():
    compare_payloads([{"a": [1, 2]}], lambda c: c.set_payload(NAME, {"z": 1}, points=[1], key="a", wait=True))


def test_s10_delete_index_key():
    compare_payloads([{"a": [1, 2, 3]}], lambda c: c.delete_payload(NAME, keys=["a[1]"], points=[1], wait=True))
