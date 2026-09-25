"""Unit tests for the Pet Zone agent's tools and language handling.

These tests are local-only: no network, no LiveKit session, no LLM calls.
Conversational behavior is covered by simulations in scenarios.yaml.
"""

import pytest

from agent import INSTRUCTIONS, detect_language
from booking import (
    NOT_CONFIGURED_MSG,
    CalComConfig,
    build_booking_payload,
    config_from_env,
    format_slots,
)
from kb import search

# --- knowledge base ---------------------------------------------------------


def test_kb_search_english_poison_query() -> None:
    """An English query about poisoning finds the poisoning article."""
    results = search("my cat ate something poisonous, what should I do")
    assert results, "expected a match for a poisoning query"
    assert results[0].slug == "biral-bishakto-kichu-kheye-felle-ki-korbo"


def test_kb_search_english_vomit_query() -> None:
    results = search("my cat is throwing up")
    assert results
    assert results[0].slug == "biral-bomi-korle-ki-korbo"


def test_kb_search_bengali_query() -> None:
    """Bengali-script queries match too."""
    results = search("বিড়াল বিষ খেয়ে ফেলেছে কী করব")
    assert results
    assert results[0].slug == "biral-bishakto-kichu-kheye-felle-ki-korbo"


def test_kb_search_diarrhea_after_new_food() -> None:
    results = search("diarrhea after switching to new cat food")
    assert results
    assert results[0].slug == "cat-having-diarrhea-after-feeding-new-cat-food"


def test_kb_search_no_match_returns_empty() -> None:
    assert search("how do I cook biryani rice") == []


def test_kb_article_carries_bengali_body() -> None:
    results = search("cat vomiting")
    assert results
    assert results[0].body.strip(), "article body should not be empty"
    assert results[0].url.startswith("https://petzone-khulna.netlify.app/blog/")


# --- language detection -----------------------------------------------------


def test_detect_language_bengali() -> None:
    assert detect_language("আমি কি সাহায্য পেতে পারি?") == "bn"


def test_detect_language_english() -> None:
    assert detect_language("Can you help me with my order?") == "en"


def test_detect_language_mixed_prefers_bengali() -> None:
    assert detect_language("আমার order status কি") == "bn"


def test_detect_language_no_letters_is_none() -> None:
    assert detect_language("123 456 !!!") is None
    assert detect_language("") is None


# --- cal.com configuration and payloads -------------------------------------

CAL_VARS = (
    "CAL_API_KEY",
    "CAL_USERNAME",
    "CAL_EVENT_SLUG",
    "CAL_EVENT_ID",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in CAL_VARS:
        monkeypatch.delenv(var, raising=False)


def test_config_missing_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    assert config_from_env() is None


def test_config_partial_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A key without username/slug/event id is not enough to configure."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("CAL_API_KEY", "cal_test_key")
    assert config_from_env() is None


def test_config_present(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("CAL_API_KEY", "cal_test_key")
    monkeypatch.setenv("CAL_USERNAME", "ringlume")
    monkeypatch.setenv("CAL_EVENT_SLUG", "vet-consultation")
    monkeypatch.setenv("CAL_EVENT_ID", "7219872")
    cfg = config_from_env()
    assert cfg is not None
    assert cfg.token == "cal_test_key"
    assert cfg.username == "ringlume"
    assert cfg.event_slug == "vet-consultation"
    assert cfg.event_id == 7219872
    assert cfg.base_url == "https://api.cal.com"
    assert cfg.timezone == "Asia/Dhaka"


def test_config_event_slug_accepts_full_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full booking URL in CAL_EVENT_SLUG is reduced to its slug."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("CAL_API_KEY", "cal_test_key")
    monkeypatch.setenv("CAL_USERNAME", "ringlume")
    monkeypatch.setenv("CAL_EVENT_SLUG", "https://cal.com/ringlume/vet-consultation")
    monkeypatch.setenv("CAL_EVENT_ID", "7219872")
    cfg = config_from_env()
    assert cfg is not None
    assert cfg.event_slug == "vet-consultation"


def _cfg() -> CalComConfig:
    return CalComConfig(
        token="cal_test_key",
        username="ringlume",
        event_slug="vet-consultation",
        event_id=7219872,
        base_url="https://api.cal.com",
        timezone="Asia/Dhaka",
    )


def test_format_slots_converts_to_dhaka_time() -> None:
    payload = {
        "status": "success",
        "data": {
            "2099-11-05": [
                {"start": "2099-11-05T10:00:00.000Z"},
                {"start": "2099-11-05T11:30:00.000Z"},
            ]
        },
    }
    # 10:00 UTC -> 4:00 PM Asia/Dhaka, 11:30 UTC -> 5:30 PM
    assert format_slots(payload) == ["4:00 PM", "5:30 PM"]


def test_format_slots_empty_data() -> None:
    assert format_slots({"status": "success", "data": {}}) == []


def test_format_slots_dedupes_and_sorts() -> None:
    payload = {
        "data": {
            "2099-11-05": [
                {"start": "2099-11-05T11:00:00.000Z"},
                {"start": "2099-11-05T10:00:00.000Z"},
                {"start": "2099-11-05T10:00:00.000Z"},
            ]
        }
    }
    assert format_slots(payload) == ["4:00 PM", "5:00 PM"]


def test_build_booking_payload_shape() -> None:
    payload = build_booking_payload(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="+8801712345678",
        email="rahim@example.com",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Vaccination",
    )
    assert payload["start"] == "2099-11-05T10:00:00Z"
    assert payload["eventTypeId"] == 7219872
    assert payload["username"] == "ringlume"
    attendee = payload["attendee"]
    assert attendee["name"] == "Rahim Uddin"
    assert attendee["email"] == "rahim@example.com"
    assert attendee["timeZone"] == "Asia/Dhaka"
    assert attendee["phoneNumber"] == "+8801712345678"
    fields = payload["bookingFieldsResponses"]
    assert fields["pet-name"] == "Misu"
    assert fields["pet-species"] == "Cat"
    assert fields["reason-for-visit"] == ["Vaccination"]
    assert "notes" not in fields


def test_build_booking_payload_local_phone_becomes_e164() -> None:
    payload = build_booking_payload(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="01712345678",
        email="rahim@example.com",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Checkup",
    )
    assert payload["attendee"]["phoneNumber"] == "+8801712345678"


def test_build_booking_payload_maps_reason_to_option() -> None:
    """Reasons are normalized onto the event type's fixed option list."""
    for raw, expected in (
        ("checkup", "Checkup"),
        ("VACCINATION", "Vaccination"),
        ("my dog needs spaying", "Spay"),
        ("something odd", "Checkup"),
    ):
        payload = build_booking_payload(
            _cfg(),
            start_utc="2099-11-05T10:00:00Z",
            name="Rahim Uddin",
            phone="01712345678",
            email="rahim@example.com",
            pet_name="Misu",
            pet_species="Cat",
            reason_for_visit=raw,
        )
        assert payload["bookingFieldsResponses"]["reason-for-visit"] == [expected]


def test_build_booking_payload_with_notes() -> None:
    payload = build_booking_payload(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="01712345678",
        email="rahim@example.com",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Checkup",
        notes="Not eating since Monday",
    )
    assert payload["bookingFieldsResponses"]["notes"] == "Not eating since Monday"


# --- cal.com live calls (fake transport) ------------------------------------
# cal.com requires a per-endpoint `cal-api-version` header: 2024-09-04 for
# GET /v2/slots, 2026-02-25 for POST /v2/bookings. GET /v2/slots groups starts
# by date under `data`; POST /v2/bookings is a public endpoint (the key is
# still sent). Optional fields may be rejected with a 400, so a booking
# retries with leaner bodies.


def _capture_client(
    monkeypatch: pytest.MonkeyPatch, responses: list[tuple[int, dict]]
) -> list[dict]:
    """Replace booking.httpx.AsyncClient; serve responses in order, record calls."""
    import httpx

    import booking

    calls: list[dict] = []
    queue = list(responses)

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        def _next(self, method: str) -> httpx.Response:
            status, body = queue.pop(0) if queue else (200, {})
            return httpx.Response(
                status,
                json=body,
                request=httpx.Request(method, "https://api.cal.com/"),
            )

        async def get(
            self, url: str, params: dict | None = None, headers: dict | None = None
        ) -> httpx.Response:
            calls.append(
                {"method": "GET", "url": url, "params": params, "headers": headers}
            )
            return self._next("GET")

        async def post(
            self, url: str, json: dict | None = None, headers: dict | None = None
        ) -> httpx.Response:
            calls.append(
                {"method": "POST", "url": url, "json": json, "headers": headers}
            )
            return self._next("POST")

    monkeypatch.setattr(booking.httpx, "AsyncClient", FakeClient)
    return calls


async def test_get_slots_queries_v2_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    import booking

    calls = _capture_client(
        monkeypatch,
        [
            (
                200,
                {
                    "status": "success",
                    "data": {"2099-11-05": [{"start": "2099-11-05T10:00:00.000Z"}]},
                },
            )
        ],
    )
    result = await booking.get_slots(_cfg(), "2099-11-05")
    call = calls[0]
    assert call["url"] == "https://api.cal.com/v2/slots"
    # Nov 5 00:00 Dhaka = Nov 4 18:00 UTC; the window covers the local day.
    assert call["params"] == {
        "username": "ringlume",
        "eventTypeSlug": "vet-consultation",
        "start": "2099-11-04T18:00:00Z",
        "end": "2099-11-05T18:00:00Z",
    }
    assert call["headers"]["cal-api-version"] == "2024-09-04"
    assert call["headers"]["Authorization"] == "Bearer cal_test_key"
    assert "Available times on 2099-11-05" in result
    assert "4:00 PM [2099-11-05T10:00:00Z]" in result


async def test_get_slots_past_date_makes_no_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whole days that are over are short-circuited locally."""
    import booking

    calls = _capture_client(monkeypatch, [])
    result = await booking.get_slots(_cfg(), "2020-01-01")
    assert calls == []
    assert result.startswith("No available times on 2020-01-01")


async def test_get_slots_empty_data(monkeypatch: pytest.MonkeyPatch) -> None:
    import booking

    _capture_client(monkeypatch, [(200, {"status": "success", "data": {}})])
    result = await booking.get_slots(_cfg(), "2099-11-05")
    assert result == "No available times on 2099-11-05. Offer another day or WhatsApp."


async def test_get_slots_http_error_surfaces_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import booking

    _capture_client(
        monkeypatch,
        [(401, {"status": "error", "message": "Authorization key is missing"})],
    )
    result = await booking.get_slots(_cfg(), "2099-11-05")
    assert result.startswith("ERROR:")
    assert "Authorization key is missing" in result


async def test_get_slots_none_configured() -> None:
    import booking

    assert await booking.get_slots(None, "2099-11-05") == NOT_CONFIGURED_MSG


async def test_create_booking_posts_bookings(monkeypatch: pytest.MonkeyPatch) -> None:
    import booking

    calls = _capture_client(
        monkeypatch,
        [
            (
                201,
                {
                    "status": "success",
                    "data": {"uid": "abc123", "start": "2099-11-05T10:00:00.000Z"},
                },
            )
        ],
    )
    result = await booking.create_booking(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="01712345678",
        email="rahim@example.com",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Vaccination",
        notes="Not eating since Monday",
    )
    call = calls[0]
    assert call["url"] == "https://api.cal.com/v2/bookings"
    assert call["headers"]["cal-api-version"] == "2026-02-25"
    assert call["headers"]["Authorization"] == "Bearer cal_test_key"
    body = call["json"]
    assert body["start"] == "2099-11-05T10:00:00Z"
    assert body["eventTypeId"] == 7219872
    assert body["attendee"]["email"] == "rahim@example.com"
    assert body["attendee"]["phoneNumber"] == "+8801712345678"
    assert body["bookingFieldsResponses"]["pet-name"] == "Misu"
    assert body["bookingFieldsResponses"]["reason-for-visit"] == ["Vaccination"]
    assert body["bookingFieldsResponses"]["notes"] == "Not eating since Monday"
    assert result.startswith("BOOKED:")
    assert "rahim@example.com" in result
    assert "2099" in result


async def test_create_booking_requires_email(monkeypatch: pytest.MonkeyPatch) -> None:
    """cal.com needs an attendee email on every booking; never call without one."""
    import booking

    calls = _capture_client(monkeypatch, [])
    result = await booking.create_booking(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="01712345678",
        email="",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Checkup",
    )
    assert calls == []
    assert result.startswith("FAILED:")
    assert "email" in result.lower()


async def test_create_booking_conflict_surfaces_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import booking

    _capture_client(
        monkeypatch,
        [
            (
                409,
                {
                    "status": "error",
                    "message": "User either already has booking or not available.",
                },
            )
        ],
    )
    result = await booking.create_booking(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="01712345678",
        email="rahim@example.com",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Checkup",
    )
    assert result.startswith("FAILED:")
    assert "already has booking" in result


async def test_create_booking_retries_without_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 400 (e.g. rejected notes field) retries with a leaner body."""
    import booking

    calls = _capture_client(
        monkeypatch,
        [
            (400, {"status": "error", "message": "notes is invalid"}),
            (201, {"status": "success", "data": {"uid": "abc123"}}),
        ],
    )
    result = await booking.create_booking(
        _cfg(),
        start_utc="2099-11-05T10:00:00Z",
        name="Rahim Uddin",
        phone="01712345678",
        email="rahim@example.com",
        pet_name="Misu",
        pet_species="Cat",
        reason_for_visit="Checkup",
        notes="Not eating since Monday",
    )
    assert len(calls) == 2
    assert "notes" in calls[0]["json"]["bookingFieldsResponses"]
    assert "notes" not in calls[1]["json"]["bookingFieldsResponses"]
    assert result.startswith("BOOKED:")


async def test_create_booking_none_configured() -> None:
    import booking

    assert (
        await booking.create_booking(
            None,
            "2099-11-05T10:00:00Z",
            "N",
            "01712345678",
            "a@b.com",
            "Misu",
            "Cat",
            "Checkup",
        )
        == NOT_CONFIGURED_MSG
    )


def test_not_configured_message_mentions_whatsapp() -> None:
    assert "01787101001" in NOT_CONFIGURED_MSG


# --- agent prompt -----------------------------------------------------------


def test_instructions_collect_email_and_phone() -> None:
    """The booking flow always asks for both email address and mobile number."""
    assert "email address" in INSTRUCTIONS
    assert "mobile number" in INSTRUCTIONS


def test_instructions_collect_pet_species_and_reason() -> None:
    """The booking flow collects the event type's required pet fields."""
    flat = " ".join(INSTRUCTIONS.split())
    assert "pet's species" in flat
    assert "reason for the visit" in flat
    assert "vaccination" in flat


def test_instructions_confirm_never_reads_phone_digits() -> None:
    """Confirm-back refers to the mobile number without voicing its digits."""
    flat = " ".join(INSTRUCTIONS.split())
    assert "mobile number you provided" in flat
    assert "digit by digit" in flat
    assert "before or after" in flat


# --- optional turn-level evaluation (requires LiveKit Inference) ------------
# Runs a real in-process turn against the agent and judges the greeting.
# Skipped automatically when no LiveKit credentials are available.
#
# import os
#
#
# def _have_credentials() -> bool:
#     return bool(os.getenv("LIVEKIT_API_KEY") and os.getenv("LIVEKIT_API_SECRET"))
#
#
# @pytest.mark.skipif(not _have_credentials(), reason="needs LiveKit credentials")
# @pytest.mark.asyncio
# async def test_greeting_is_bengali() -> None:
#     from livekit.agents import AgentSession, inference, llm
#
#     from agent import Assistant
#
#     judge = inference.LLM(model="openai/gpt-4.1-mini")
#     async with judge, AgentSession() as session:
#         await session.start(Assistant())
#         result = await session.run(user_input="Hello")
#         await (
#             result.expect.next_event()
#             .is_message(role="assistant")
#             .judge(
#                 judge,
#                 intent=textwrap.dedent(
#                     """\
#                     Greets the caller for Pet Zone as Mila in Bengali (Bangla script),
#                     and asks how it can help. Plain spoken prose, one to three sentences.
#                     """
#                 ),
#             )
#         )
#         result.expect.no_more_events()
