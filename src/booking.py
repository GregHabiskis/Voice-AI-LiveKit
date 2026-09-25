"""Cal.com API v2 client for Vet Care Center appointments.

Configuration comes from environment variables (see .env.example):

- ``CAL_API_KEY``      API key from cal.com Settings -> Developer -> API Keys
- ``CAL_USERNAME``     cal.com username, e.g. ringlume
- ``CAL_EVENT_SLUG``   event type slug, e.g. vet-consultation (a full
                       https://cal.com/... booking URL is accepted too)
- ``CAL_EVENT_ID``     event type id, e.g. 7219872
- ``CAL_BASE_URL``     optional, defaults to https://api.cal.com
- ``CAL_TIMEZONE``     optional, defaults to Asia/Dhaka

cal.com requires a per-endpoint ``cal-api-version`` header: 2024-09-04 for
GET /v2/slots and 2026-02-25 for POST /v2/bookings.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

DEFAULT_BASE_URL = "https://api.cal.com"
DEFAULT_TIMEZONE = "Asia/Dhaka"
SLOTS_API_VERSION = "2024-09-04"
BOOKINGS_API_VERSION = "2026-02-25"
REASON_OPTIONS = ("Checkup", "Vaccination", "Bathing", "Grooming", "Spay", "Neuter")

NOT_CONFIGURED_MSG = (
    "BOOKINGS_NOT_CONFIGURED: online booking is unavailable right now; "
    "offer WhatsApp 01787101001 or the website instead"
)


@dataclass(frozen=True)
class CalComConfig:
    token: str
    username: str
    event_slug: str
    event_id: int
    base_url: str
    timezone: str


def config_from_env() -> CalComConfig | None:
    token = os.getenv("CAL_API_KEY")
    username = os.getenv("CAL_USERNAME")
    slug = os.getenv("CAL_EVENT_SLUG")
    event_id = os.getenv("CAL_EVENT_ID")
    if not token or not username or not slug or not event_id:
        return None
    try:
        parsed_id = int(event_id)
    except ValueError:
        return None
    return CalComConfig(
        token=token,
        username=username,
        event_slug=slug.rstrip("/").rsplit("/", 1)[-1],
        event_id=parsed_id,
        base_url=os.getenv("CAL_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
        timezone=os.getenv("CAL_TIMEZONE", DEFAULT_TIMEZONE),
    )


def _headers(cfg: CalComConfig, api_version: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {cfg.token}",
        "Accept": "application/json",
        "cal-api-version": api_version,
    }


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")


def _error_detail(resp: httpx.Response) -> str:
    """Extract the human message from a cal.com error body."""
    try:
        body = resp.json()
    except ValueError:
        return f"status {resp.status_code}"
    if isinstance(body, dict):
        message = body.get("message") or body.get("title")
        if not message:
            error = body.get("error")
            if isinstance(error, dict):
                message = error.get("message")
            elif isinstance(error, str):
                message = error
        if message:
            return str(message)
    return f"status {resp.status_code}"


def _slot_starts(payload: dict[str, Any]) -> list[str]:
    """Return every slot start (ISO) from a /v2/slots response, sorted."""
    data = payload.get("data")
    starts: list[str] = []
    if isinstance(data, dict):
        for day in data.values():
            if not isinstance(day, list):
                continue
            for entry in day:
                if isinstance(entry, dict):
                    start = entry.get("start")
                    if start and "T" in str(start):
                        starts.append(str(start))
    return sorted(set(starts))


def _iso_display(start: str, tz: str) -> tuple[str, str]:
    """(local display time, normalized UTC ISO) for one slot start."""
    dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    iso = dt.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    display = dt.astimezone(ZoneInfo(tz)).strftime("%I:%M %p").lstrip("0")
    return display, iso


def format_slots(payload: dict[str, Any], tz: str = DEFAULT_TIMEZONE) -> list[str]:
    """Flatten a /v2/slots response into local-time display strings."""
    return [_iso_display(start, tz)[0] for start in _slot_starts(payload)]


async def get_slots(cfg: CalComConfig | None, date: str) -> str:
    """Return available appointment times for a local date (YYYY-MM-DD)."""
    if cfg is None:
        return NOT_CONFIGURED_MSG
    try:
        day = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return "ERROR: date must be in YYYY-MM-DD format."

    zone = ZoneInfo(cfg.timezone)
    local_start = day.replace(tzinfo=zone)
    local_end = (day + timedelta(days=1)).replace(tzinfo=zone)
    # Short-circuit whole days that are over, and clamp today's window to a
    # minute ahead so the API never sees a range starting in the past.
    now = datetime.now(dt_timezone.utc)
    if local_end <= now:
        return f"No available times on {date}. Offer another day or WhatsApp."
    start = max(local_start, now + timedelta(minutes=1))
    if start >= local_end:
        return f"No available times on {date}. Offer another day or WhatsApp."

    params: dict[str, Any] = {
        "username": cfg.username,
        "eventTypeSlug": cfg.event_slug,
        "start": _iso_z(start),
        "end": _iso_z(local_end),
    }
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(
                f"{cfg.base_url}/v2/slots",
                params=params,
                headers=_headers(cfg, SLOTS_API_VERSION),
            )
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPStatusError as exc:
        return f"ERROR: could not fetch availability ({_error_detail(exc.response)})."
    except httpx.HTTPError as exc:
        return f"ERROR: could not fetch availability ({exc.__class__.__name__})."
    except ValueError:
        return "ERROR: unexpected response from scheduling service."

    starts = _slot_starts(payload)
    if not starts:
        return f"No available times on {date}. Offer another day or WhatsApp."

    rendered = [
        f"{_iso_display(start, cfg.timezone)[0]} [{_iso_display(start, cfg.timezone)[1]}]"
        for start in starts[:12]
    ]
    return (
        f"Available times on {date} ({cfg.timezone}), each followed by its "
        f"booking reference in brackets: {', '.join(rendered)}"
    )


def _canonical_reason(reason: str) -> str:
    """Map free-text reasons onto the event type's fixed option list."""
    text = (reason or "").strip().lower()
    for option in REASON_OPTIONS:
        if text == option.lower():
            return option
    for option in REASON_OPTIONS:
        if option.lower() in text:
            return option
    return REASON_OPTIONS[0]


def _phone_e164(phone: str) -> str:
    """Normalize a Bangladeshi mobile number to international format."""
    raw = (phone or "").strip()
    if raw.startswith("+"):
        return "+" + re.sub(r"\D", "", raw)
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("880"):
        return "+" + digits
    if digits.startswith("0"):
        return "+880" + digits[1:]
    if digits.startswith("1"):
        return "+880" + digits
    return "+" + digits


def build_booking_payload(
    cfg: CalComConfig,
    start_utc: str,
    name: str,
    phone: str,
    email: str,
    pet_name: str,
    pet_species: str,
    reason_for_visit: str,
    notes: str | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "pet-name": pet_name,
        "pet-species": pet_species,
        # The event type's reason field is a multiselect: cal.com expects an
        # array of option values, not a bare string.
        "reason-for-visit": [_canonical_reason(reason_for_visit)],
    }
    if notes:
        fields["notes"] = notes[:1000]
    return {
        "start": start_utc,
        "eventTypeId": cfg.event_id,
        "username": cfg.username,
        "attendee": {
            "name": name,
            "email": email,
            "timeZone": cfg.timezone,
            "phoneNumber": _phone_e164(phone),
        },
        "bookingFieldsResponses": fields,
    }


async def create_booking(
    cfg: CalComConfig | None,
    start_utc: str,
    name: str,
    phone: str,
    email: str,
    pet_name: str,
    pet_species: str,
    reason_for_visit: str,
    notes: str | None = None,
) -> str:
    """Create a booking; returns a short human-readable outcome string."""
    if cfg is None:
        return NOT_CONFIGURED_MSG
    email = (email or "").strip()
    if not email or "@" not in email:
        return (
            "FAILED: an email address is required to book. "
            "Ask the caller for it and try again."
        )

    payload = build_booking_payload(
        cfg,
        start_utc,
        name,
        phone,
        email,
        pet_name,
        pet_species,
        reason_for_visit,
        notes,
    )
    # Optional fields (custom notes) may be rejected with a 400; retry with
    # leaner bodies before giving up.
    variants = [payload]
    if "notes" in payload["bookingFieldsResponses"]:
        without_notes = {
            **payload,
            "bookingFieldsResponses": {
                k: v
                for k, v in payload["bookingFieldsResponses"].items()
                if k != "notes"
            },
        }
        variants.append(without_notes)

    detail = ""
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            for index, body in enumerate(variants):
                resp = await client.post(
                    f"{cfg.base_url}/v2/bookings",
                    json=body,
                    headers=_headers(cfg, BOOKINGS_API_VERSION),
                )
                if resp.status_code < 400:
                    break
                detail = _error_detail(resp)
                last = index == len(variants) - 1
                if resp.status_code not in (400, 422) or last:
                    break
    except httpx.HTTPError as exc:
        return (
            f"ERROR: could not reach the scheduling service ({exc.__class__.__name__})."
        )

    if resp.status_code >= 400:
        return f"FAILED: {detail or f'status {resp.status_code}'}"

    try:
        body = resp.json()
    except ValueError:
        body = {}
    data = body.get("data") if isinstance(body, dict) else None
    start = (data or {}).get("start") if isinstance(data, dict) else None
    start = start or start_utc
    try:
        dt = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("UTC"))
        local = (
            dt.astimezone(ZoneInfo(cfg.timezone))
            .strftime("%A, %d %B %Y, %I:%M %p")
            .lstrip("0")
        )
    except ValueError:
        local = str(start)
    return (
        f"BOOKED: {local} ({cfg.timezone}), attendee {name}, "
        f"phone {phone}, email {email}."
    )
