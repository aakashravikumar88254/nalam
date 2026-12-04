"""Outbound notifications (SMS / WhatsApp / phone call).

No provider is wired yet, so SimulatedNotifier only logs. Every notification is still stored in the
`notifications` table, so the dashboard shows exactly what would have been sent and to whom.
Swap in an Exotel/Twilio implementation later without touching the escalation logic.
"""

import logging
from typing import Protocol

from app.models import NotifyChannel, NotifyStatus

log = logging.getLogger("notifier")


class Notifier(Protocol):
    async def send(self, channel: NotifyChannel, name: str, phone: str, body: str) -> NotifyStatus: ...


class SimulatedNotifier:
    async def send(self, channel: NotifyChannel, name: str, phone: str, body: str) -> NotifyStatus:
        log.warning("[SIMULATED %s] to %s (%s): %s", channel.value.upper(), name, phone, body)
        return NotifyStatus.simulated


notifier: Notifier = SimulatedNotifier()
