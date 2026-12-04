"""Database schema (PostgreSQL).

Design rules:
- Medical records are never edited in place: prescriptions and doctor rules are versioned
  (end_date / is_active), so we can always answer "what was the patient told on date X?".
- Every vital, symptom and alert points back to the conversation it came from.
- Files (recordings, photos) live in object storage; only their URL/key is stored here.
- All times are timestamptz (stored UTC, shown in IST).
"""

import enum
import uuid
from datetime import date, datetime, time

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def str_enum(e: type[enum.Enum]) -> Enum:
    """Store enums as VARCHAR + CHECK constraint (easy to extend, still validated by the DB)."""
    return Enum(e, native_enum=False, create_constraint=True, length=24, values_callable=lambda x: [m.value for m in x])


def pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


# ---------- enums ----------

class Language(str, enum.Enum):
    tamil = "ta"
    english = "en"
    hindi = "hi"
    telugu = "te"


class RiskLevel(str, enum.Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Channel(str, enum.Enum):
    voice_outbound = "voice_outbound"  # daily check-in call
    voice_inbound = "voice_inbound"    # patient hotline
    chat = "chat"                      # web chat


class ConversationStatus(str, enum.Enum):
    scheduled = "scheduled"
    in_progress = "in_progress"
    completed = "completed"
    no_answer = "no_answer"
    failed = "failed"


class Role(str, enum.Enum):
    patient = "patient"
    agent = "agent"
    system = "system"


class VitalStatus(str, enum.Enum):
    normal = "normal"
    above_target = "above_target"
    below_target = "below_target"
    low = "low"
    high = "high"
    critical_low = "critical_low"
    critical_high = "critical_high"


class Source(str, enum.Enum):
    voice = "voice"
    chat = "chat"
    manual = "manual"


class DoseSlot(str, enum.Enum):
    morning = "morning"
    afternoon = "afternoon"
    night = "night"


class FoodRelation(str, enum.Enum):
    before_food = "before_food"
    after_food = "after_food"
    with_food = "with_food"
    any = "any"


class Severity(str, enum.Enum):
    mild = "mild"
    moderate = "moderate"
    severe = "severe"


class SymptomStatus(str, enum.Enum):
    open = "open"        # still bothering the patient: asked about on the next call
    better = "better"    # improving: asked about once more
    gone = "gone"        # resolved


class AlertSource(str, enum.Enum):
    threshold = "threshold"        # vital outside doctor's limits (checked in Python)
    danger_words = "danger_words"  # danger sign heard in what the patient said
    anomaly = "anomaly"            # trend / baseline / adherence detection
    no_answer = "no_answer"        # patient unreachable
    agent = "agent"                # LLM chose to escalate (can only raise, never lower)


class AlertStatus(str, enum.Enum):
    open = "open"
    acknowledged = "acknowledged"
    resolved = "resolved"


class TicketStatus(str, enum.Enum):
    open = "open"
    answered = "answered"
    closed = "closed"


class NotifyChannel(str, enum.Enum):
    sms = "sms"
    whatsapp = "whatsapp"
    call = "call"


class NotifyStatus(str, enum.Enum):
    queued = "queued"
    sent = "sent"
    failed = "failed"
    simulated = "simulated"  # no provider configured yet: logged only


# ---------- tables ----------

class Doctor(Base):
    __tablename__ = "doctors"
    id: Mapped[uuid.UUID] = pk()
    name: Mapped[str] = mapped_column(String(120))
    phone: Mapped[str] = mapped_column(String(20))
    specialty: Mapped[str] = mapped_column(String(80))
    password_hash: Mapped[str | None] = mapped_column(String(200))   # dashboard login (api/auth.py)
    created_at: Mapped[datetime] = created_at()

    patients: Mapped[list["Patient"]] = relationship(back_populates="doctor")


class DoctorRules(Base):
    """Per-doctor thresholds, instructions and phrasing. Versioned: one active row per doctor."""

    __tablename__ = "doctor_rules"
    __table_args__ = (
        UniqueConstraint("doctor_id", "version"),
        Index("uq_doctor_rules_active", "doctor_id", unique=True, postgresql_where=text("is_active")),
    )
    id: Mapped[uuid.UUID] = pk()
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctors.id"))
    version: Mapped[int] = mapped_column(Integer, default=1)
    thresholds: Mapped[dict] = mapped_column(JSONB, default=dict)  # overrides safety.thresholds.DEFAULT_THRESHOLDS
    instructions: Mapped[str] = mapped_column(Text, default="")    # general advice the doctor allows the agent to repeat
    phrasing: Mapped[dict] = mapped_column(JSONB, default=dict)     # e.g. {"address_patient_as": "Amma/Appa", "tone": "..."}
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = created_at()


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[uuid.UUID] = pk()
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctors.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    phone: Mapped[str] = mapped_column(String(20), unique=True)  # identifies inbound callers instantly
    year_of_birth: Mapped[int] = mapped_column(SmallInteger)     # used for the identity check
    gender: Mapped[str | None] = mapped_column(String(10))
    language: Mapped[Language] = mapped_column(str_enum(Language), default=Language.tamil)
    conditions: Mapped[list[str]] = mapped_column(ARRAY(String(60)), default=list)
    call_window_start: Mapped[time] = mapped_column(Time, default=time(9, 0))
    call_window_end: Mapped[time] = mapped_column(Time, default=time(10, 30))
    risk_level: Mapped[RiskLevel] = mapped_column(str_enum(RiskLevel), default=RiskLevel.low)
    consent_given_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # how the bot adapts to this person (voice/adapt.py): {"hearing", "more_time", "cannot_measure": {kind: since}}
    adaptations: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = created_at()

    doctor: Mapped[Doctor] = relationship(back_populates="patients")
    family_contacts: Mapped[list["FamilyContact"]] = relationship(order_by="FamilyContact.priority")
    prescriptions: Mapped[list["Prescription"]] = relationship()


class FamilyContact(Base):
    __tablename__ = "family_contacts"
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    relation: Mapped[str] = mapped_column(String(40))
    phone: Mapped[str] = mapped_column(String(20))
    priority: Mapped[int] = mapped_column(SmallInteger, default=1)  # 1 = call first
    password_hash: Mapped[str | None] = mapped_column(String(200))   # family page login (api/family.py)


class Prescription(Base):
    """Never updated in place: a dose change ends this row (end_date, is_active=false) and adds a new one."""

    __tablename__ = "prescriptions"
    __table_args__ = (Index("ix_prescriptions_active", "patient_id", postgresql_where=text("is_active")),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    prescribed_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctors.id"))
    drug: Mapped[str] = mapped_column(String(120))           # always in English, e.g. "Metformin"
    dose: Mapped[str] = mapped_column(String(60))            # e.g. "500 mg, 1 tablet"
    slots: Mapped[list[str]] = mapped_column(ARRAY(String(12)))  # DoseSlot values
    food_relation: Mapped[FoodRelation] = mapped_column(str_enum(FoodRelation), default=FoodRelation.after_food)
    tablet_description: Mapped[str] = mapped_column(String(120), default="")  # "white round tablet"
    purpose: Mapped[str] = mapped_column(String(120), default="")             # "for sugar"
    instructions: Mapped[str] = mapped_column(Text, default="")
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = created_at()


class Conversation(Base):
    """One phone call (outbound / inbound) or one chat session."""

    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_patient_started", "patient_id", text("started_at DESC")),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    channel: Mapped[Channel] = mapped_column(str_enum(Channel))
    status: Mapped[ConversationStatus] = mapped_column(str_enum(ConversationStatus), default=ConversationStatus.in_progress)
    language: Mapped[str | None] = mapped_column(String(10))
    identity_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    attempt: Mapped[int] = mapped_column(SmallInteger, default=1)  # retry number for outbound calls
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    provider_call_id: Mapped[str | None] = mapped_column(String(80))  # Exotel CallSid
    recording_url: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)
    extracted: Mapped[dict | None] = mapped_column(JSONB)  # structured output of the post-call job
    risk_level: Mapped[RiskLevel | None] = mapped_column(str_enum(RiskLevel))
    # how the patient sounded (heard by the speech-to-speech bot): [{"signs": [...], "heard": "...", "at": iso, "kind"}]
    voice_notes: Mapped[list | None] = mapped_column(JSONB)
    # answers to the doctor's care-plan questions: [{"id", "ask", "answer", "concern", "at"}]
    care_answers: Mapped[list | None] = mapped_column(JSONB)

    messages: Mapped[list["Message"]] = relationship(order_by="Message.created_at")


class Message(Base):
    """One turn in a conversation (what the patient said / what the agent said)."""

    __tablename__ = "messages"
    __table_args__ = (Index("ix_messages_conversation_created", "conversation_id", "created_at"),)
    id: Mapped[uuid.UUID] = pk()
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[Role] = mapped_column(str_enum(Role))
    text: Mapped[str] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(String(10))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.clock_timestamp())


class Reading(Base):
    """Any measured number from the patient's care plan: BP, sugar, weight, oxygen, temperature, pain score ...
    `values` holds the plan's fields, e.g. {"systolic": 130, "diastolic": 84} or {"value": 72.5}."""

    __tablename__ = "readings"
    __table_args__ = (
        CheckConstraint("level BETWEEN 0 AND 3", name="reading_level_range"),
        Index("ix_readings_patient_measured", "patient_id", text("measured_at DESC")),
    )
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    kind: Mapped[str] = mapped_column(String(40))            # care-plan reading kind: "bp", "sugar", "weight" ...
    values: Mapped[dict] = mapped_column(JSONB)
    unit: Mapped[str] = mapped_column(String(20), default="")
    context: Mapped[str | None] = mapped_column(String(30))   # e.g. fasting / post_meal for sugar
    status: Mapped[VitalStatus] = mapped_column(str_enum(VitalStatus))
    level: Mapped[int] = mapped_column(SmallInteger, default=0)
    source: Mapped[Source] = mapped_column(str_enum(Source))
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at()


class CareTeam(Base):
    """Other doctors treating this patient besides the main one (patients.doctor_id). They see the whole patient in
    the dashboard but change only their own prescriptions; alerts and the care plan stay with the main doctor."""

    __tablename__ = "care_team"
    __table_args__ = (UniqueConstraint("patient_id", "doctor_id"),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("doctors.id", ondelete="CASCADE"), index=True)
    treats: Mapped[str] = mapped_column(String(120), default="")   # e.g. "Hypertension"
    created_at: Mapped[datetime] = created_at()


class CarePlan(Base):
    """What to check for this patient (app/care_plans): readings with limits, warning signs, extra questions, how to
    talk with them. Versioned like prescriptions: one active row per patient. No row = built from their conditions."""

    __tablename__ = "care_plans"
    __table_args__ = (
        UniqueConstraint("patient_id", "version"),
        Index("uq_care_plans_active", "patient_id", unique=True, postgresql_where=text("is_active")),
    )
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer, default=1)
    plan: Mapped[dict] = mapped_column(JSONB)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("doctors.id"))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = created_at()


class MedicationLog(Base):
    """Adherence: did the patient take a given dose on a given day."""

    __tablename__ = "medication_logs"
    __table_args__ = (UniqueConstraint("prescription_id", "log_date", "slot"),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    prescription_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("prescriptions.id", ondelete="CASCADE"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    log_date: Mapped[date] = mapped_column(Date)
    slot: Mapped[DoseSlot] = mapped_column(str_enum(DoseSlot))
    taken: Mapped[bool] = mapped_column(Boolean)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at()


class Symptom(Base):
    __tablename__ = "symptoms"
    __table_args__ = (Index("ix_symptoms_patient_reported", "patient_id", text("reported_at DESC")),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    description: Mapped[str] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(String(40))  # danger-word category if matched
    severity: Mapped[Severity] = mapped_column(str_enum(Severity))
    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Follow-up, like a nurse: an open symptom is asked about on the next call until it is gone.
    status: Mapped[SymptomStatus] = mapped_column(str_enum(SymptomStatus), default=SymptomStatus.open)
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    assessment: Mapped[dict] = mapped_column(JSONB, default=dict)  # nurse-style questions + answers + code's outcome (SBAR)


class CareNote(Base):
    """What a nurse would remember about the person: 'lives alone', 'daughter takes the readings', 'no weighing scale'.
    Written after each call (summarizer) or by the doctor; shown to the agent on later calls. The doctor can remove any."""

    __tablename__ = "care_notes"
    __table_args__ = (Index("ix_care_notes_patient_active", "patient_id", postgresql_where=text("is_active")),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    note: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(20), default="call")   # "call" | "doctor"
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = created_at()


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint("level BETWEEN 1 AND 3", name="alert_level_range"),
        Index("ix_alerts_open", "patient_id", "level", postgresql_where=text("status = 'open'")),
    )
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    level: Mapped[int] = mapped_column(SmallInteger)  # 1 = daily report, 2 = SMS doctor now, 3 = family + 108 + doctor
    reason: Mapped[str] = mapped_column(Text)
    source: Mapped[AlertSource] = mapped_column(str_enum(AlertSource))
    dedupe_key: Mapped[str] = mapped_column(String(120))  # stops the same alert firing repeatedly
    details: Mapped[dict] = mapped_column(JSONB, default=dict)
    status: Mapped[AlertStatus] = mapped_column(str_enum(AlertStatus), default=AlertStatus.open)
    acknowledged_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("doctors.id"))
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at()


class Ticket(Base):
    """A question the agent was not allowed to answer; waits for the doctor."""

    __tablename__ = "tickets"
    __table_args__ = (Index("ix_tickets_open", "patient_id", postgresql_where=text("status = 'open'")),)
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    question: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(String(60), default="outside_prescription")
    status: Mapped[TicketStatus] = mapped_column(str_enum(TicketStatus), default=TicketStatus.open)
    doctor_reply: Mapped[str | None] = mapped_column(Text)
    reply_told_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # the agent passed the reply on
    answered_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("doctors.id"))
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at()


class Notification(Base):
    """Every SMS / WhatsApp / call we send (or would send), for audit and the dashboard."""

    __tablename__ = "notifications"
    id: Mapped[uuid.UUID] = pk()
    alert_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("alerts.id", ondelete="SET NULL"), index=True)
    channel: Mapped[NotifyChannel] = mapped_column(str_enum(NotifyChannel))
    recipient_name: Mapped[str] = mapped_column(String(120))
    recipient_phone: Mapped[str] = mapped_column(String(20))
    body: Mapped[str] = mapped_column(Text)
    status: Mapped[NotifyStatus] = mapped_column(str_enum(NotifyStatus))
    created_at: Mapped[datetime] = created_at()


class Consent(Base):
    __tablename__ = "consents"
    id: Mapped[uuid.UUID] = pk()
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    kind: Mapped[str] = mapped_column(String(40))  # "call_recording_and_data"
    given: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = created_at()


class AuditLog(Base):
    """Who looked at or changed what. Required for health data."""

    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(120))   # "doctor:<id>", "agent", "system"
    action: Mapped[str] = mapped_column(String(60))   # "view_patient", "ack_alert", ...
    entity: Mapped[str] = mapped_column(String(40))
    entity_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = created_at()
