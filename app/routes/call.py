"""
Seamless - Real-Time Call WebSocket Route.
Manages bidirectional audio streaming, live subtitle distribution,
latency telemetry, visual/speech emotion relay, WebRTC signaling, and PIN room access.
"""

import asyncio
import json
import logging
from typing import Dict, Optional

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status
from starlette.websockets import WebSocketState

from app.services.speech.config import AzureCredentials, get_language_profile
from app.services.speech.exceptions import ConfigurationError
from app.services.speech.session import CallSession

logger = logging.getLogger("seamless.routes.call")

router = APIRouter(prefix="/ws", tags=["voice-call"])


class CallRoom:
    """Manages participant connections, authentication, and CallSession coordination."""

    def __init__(
        self,
        room_id: str,
        credentials: AzureCredentials,
        pin: Optional[str] = None,
    ) -> None:
        self.room_id = room_id
        self.credentials = credentials
        self.pin: Optional[str] = pin.strip() if pin else None
        self.sockets: Dict[str, WebSocket] = {}  # language code -> participant socket
        self.latest_ver: Dict[str, dict] = {}    # Latest visual emotion state per language
        self.latest_ser: Dict[str, dict] = {}    # Latest speech emotion state per language
        self.session: Optional[CallSession] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.closed = False

    def verify_pin(self, candidate_pin: Optional[str]) -> bool:
        """
        Validates access against the established room PIN.
        - Returns True if the room was created without a PIN.
        - Returns False if the room has a PIN and candidate_pin does not match.
        """
        if not self.pin:
            return True
        if not candidate_pin:
            return False
        return candidate_pin.strip() == self.pin

    def start_session(
        self,
        loop: asyncio.AbstractEventLoop,
        language_a: str,
        language_b: str,
    ) -> None:
        """Initializes and starts the underlying dual-track CallSession."""
        self._loop = loop
        self.session = CallSession(
            session_id=self.room_id,
            credentials=self.credentials,
            language_a=language_a,
            language_b=language_b,
            on_transcript_event=self._dispatch_transcript,
            on_translation_event=self._dispatch_translation,
            on_audio_output_event=self._dispatch_audio_output,
            on_metrics_event=self._dispatch_metrics,
            on_ser_event=self._dispatch_ser,
            on_session_error=self._dispatch_error,
        )
        self.session.start()
        logger.info("CallSession started for room: %s", self.room_id)

    def peer_language(self, language: str) -> Optional[str]:
        """Returns the other participant's language when they have joined."""
        return next((peer for peer in self.sockets if peer != language), None)

    def stop_session(self) -> None:
        """Stops the underlying CallSession cleanly."""
        session = self.session
        self.session = None
        if session and session.is_active:
            try:
                session.stop(drain_timeout=3.0)
            finally:
                logger.info("CallSession stopped for room: %s", self.room_id)

    # -------------------------------------------------------------------------
    # Thread-Safe Event Forwarders (Session Worker Threads -> AsyncIO Sockets)
    # -------------------------------------------------------------------------

    def _dispatch_transcript(
        self, speaker_lang: str, target_lang: str, text: str, is_final: bool
    ) -> None:
        """Broadcasts live subtitles (partial/final) to all connected participants."""
        if not self._loop or self._loop.is_closed():
            return

        payload = {
            "type": "transcript",
            "speaker": speaker_lang,
            "target": target_lang,
            "text": text,
            "is_final": is_final,
        }
        asyncio.run_coroutine_threadsafe(self._broadcast_json(payload), self._loop)

    def _dispatch_translation(
        self, speaker_lang: str, target_lang: str, translated_text: str, latency: float
    ) -> None:
        """Broadcasts completed translation text to all connected participants."""
        if not self._loop or self._loop.is_closed():
            return

        payload = {
            "type": "translation",
            "speaker": speaker_lang,
            "target": target_lang,
            "text": translated_text,
            "latency_seconds": round(latency, 3),
        }
        asyncio.run_coroutine_threadsafe(self._broadcast_json(payload), self._loop)

    def _dispatch_metrics(
        self, speaker_lang: str, target_lang: str, metrics: dict
    ) -> None:
        """Logs and broadcasts per-utterance latency telemetry to connected participants."""
        if not self._loop or self._loop.is_closed():
            return

        payload = {
            "type": "latency_metrics",
            "speaker": speaker_lang,
            "target": target_lang,
            "metrics": metrics,
        }
        logger.info(
            "Pipeline Latency [%s -> %s]: E2E=%.1fms (MT=%.1fms | Queue=%.1fms | TTFA=%.1fms | TTS=%.1fms | ASR_Stream=%.1fms)",
            speaker_lang,
            target_lang,
            metrics.get("e2e_pipeline_ms", 0.0),
            metrics.get("translation_ms", 0.0),
            metrics.get("queue_wait_ms", 0.0),
            metrics.get("ttfa_ms", 0.0),
            metrics.get("tts_total_ms", 0.0),
            metrics.get("asr_stream_ms", 0.0),
        )
        asyncio.run_coroutine_threadsafe(self._broadcast_json(payload), self._loop)

    def _dispatch_ser(
        self, speaker_lang: str, target_lang: str, ser_data: dict
    ) -> None:
        """Stores, logs, and broadcasts per-utterance Speech Emotion Recognition results."""
        if not self._loop or self._loop.is_closed():
            return

        payload = {
            "type": "emotion_ser",
            "speaker": speaker_lang,
            "target": target_lang,
            "emotion": ser_data.get("emotion", "Neutral"),
            "confidence": ser_data.get("confidence", 0.5),
            "latency_ms": ser_data.get("latency_ms", 0.0),
            "features": ser_data.get("features", {}),
        }
        self.latest_ser[speaker_lang] = payload

        logger.info(
            "Speech Emotion [%s]: %s (conf=%.2f | %.2fms | F0=%.1fHz | RMS=%.4f)",
            speaker_lang,
            payload["emotion"],
            payload["confidence"],
            payload["latency_ms"],
            payload["features"].get("mean_f0_hz", 0.0),
            payload["features"].get("mean_rms", 0.0),
        )
        asyncio.run_coroutine_threadsafe(self._broadcast_json(payload), self._loop)

    def _dispatch_audio_output(self, recipient_lang: str, audio_bytes: bytes) -> None:
        """Sends synthesized linear PCM audio strictly to the receiving participant."""
        if not self._loop or self._loop.is_closed():
            return

        recipient_ws = self.sockets.get(recipient_lang)
        if recipient_ws:
            asyncio.run_coroutine_threadsafe(
                recipient_ws.send_bytes(audio_bytes), self._loop
            )

    def _dispatch_error(self, track_id: str, stage: str, exc: Exception) -> None:
        """Broadcasts pipeline error warnings to clients for UI diagnostics."""
        if not self._loop or self._loop.is_closed():
            return

        payload = {
            "type": "error",
            "track": track_id,
            "stage": stage,
            "message": str(exc),
        }
        asyncio.run_coroutine_threadsafe(self._broadcast_json(payload), self._loop)

    async def _broadcast_json(self, payload: dict) -> None:
        """Helper to send JSON to both participants if connected."""
        message = json.dumps(payload)
        for ws in list(self.sockets.values()):
            try:
                await ws.send_text(message)
            except Exception as exc:
                logger.debug("Failed to deliver JSON to websocket: %s", exc)


class RoomManager:
    """In-memory coordinator for active call rooms."""

    def __init__(self) -> None:
        self.rooms: Dict[str, CallRoom] = {}
        self.credentials: Optional[AzureCredentials] = None

    def get_or_create_room(self, room_id: str, pin: Optional[str] = None) -> CallRoom:
        if not self.credentials:
            self.credentials = AzureCredentials.from_env()

        if room_id not in self.rooms or self.rooms[room_id].closed:
            self.rooms[room_id] = CallRoom(room_id, self.credentials, pin=pin)
        return self.rooms[room_id]

    def cleanup_room(self, room_id: str, room: CallRoom) -> None:
        if self.rooms.get(room_id) is room and len(room.sockets) == 0:
            room.stop_session()
            del self.rooms[room_id]
            logger.info("Room [%s] destroyed and cleaned up.", room_id)


room_manager = RoomManager()


@router.websocket("/call/{room_id}")
async def websocket_call_endpoint(
    websocket: WebSocket,
    room_id: str,
    lang: str = Query("en"),
    pin: Optional[str] = Query(None),
) -> None:
    """
    Bidirectional streaming voice call endpoint with PIN and Seat Locking.
    - room_id: Unique room identifier (e.g. 'siddharth-anna')
    - lang: Participant language role ('en' or 'ru')
    - pin: Optional room passcode to prevent unauthorized access
    """
    language_code = lang.lower().strip()
    try:
        language_profile = get_language_profile(language_code)
    except ConfigurationError:
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Unsupported language. Choose one of the languages shown in the call page.",
        )
        return

    # Check or initialize room
    room = room_manager.get_or_create_room(room_id, pin=pin)

    # 1. PIN Verification
    if not room.verify_pin(pin):
        logger.warning(
            "Rejected connection to room [%s]: Invalid PIN provided.", room_id
        )
        await websocket.accept()
        await websocket.send_text(
            json.dumps({
                "type": "error",
                "message": "Authentication failed: Incorrect room PIN.",
            })
        )
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Incorrect room PIN.",
        )
        return

    # 2. Strict Seat Lock: Check if this role is already actively occupied
    existing_ws = room.sockets.get(language_code)
    if (
        existing_ws is not None
        and existing_ws.client_state == WebSocketState.CONNECTED
    ):
        logger.warning(
            "Rejected connection to room [%s]: Role [%s] is already occupied.",
            room_id, language_code,
        )
        await websocket.accept()
        await websocket.send_text(
            json.dumps({
                "type": "error",
                "message": (
                    f"A {language_profile.display_name} speaker has already joined "
                    "this room. Choose a different language."
                ),
            })
        )
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="This language seat is already occupied.",
        )
        return

    if len(room.sockets) >= 2:
        await websocket.accept()
        await websocket.send_text(
            json.dumps({
                "type": "error",
                "message": "This room already has two participants.",
            })
        )
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="This room is full.",
        )
        return

    # Accept the authorized participant
    await websocket.accept()
    if room.closed:
        await websocket.close(
            code=status.WS_1012_SERVICE_RESTART,
            reason="This call has ended. Please join again to start a new call.",
        )
        return
    room.sockets[language_code] = websocket
    logger.info(
        "Participant connected: Room [%s] speaking [%s]",
        room_id,
        language_code,
    )

    # Create the translation tracks only after both languages are known.
    loop = asyncio.get_running_loop()
    if (
        not room.closed
        and len(room.sockets) == 2
        and (not room.session or not room.session.is_active)
    ):
        language_a, language_b = room.sockets.keys()
        room.start_session(loop, language_a, language_b)

    # Send confirmation handshake
    await websocket.send_text(
        json.dumps({
            "type": "handshake",
            "room_id": room_id,
            "role": language_code,
            "language": language_profile.display_name,
            "status": "connected",
        })
    )

    # If both seats are now occupied, notify both participants that the peer is present
    opposing_role = room.peer_language(language_code)
    opposing_ws = room.sockets.get(opposing_role) if opposing_role else None
    if opposing_ws and opposing_ws.client_state == WebSocketState.CONNECTED:
        initiator_language = "en" if "en" in room.sockets else next(iter(room.sockets))
        await opposing_ws.send_text(json.dumps({
            "type": "peer_joined",
            "peer": language_code,
            "initiator": opposing_role == initiator_language,
        }))
        await websocket.send_text(json.dumps({
            "type": "peer_joined",
            "peer": opposing_role,
            "initiator": language_code == initiator_language,
        }))
        logger.info("Signaling both participants in room [%s] to initiate WebRTC.", room_id)

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                logger.info(
                    "Participant disconnected: Room [%s] Language [%s]",
                    room_id,
                    language_code,
                )
                break

            if "bytes" in message and message["bytes"]:
                if room.session and room.session.is_active:
                    room.session.push_audio(language_code, message["bytes"])

            elif "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                    msg_type = data.get("type")

                    if msg_type == "ping":
                        await websocket.send_text(json.dumps({"type": "pong"}))

                    elif msg_type == "emotion_ver":
                        ver_state = {
                            "type": "emotion_ver",
                            "speaker": language_code,
                            "emotion": str(data.get("emotion", "Neutral")),
                            "confidence": round(float(data.get("confidence", 0.0)), 2),
                        }
                        room.latest_ver[language_code] = ver_state
                        target_role = room.peer_language(language_code)
                        target_ws = room.sockets.get(target_role) if target_role else None
                        if target_ws and target_ws.client_state == WebSocketState.CONNECTED:
                            await target_ws.send_text(json.dumps(ver_state))

                    elif msg_type in ("webrtc_offer", "webrtc_answer", "webrtc_ice_candidate"):
                        # Target the opposing participant seat
                        target_role = room.peer_language(language_code)
                        target_ws = room.sockets.get(target_role) if target_role else None
                        if target_ws and target_ws.client_state == WebSocketState.CONNECTED:
                            # Forward signaling payload directly to the peer
                            await target_ws.send_text(message["text"])
                        else:
                            logger.debug(
                                "Dropped WebRTC signaling message [%s]: Peer [%s] not connected in room [%s].",
                                msg_type,
                                target_role,
                                room_id,
                            )

                except json.JSONDecodeError:
                    logger.warning(
                        "Received invalid JSON text frame from role [%s] in room [%s].",
                        language_code,
                        room_id,
                    )

    except WebSocketDisconnect:
        logger.info(
            "Participant disconnected: Room [%s] Language [%s]",
            room_id,
            language_code,
        )
    except Exception as exc:
        logger.error("Unexpected error in websocket loop: %s", exc)
    finally:
        removed_socket = False
        peer_sockets = []
        try:
            # A call ends for both participants when either participant leaves.
            if room.sockets.get(language_code) == websocket:
                    removed_socket = True
                    room.closed = True
                    peer_sockets = [
                        (peer_language, peer_ws)
                        for peer_language, peer_ws in room.sockets.items()
                        if peer_ws is not websocket
                    ]
                    room.sockets.clear()
                    room.latest_ver.clear()
                    room.latest_ser.clear()
        finally:
            try:
                    if removed_socket:
                        try:
                            room.stop_session()
                        except Exception:
                            logger.exception(
                                "Failed to stop speech session for room [%s].",
                                room_id,
                            )
                        for peer_language, peer_ws in peer_sockets:
                            if peer_ws.client_state == WebSocketState.CONNECTED:
                                try:
                                    await peer_ws.send_text(json.dumps({
                                        "type": "call_ended",
                                        "reason": "The other participant left the call.",
                                    }))
                                except Exception:
                                    logger.info(
                                        "Peer socket [%s] already disconnected from room [%s].",
                                        peer_language,
                                        room_id,
                                    )
                                try:
                                    await peer_ws.close(
                                        code=status.WS_1000_NORMAL_CLOSURE,
                                        reason="The other participant left the call.",
                                    )
                                except Exception:
                                    logger.debug(
                                        "Could not close peer socket [%s] in room [%s].",
                                        peer_language,
                                        room_id,
                                        exc_info=True,
                                    )
            finally:
                    room_manager.cleanup_room(room_id, room)