from __future__ import annotations

import os

import pytest

from wsproto.connection import CLIENT, SERVER, Connection, ConnectionState
from wsproto.events import (
    BytesMessage,
    CloseConnection,
    Ping,
    Pong,
    Request,
    TextMessage,
)
from wsproto.frame_protocol import CloseReason
from wsproto.utilities import LocalProtocolError

from .helpers import FakeExtension


def _masked_client_text_frame(payload: bytes) -> bytes:
    """Build a masked client TEXT frame, as server-side connections require."""
    masking_key = os.urandom(4)
    masked = bytes(
        byte ^ masking_key[index % 4] for index, byte in enumerate(payload)
    )
    return b"\x81" + bytes([0x80 | len(payload)]) + masking_key + masked


@pytest.mark.parametrize("client_sends", [True, False])
@pytest.mark.parametrize("final", [True, False])
def test_send_message(client_sends: bool, final: bool) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    if client_sends:
        local = client
        remote = server
    else:
        local = server
        remote = client

    data = b"x" * 23
    remote.receive_data(local.send(BytesMessage(data=data, message_finished=final)))
    event = next(remote.events())
    assert isinstance(event, BytesMessage)
    assert event.data == data
    assert event.message_finished is final


@pytest.mark.parametrize("client_sends", [True, False])
@pytest.mark.parametrize(
    "code, reason",
    [(CloseReason.NORMAL_CLOSURE, "bye"), (CloseReason.GOING_AWAY, "👋👋")],
)
def test_closure(client_sends: bool, code: CloseReason, reason: str) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    if client_sends:
        local = client
        remote = server
    else:
        local = server
        remote = client

    remote.receive_data(local.send(CloseConnection(code=code, reason=reason)))
    event = next(remote.events())
    assert isinstance(event, CloseConnection)
    assert event.code is code
    assert event.reason == reason

    assert remote.state is ConnectionState.REMOTE_CLOSING
    assert local.state is ConnectionState.LOCAL_CLOSING

    local.receive_data(remote.send(event.response()))
    event = next(local.events())
    assert isinstance(event, CloseConnection)
    assert event.code is code
    assert event.reason == reason

    assert remote.state is ConnectionState.CLOSED  # type: ignore[comparison-overlap]
    assert local.state is ConnectionState.CLOSED

    with pytest.raises(LocalProtocolError):
        local.receive_data(b"foobar")


def test_abnormal_closure() -> None:
    client = Connection(CLIENT)
    client.receive_data(None)
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code is CloseReason.ABNORMAL_CLOSURE
    assert client.state is ConnectionState.CLOSED


def test_close_whilst_closing() -> None:
    client = Connection(CLIENT)
    client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))
    with pytest.raises(LocalProtocolError):
        client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))


def test_send_after_close() -> None:
    client = Connection(CLIENT)
    client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))
    with pytest.raises(LocalProtocolError):
        client.send(TextMessage(data="", message_finished=True))


@pytest.mark.parametrize("client_sends", [True, False])
def test_ping_pong(client_sends: bool) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    if client_sends:
        local = client
        remote = server
    else:
        local = server
        remote = client

    payload = b"x" * 23
    remote.receive_data(local.send(Ping(payload=payload)))
    event = next(remote.events())
    assert isinstance(event, Ping)
    assert event.payload == payload

    local.receive_data(remote.send(event.response()))
    event = next(local.events())
    assert isinstance(event, Pong)
    assert event.payload == payload


def test_unsolicited_pong() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    payload = b"x" * 23
    server.receive_data(client.send(Pong(payload=payload)))
    event = next(server.events())
    assert isinstance(event, Pong)
    assert event.payload == payload


@pytest.mark.parametrize("split_message", [True, False])
def test_data(split_message: bool) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    data = "ƒñö®∂😎"
    server.receive_data(
        client.send(TextMessage(data=data, message_finished=not split_message)),
    )
    event = next(server.events())
    assert isinstance(event, TextMessage)
    assert event.message_finished is not split_message


def test_frame_protocol_gets_fed_garbage() -> None:
    client = Connection(CLIENT)

    payload = b"x" * 23
    frame = b"\x09" + bytearray([len(payload)]) + payload

    client.receive_data(frame)
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code == CloseReason.PROTOCOL_ERROR


def test_send_invalid_event() -> None:
    client = Connection(CLIENT)
    with pytest.raises(LocalProtocolError):
        client.send(Request(target="/", host="wsproto"))


def test_receive_data_when_closed() -> None:
    client = Connection(CLIENT)
    client._state = ConnectionState.CLOSED
    with pytest.raises(LocalProtocolError):
        client.receive_data(b"something")


class TestMaxMessageSize:
    @pytest.fixture
    def pair(self) -> tuple[Connection, Connection]:
        sender = Connection(CLIENT)
        receiver = Connection(SERVER, max_message_size=10)
        return sender, receiver

    def test_invalid_limit_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_message_size"):
            Connection(SERVER, max_message_size=-1)
        for invalid in (1.5, "100"):
            with pytest.raises(ValueError, match="max_message_size"):
                Connection(SERVER, max_message_size=invalid)  # type: ignore[arg-type]

    def test_no_limit_keeps_default_behavior(self) -> None:
        sender = Connection(CLIENT)
        receiver = Connection(SERVER)
        payload = b"x" * 100000
        receiver.receive_data(sender.send(BytesMessage(payload)))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], BytesMessage)
        assert events[0].data == payload
        assert receiver.state is ConnectionState.OPEN

    def test_limit_attribute_is_optional_and_defaults_to_none(self) -> None:
        assert Connection(SERVER)._proto.max_message_size is None
        assert Connection(SERVER, max_message_size=10)._proto.max_message_size == 10

    @pytest.mark.parametrize("message_type", [BytesMessage, TextMessage])
    def test_message_under_limit_is_delivered(
        self, pair: tuple[Connection, Connection], message_type: type,
    ) -> None:
        sender, receiver = pair
        payload = b"abc" if message_type is BytesMessage else "abc"
        receiver.receive_data(sender.send(message_type(payload)))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], message_type)
        assert events[0].data == payload
        assert receiver.state is ConnectionState.OPEN

    @pytest.mark.parametrize("message_type", [BytesMessage, TextMessage])
    def test_message_exactly_at_limit_is_accepted(
        self, pair: tuple[Connection, Connection], message_type: type,
    ) -> None:
        sender, receiver = pair
        payload = b"x" * 10 if message_type is BytesMessage else "x" * 10
        receiver.receive_data(sender.send(message_type(payload)))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], message_type)
        assert receiver.state is ConnectionState.OPEN

    @pytest.mark.parametrize("message_type", [BytesMessage, TextMessage])
    def test_message_over_limit_closes_with_1009(
        self, pair: tuple[Connection, Connection], message_type: type,
    ) -> None:
        sender, receiver = pair
        payload = b"x" * 11 if message_type is BytesMessage else "x" * 11
        receiver.receive_data(sender.send(message_type(payload)))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.MESSAGE_TOO_BIG
        assert receiver.state is ConnectionState.REMOTE_CLOSING

    def test_text_limit_counts_encoded_bytes(self) -> None:
        # Each "∂" is three UTF-8 bytes: two characters need six bytes.
        sender = Connection(CLIENT)
        receiver = Connection(SERVER, max_message_size=5)
        receiver.receive_data(sender.send(TextMessage("∂∂")))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.MESSAGE_TOO_BIG

    def test_limit_accumulates_across_fragments(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        receiver.receive_data(
            sender.send(BytesMessage(b"aaaaa", message_finished=False)),
        )
        first = list(receiver.events())
        assert len(first) == 1
        assert isinstance(first[0], BytesMessage)
        assert not first[0].message_finished
        assert receiver.state is ConnectionState.OPEN

        receiver.receive_data(
            sender.send(BytesMessage(b"bbbbbb", message_finished=True)),
        )
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.MESSAGE_TOO_BIG
        assert receiver.state is ConnectionState.REMOTE_CLOSING

    def test_fragmented_message_at_limit_is_accepted(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        receiver.receive_data(
            sender.send(BytesMessage(b"aaaaa", message_finished=False)),
        )
        list(receiver.events())
        receiver.receive_data(
            sender.send(BytesMessage(b"bbbbb", message_finished=True)),
        )
        events = list(receiver.events())
        assert all(isinstance(event, BytesMessage) for event in events)
        assert receiver.state is ConnectionState.OPEN

    def test_control_frames_do_not_count_towards_the_limit(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        receiver.receive_data(sender.send(Ping(payload=b"p" * 100)))
        receiver.receive_data(sender.send(BytesMessage(b"x" * 10)))
        events = list(receiver.events())
        assert isinstance(events[0], Ping)
        assert isinstance(events[1], BytesMessage)
        assert receiver.state is ConnectionState.OPEN

    def test_close_event_is_emitted_only_once(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        receiver.receive_data(sender.send(BytesMessage(b"x" * 11)))
        first_pass = list(receiver.events())
        assert len(first_pass) == 1
        assert isinstance(first_pass[0], CloseConnection)

        # Re-entering events() must not emit the close (or anything) again.
        assert list(receiver.events()) == []

    def test_later_bytes_produce_no_further_events(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        receiver.receive_data(sender.send(BytesMessage(b"x" * 11)))
        assert isinstance(next(receiver.events()), CloseConnection)

        # Neither data frames nor a close frame survive the fatal error.
        receiver.receive_data(sender.send(BytesMessage(b"small")))
        receiver.receive_data(
            sender.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE)),
        )
        assert list(receiver.events()) == []
        assert receiver.state is ConnectionState.REMOTE_CLOSING

    def test_complete_messages_before_the_fatal_one_are_delivered_once(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        batch = (
            sender.send(BytesMessage(b"ab"))
            + sender.send(BytesMessage(b"x" * 11))
            + sender.send(BytesMessage(b"cd"))
        )
        receiver.receive_data(batch)
        events = list(receiver.events())
        assert len(events) == 2
        assert isinstance(events[0], BytesMessage)
        assert events[0].data == b"ab"
        assert isinstance(events[1], CloseConnection)
        assert events[1].code is CloseReason.MESSAGE_TOO_BIG
        # A second drain yields nothing: no loss and no duplication.
        assert list(receiver.events()) == []

    def test_limit_enforced_when_bytes_are_fed_in_small_chunks(
        self, pair: tuple[Connection, Connection],
    ) -> None:
        sender, receiver = pair
        wire = sender.send(BytesMessage(b"x" * 25))
        for index in range(0, len(wire), 3):
            receiver.receive_data(wire[index : index + 3])
        events = list(receiver.events())
        delivered = sum(
            len(event.data)
            for event in events
            if isinstance(event, BytesMessage)
        )
        assert delivered <= 10
        assert isinstance(events[-1], CloseConnection)
        assert events[-1].code is CloseReason.MESSAGE_TOO_BIG

    def test_zero_limit_allows_only_empty_messages(self) -> None:
        sender = Connection(CLIENT)
        receiver = Connection(SERVER, max_message_size=0)

        receiver.receive_data(sender.send(BytesMessage(b"")))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], BytesMessage)
        assert events[0].data == b""

        receiver.receive_data(sender.send(BytesMessage(b"x")))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.MESSAGE_TOO_BIG

    def test_over_limit_in_trailing_data_is_detected_at_construction(self) -> None:
        sender = Connection(CLIENT)
        wire = sender.send(BytesMessage(b"x" * 11))
        receiver = Connection(SERVER, trailing_data=wire, max_message_size=10)
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.MESSAGE_TOO_BIG
        assert receiver.state is ConnectionState.REMOTE_CLOSING

    def test_close_response_completes_the_closing_handshake(self) -> None:
        sender = Connection(CLIENT)
        receiver = Connection(SERVER, max_message_size=5)
        receiver.receive_data(sender.send(BytesMessage(b"way too long")))
        close_event = next(receiver.events())
        assert isinstance(close_event, CloseConnection)
        assert receiver.state is ConnectionState.REMOTE_CLOSING

        # Answering the remote close completes the closing handshake.
        response = receiver.send(close_event.response())
        assert response[:1] == b"\x88"
        assert receiver.state is ConnectionState.CLOSED

    def test_over_limit_while_locally_closing_goes_straight_to_closed(self) -> None:
        sender = Connection(CLIENT)
        receiver = Connection(SERVER, max_message_size=5)
        receiver.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))
        assert receiver.state is ConnectionState.LOCAL_CLOSING

        receiver.receive_data(sender.send(BytesMessage(b"way too long")))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.MESSAGE_TOO_BIG
        assert receiver.state is ConnectionState.CLOSED


class TestFatalParseErrorsTerminate:
    def test_invalid_opcode_closes_with_1002_and_terminates(self) -> None:
        receiver = Connection(SERVER)
        receiver.receive_data(b"\x8e\x02xy")  # reserved/invalid opcode 0xE
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.PROTOCOL_ERROR
        assert receiver.state is ConnectionState.REMOTE_CLOSING
        assert list(receiver.events()) == []

    def test_invalid_utf8_closes_with_1007_and_terminates(self) -> None:
        receiver = Connection(SERVER)
        receiver.receive_data(_masked_client_text_frame(b"\xc3\x28"))
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.INVALID_FRAME_PAYLOAD_DATA
        assert receiver.state is ConnectionState.REMOTE_CLOSING

        # A subsequent, perfectly legal frame must not be buffered silently.
        sender = Connection(CLIENT)
        receiver.receive_data(sender.send(TextMessage("legal")))
        assert list(receiver.events()) == []
        assert receiver.state is ConnectionState.REMOTE_CLOSING

    def test_extension_header_error_terminates(self) -> None:
        class HeaderFailExtension(FakeExtension):
            def enabled(self) -> bool:
                return True

            def frame_inbound_header(  # type: ignore[override]
                self, proto: object, opcode: object, rsv: object, payload_length: int,
            ) -> CloseReason:
                return CloseReason.POLICY_VIOLATION

        receiver = Connection(SERVER, extensions=[HeaderFailExtension()])
        receiver.receive_data(b"\x81\x00")
        events = list(receiver.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is CloseReason.POLICY_VIOLATION
        assert receiver.state is ConnectionState.REMOTE_CLOSING

        sender = Connection(CLIENT)
        receiver.receive_data(sender.send(TextMessage("legal")))
        assert list(receiver.events()) == []
