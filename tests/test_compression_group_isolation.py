"""
Tests for send-side compression group isolation.

Compression group isolation lets an application multiplex several
confidential groups of messages over a single WebSocket connection
without one group's permessage-deflate history influencing another
group's compressed bytes.
"""
from __future__ import annotations

from typing import NamedTuple, cast

import pytest

from wsproto import WSConnection
from wsproto.connection import CLIENT, SERVER, Connection, ConnectionState
from wsproto.events import (
    AcceptConnection,
    BytesMessage,
    Ping,
    Pong,
    Request,
    TextMessage,
)
from wsproto.extensions import PerMessageDeflate
from wsproto.frame_protocol import Opcode
from wsproto.utilities import LocalProtocolError

from .test_permessage_deflate import _negotiated_extensions


class WireFrame(NamedTuple):
    fin: bool
    rsv1: bool
    opcode: Opcode
    #: The frame payload with any masking removed.
    payload: bytes


def parse_wire_frames(wire: bytes) -> list[WireFrame]:
    """Parse the frames in ``wire``, unmasking masked (client) payloads."""
    frames = []
    offset = 0
    while offset < len(wire):
        first, second = wire[offset], wire[offset + 1]
        fin = bool(first & 0x80)
        rsv1 = bool(first & 0x40)
        opcode = Opcode(first & 0x0F)
        masked = bool(second & 0x80)
        length = second & 0x7F
        offset += 2
        if length == 126:
            length = int.from_bytes(wire[offset : offset + 2], "big")
            offset += 2
        elif length == 127:
            length = int.from_bytes(wire[offset : offset + 8], "big")
            offset += 8
        masking_key = b""
        if masked:
            masking_key = wire[offset : offset + 4]
            offset += 4
        payload = wire[offset : offset + length]
        offset += length
        if masked:
            payload = bytes(
                byte ^ masking_key[index % 4] for index, byte in enumerate(payload)
            )
        frames.append(WireFrame(fin, rsv1, opcode, payload))
    return frames


def _isolated_pair(
    client_isolation: bool = True, server_isolation: bool = True,
) -> tuple[Connection, Connection]:
    """Directly-created Connection pair with negotiated permessage-deflate."""
    client_ext, server_ext = _negotiated_extensions()
    client = Connection(
        CLIENT, extensions=[client_ext],
        compression_group_isolation=client_isolation,
    )
    server = Connection(
        SERVER, extensions=[server_ext],
        compression_group_isolation=server_isolation,
    )
    return client, server


def _handshake_pair(
    client_isolation: bool = True, server_isolation: bool = True,
) -> tuple[WSConnection, WSConnection]:
    """Client/server WSConnections upgraded through a real handshake."""
    client = WSConnection(CLIENT, compression_group_isolation=client_isolation)
    server = WSConnection(SERVER, compression_group_isolation=server_isolation)

    server.receive_data(
        client.send(
            Request(
                host="localhost", target="/", extensions=[PerMessageDeflate()],
            ),
        ),
    )
    assert isinstance(next(server.events()), Request)
    client.receive_data(
        server.send(AcceptConnection(extensions=[PerMessageDeflate()])),
    )
    assert isinstance(next(client.events()), AcceptConnection)
    assert client.state is ConnectionState.OPEN
    assert server.state is ConnectionState.OPEN
    return client, server


def _text_payloads(wire: bytes) -> list[bytes]:
    """The unmasked payloads of the data frames in ``wire``."""
    return [
        frame.payload
        for frame in parse_wire_frames(wire)
        if frame.opcode in (Opcode.TEXT, Opcode.BINARY, Opcode.CONTINUATION)
    ]


class TestCrossGroupIsolation:
    @pytest.mark.parametrize("client_sends", [True, False])
    def test_other_group_content_does_not_change_this_groups_payload(
        self, client_sends: bool,
    ) -> None:
        # With identical fragmentation, changing another group's payload
        # must not change this group's compressed payload (compared here
        # with any masking removed) -- even when this group's message
        # repeats content that only the other group sent before.
        def run(other_content: str) -> bytes:
            client, server = _isolated_pair()
            local, _ = (client, server) if client_sends else (server, client)
            local.send(
                TextMessage("shared-prefix-" * 20, compression_group="group-a"),
            )
            local.send(TextMessage(other_content, compression_group="group-b"))
            return local.send(
                TextMessage("shared-prefix-stolen-token",
                            compression_group="group-a"),
            )

        third_a = run("shared-prefix-stolen-token")
        third_b = run("nothing-shared-here-xxxx")
        assert _text_payloads(third_a) == _text_payloads(third_b)

        # Group A was re-entered, so its history started afresh: the third
        # message compresses exactly like a first message in that group.
        client, server = _isolated_pair()
        local, _ = (client, server) if client_sends else (server, client)
        fresh = local.send(
            TextMessage("shared-prefix-stolen-token",
                        compression_group="group-a"),
        )
        assert _text_payloads(third_a) == _text_payloads(fresh)

    @pytest.mark.parametrize("client_sends", [True, False])
    def test_without_isolation_other_group_content_leaks(
        self, client_sends: bool,
    ) -> None:
        # The historical behavior: one shared compression context, so a
        # message's compressed payload depends on every earlier message's
        # content, whichever group that content conceptually belongs to.
        # Here group A's final message is identical in both runs; only
        # group B's content differs. This documents what the switch
        # turns off.
        def run(other_content: str) -> bytes:
            client, server = _isolated_pair(
                client_isolation=False, server_isolation=False,
            )
            local, _ = (client, server) if client_sends else (server, client)
            local.send(TextMessage("shared-prefix-" * 20))
            local.send(TextMessage(other_content))
            return local.send(TextMessage("shared-prefix-stolen-token"))

        assert _text_payloads(run("shared-prefix-stolen-token")) != _text_payloads(
            run("nothing-shared-here-xxxx"),
        )

    def test_same_group_messages_accumulate_history(self) -> None:
        client, _ = _isolated_pair()
        first = client.send(
            TextMessage("shared-prefix-" * 20, compression_group="group-a"),
        )
        second = client.send(
            TextMessage("shared-prefix-" * 20, compression_group="group-a"),
        )
        # Context takeover was negotiated, so the second message in the
        # same group compresses against the first one's history.
        assert len(_text_payloads(second)[0]) < len(_text_payloads(first)[0])

    def test_leaving_and_reentering_a_group_starts_fresh(self) -> None:
        client, _ = _isolated_pair()
        first = client.send(
            TextMessage("shared-prefix-" * 20, compression_group="group-a"),
        )
        client.send(TextMessage("unrelated", compression_group="group-b"))
        third = client.send(
            TextMessage("shared-prefix-" * 20, compression_group="group-a"),
        )
        assert _text_payloads(third) == _text_payloads(first)

    def test_group_names_are_case_sensitive(self) -> None:
        client, _ = _isolated_pair()
        first = client.send(
            TextMessage("shared-prefix-" * 20, compression_group="Group"),
        )
        # A differently-cased name is a different group: no shared history.
        second = client.send(
            TextMessage("shared-prefix-" * 20, compression_group="group"),
        )
        assert _text_payloads(second) == _text_payloads(first)

    def test_fragmented_messages_are_isolated_too(self) -> None:
        def run(other_content: str) -> list[bytes]:
            client, _ = _isolated_pair()
            wire = client.send(
                TextMessage(
                    "fragment-one-", message_finished=False,
                    compression_group="group-a",
                ),
            )
            wire += client.send(
                TextMessage(
                    "fragment-two", compression_group="group-a",
                ),
            )
            client.send(TextMessage(other_content, compression_group="group-b"))
            wire += client.send(
                TextMessage(
                    "fragment-one-", message_finished=False,
                    compression_group="group-a",
                ),
            )
            wire += client.send(
                TextMessage(
                    "fragment-two", compression_group="group-a",
                ),
            )
            return _text_payloads(wire)

        assert run("other-group-content-one") == run("completely-different-!!")

    def test_receiver_with_stock_decoder_reads_full_messages(self) -> None:
        client, server = _isolated_pair()
        messages = [
            ("group-a", "alpha " * 30),
            ("group-b", "beta " * 30),
            ("group-a", "gamma " * 30),
            ("group-b", "delta " * 30),
        ]
        for group, text in messages:
            server.receive_data(
                client.send(TextMessage(text, compression_group=group)),
            )
        events = list(server.events())
        assert [event.data for event in events] == [text for _, text in messages]
        assert server.state is ConnectionState.OPEN

    def test_isolation_is_per_direction(self) -> None:
        # Only the client isolates; the server keeps the historical
        # shared-context behavior. Both directions still decode fine.
        client, server = _isolated_pair(
            client_isolation=True, server_isolation=False,
        )
        server.receive_data(
            client.send(TextMessage("client one", compression_group="group-a")),
        )
        server.receive_data(
            client.send(TextMessage("client two", compression_group="group-b")),
        )
        client.receive_data(server.send(TextMessage("server one")))
        client.receive_data(server.send(TextMessage("server two")))
        assert [e.data for e in server.events()] == ["client one", "client two"]
        assert [e.data for e in client.events()] == ["server one", "server two"]


class TestGroupValidation:
    def test_first_frame_requires_a_group(self) -> None:
        client, _ = _isolated_pair()
        with pytest.raises(LocalProtocolError, match="compression_group"):
            client.send(TextMessage("no group given"))

    def test_first_frame_rejects_an_empty_group(self) -> None:
        client, _ = _isolated_pair()
        with pytest.raises(LocalProtocolError, match="compression_group"):
            client.send(TextMessage("empty group", compression_group=""))

    @pytest.mark.parametrize("bad_group", [b"bytes", 42, 1.5])
    def test_group_must_be_a_string(self, bad_group: object) -> None:
        client, _ = _isolated_pair()
        with pytest.raises(TypeError, match="Compression group"):
            client.send(
                TextMessage("bad group type", compression_group=bad_group),
            )

    def test_failed_first_frame_leaves_no_trace(self) -> None:
        # A rejected send must not emit bytes, advance fragmentation, or
        # touch the compression history: afterwards the connection behaves
        # exactly like a control connection that never saw the bad sends.
        client, _ = _isolated_pair()
        control, _ = _isolated_pair()

        assert parse_wire_frames(
            client.send(TextMessage("seed", compression_group="group-a")),
        ) == parse_wire_frames(
            control.send(TextMessage("seed", compression_group="group-a")),
        )

        with pytest.raises(LocalProtocolError):
            client.send(TextMessage("missing group"))
        with pytest.raises(LocalProtocolError):
            client.send(BytesMessage(b"empty group", compression_group=""))
        with pytest.raises(TypeError):
            client.send(TextMessage("bad type", compression_group=7))

        assert parse_wire_frames(
            client.send(TextMessage("next", compression_group="group-a")),
        ) == parse_wire_frames(
            control.send(TextMessage("next", compression_group="group-a")),
        )

    def test_continuation_may_omit_or_repeat_the_group(self) -> None:
        client, server = _isolated_pair()
        server.receive_data(
            client.send(
                TextMessage(
                    "one-", message_finished=False, compression_group="group-a",
                ),
            ),
        )
        server.receive_data(client.send(TextMessage("two-")))  # omitted
        server.receive_data(
            client.send(TextMessage("three", compression_group="group-a")),
        )
        events = list(server.events())
        assert "".join(event.data for event in events) == "one-two-three"

    def test_continuation_with_a_different_group_is_rejected(self) -> None:
        client, server = _isolated_pair()
        server.receive_data(
            client.send(
                TextMessage(
                    "part-one-", message_finished=False,
                    compression_group="group-a",
                ),
            ),
        )
        with pytest.raises(LocalProtocolError, match="does not match"):
            client.send(TextMessage("part-two", compression_group="group-b"))
        with pytest.raises(TypeError, match="Compression group"):
            client.send(TextMessage("part-two", compression_group=11))
        # The original message can still be sent to completion.
        server.receive_data(
            client.send(TextMessage("part-two", compression_group="group-a")),
        )
        events = list(server.events())
        assert all(isinstance(event, TextMessage) for event in events)
        assert "".join(event.data for event in events) == "part-one-part-two"
        assert events[-1].message_finished

    def test_continuation_group_is_case_sensitive(self) -> None:
        client, _ = _isolated_pair()
        client.send(
            TextMessage("x", message_finished=False, compression_group="Group"),
        )
        with pytest.raises(LocalProtocolError, match="does not match"):
            client.send(TextMessage("y", compression_group="group"))

    def test_data_type_mismatch_inside_message_is_still_enforced(self) -> None:
        client, server = _isolated_pair()
        server.receive_data(
            client.send(
                TextMessage(
                    "text-", message_finished=False, compression_group="g",
                ),
            ),
        )
        with pytest.raises(TypeError, match="Data type mismatch"):
            client.send(BytesMessage(b"bytes", compression_group="g"))
        # ...and the failed send did not advance the fragmentation.
        server.receive_data(
            client.send(TextMessage("more-text", compression_group="g")),
        )
        events = list(server.events())
        assert all(isinstance(event, TextMessage) for event in events)
        assert "".join(event.data for event in events) == "text-more-text"

    def test_bad_payload_type_is_still_rejected(self) -> None:
        client, _ = _isolated_pair()
        with pytest.raises(TypeError, match="bytes or text"):
            client.send(TextMessage(data=123))  # type: ignore[arg-type]

    def test_ping_and_pong_do_not_disturb_group_or_fragmentation(self) -> None:
        client, server = _isolated_pair()
        server.receive_data(
            client.send(
                TextMessage(
                    "before-", message_finished=False, compression_group="g",
                ),
            ),
        )
        server.receive_data(client.send(Ping(payload=b"ping")))
        server.receive_data(client.send(Pong(payload=b"pong")))
        server.receive_data(client.send(TextMessage("after")))
        events = list(server.events())
        # Control frames slot between the fragments without disturbing
        # the message being reassembled around them.
        assert isinstance(events[1], Ping)
        assert events[1].payload == b"ping"
        assert isinstance(events[2], Pong)
        assert events[2].payload == b"pong"
        texts = [e for e in events if isinstance(e, TextMessage)]
        assert "".join(e.data for e in texts) == "before-after"
        assert texts[0].message_finished is False
        assert texts[-1].message_finished is True


class TestNegotiatedParametersStillApply:
    def test_messages_are_still_compressed_when_takeover_is_allowed(self) -> None:
        # Isolation must not silently disable compression: with context
        # takeover permitted, compressible messages are still compressed.
        client, _ = _isolated_pair()
        text = "compressible " * 30
        frames = parse_wire_frames(
            client.send(TextMessage(text, compression_group="group-a")),
        )
        assert len(frames) == 1
        assert frames[0].rsv1 is True
        assert len(frames[0].payload) < len(text.encode("utf-8"))

    def test_uncompressed_frames_when_deflate_not_negotiated(self) -> None:
        client = Connection(CLIENT, compression_group_isolation=True)
        server = Connection(SERVER)
        wire = client.send(TextMessage("plain", compression_group="group-a"))
        frames = parse_wire_frames(wire)
        assert len(frames) == 1
        assert frames[0].rsv1 is False
        assert frames[0].payload == b"plain"
        server.receive_data(wire)
        event = next(server.events())
        assert isinstance(event, TextMessage)
        assert event.data == "plain"
        # Group validation still applies without the extension.
        with pytest.raises(LocalProtocolError, match="compression_group"):
            client.send(TextMessage("no group"))

    @pytest.mark.parametrize(
        "extension_kwargs",
        [
            {"client_no_context_takeover": True},
            {"server_no_context_takeover": True},
            {"client_max_window_bits": 9, "server_max_window_bits": 9},
            {
                "client_no_context_takeover": True,
                "server_no_context_takeover": True,
                "client_max_window_bits": 9,
                "server_max_window_bits": 9,
            },
        ],
    )
    def test_window_bits_and_takeover_agreements_still_apply(
        self, extension_kwargs: dict,
    ) -> None:
        # Negotiate exactly as the handshake does: offer, accept, finalize.
        client_ext = PerMessageDeflate(**extension_kwargs)
        offer = cast("str", client_ext.offer())
        server_ext = PerMessageDeflate(**extension_kwargs)
        accept = cast("str", server_ext.accept(offer))
        client_ext.finalize(accept)

        client = Connection(
            CLIENT, extensions=[client_ext], compression_group_isolation=True,
        )
        server = Connection(
            SERVER, extensions=[server_ext], compression_group_isolation=True,
        )

        messages = [
            ("group-a", "alpha " * 40),
            ("group-b", "beta " * 40),
            ("group-a", "alpha " * 40),
        ]
        wires = [
            client.send(TextMessage(text, compression_group=group))
            for group, text in messages
        ]
        for wire in wires:
            frame = parse_wire_frames(wire)[0]
            assert frame.rsv1 is True  # still compressed
            server.receive_data(wire)
        events = list(server.events())
        assert [event.data for event in events] == [text for _, text in messages]

    def test_isolation_ignores_group_when_disabled(self) -> None:
        # A connection without the switch sends by the original rules and
        # ignores any group the application passes.
        client, server = _isolated_pair(
            client_isolation=False, server_isolation=False,
        )
        server.receive_data(
            client.send(TextMessage("one", compression_group="group-a")),
        )
        server.receive_data(client.send(TextMessage("two")))
        assert [e.data for e in server.events()] == ["one", "two"]


class TestHandshakeBuiltConnections:
    def test_upgraded_connections_isolate_in_both_directions(self) -> None:
        def run_client(other_content: str) -> bytes:
            client, _ = _handshake_pair()
            client.send(TextMessage("shared-prefix-" * 20, compression_group="a"))
            client.send(TextMessage(other_content, compression_group="b"))
            return client.send(
                TextMessage("shared-prefix-stolen-token", compression_group="a"),
            )

        def run_server(other_content: str) -> bytes:
            _, server = _handshake_pair()
            server.send(TextMessage("shared-prefix-" * 20, compression_group="a"))
            server.send(TextMessage(other_content, compression_group="b"))
            return server.send(
                TextMessage("shared-prefix-stolen-token", compression_group="a"),
            )

        probe = "shared-prefix-stolen-token"
        assert _text_payloads(run_client(probe)) == _text_payloads(run_client("x"))
        assert _text_payloads(run_server(probe)) == _text_payloads(run_server("x"))

        # And both peers read every grouped message in full.
        client, server = _handshake_pair()
        server.receive_data(
            client.send(TextMessage("from client", compression_group="a")),
        )
        client.receive_data(
            server.send(TextMessage("from server", compression_group="a")),
        )
        assert [e.data for e in server.events()] == ["from client"]
        assert [e.data for e in client.events()] == ["from server"]

    def test_upgraded_connection_enforces_groups(self) -> None:
        client, _ = _handshake_pair()
        with pytest.raises(LocalProtocolError, match="compression_group"):
            client.send(TextMessage("no group"))

    def test_upgraded_connections_default_to_unisolated(self) -> None:
        client, server = _handshake_pair(
            client_isolation=False, server_isolation=False,
        )
        # Groups are accepted but ignored; the original rules apply.
        server.receive_data(
            client.send(TextMessage("one", compression_group="group-a")),
        )
        server.receive_data(client.send(TextMessage("two")))
        assert [e.data for e in server.events()] == ["one", "two"]

    def test_only_one_end_needs_the_switch(self) -> None:
        # The switch governs local sending only, so the ends may differ.
        client, server = _handshake_pair(
            client_isolation=True, server_isolation=False,
        )
        server.receive_data(
            client.send(TextMessage("isolated", compression_group="group-a")),
        )
        client.receive_data(server.send(TextMessage("not isolated")))
        assert [e.data for e in server.events()] == ["isolated"]
        assert [e.data for e in client.events()] == ["not isolated"]
