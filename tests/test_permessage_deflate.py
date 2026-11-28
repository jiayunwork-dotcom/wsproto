from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Optional, cast

import pytest

from wsproto import extensions as wpext
from wsproto import frame_protocol as fp
from wsproto.connection import CLIENT, SERVER, Connection, ConnectionState
from wsproto.events import BytesMessage, CloseConnection, Ping, TextMessage

if TYPE_CHECKING:
    from typing import TypedDict

    class Params(TypedDict, total=False):
        client_no_context_takeover: bool
        client_max_window_bits: Optional[int]
        server_no_context_takeover: bool
        server_max_window_bits: Optional[int]

else:
    Params = dict


def _negotiated_extensions() -> tuple[wpext.PerMessageDeflate, wpext.PerMessageDeflate]:
    """A matching, enabled client/server permessage-deflate pair."""
    client_ext = wpext.PerMessageDeflate()
    offer = cast("str", client_ext.offer())
    client_ext.finalize(offer)

    server_ext = wpext.PerMessageDeflate()
    server_ext.accept(offer)
    return client_ext, server_ext


class _RecordingDecompressor:
    """Wraps a real decompressor and remembers the largest output chunk."""

    def __init__(self, real: zlib._Decompress) -> None:  # noqa
        self._real = real
        self.max_output_chunk = 0

    def decompress(self, data: bytes, max_length: int | None = None) -> bytes:
        if max_length is None:
            output = self._real.decompress(data)
        else:
            output = self._real.decompress(data, max_length)
        self.max_output_chunk = max(self.max_output_chunk, len(output))
        return output

    def flush(self) -> bytes:
        return self._real.flush()

    @property
    def unconsumed_tail(self) -> bytes:
        return self._real.unconsumed_tail

    @property
    def eof(self) -> bool:
        return self._real.eof


class TestPerMessageDeflate:
    parameter_sets: Sequence[Params] = [
        {
            "client_no_context_takeover": False,
            "client_max_window_bits": 15,
            "server_no_context_takeover": False,
            "server_max_window_bits": 15,
        },
        {
            "client_no_context_takeover": True,
            "client_max_window_bits": 9,
            "server_no_context_takeover": False,
            "server_max_window_bits": 15,
        },
        {
            "client_no_context_takeover": False,
            "client_max_window_bits": 15,
            "server_no_context_takeover": True,
            "server_max_window_bits": 9,
        },
        {
            "client_no_context_takeover": True,
            "client_max_window_bits": 9,
            "server_no_context_takeover": True,
            "server_max_window_bits": 9,
        },
        {"client_no_context_takeover": True, "server_max_window_bits": 9},
        {"server_no_context_takeover": True, "client_max_window_bits": 9},
        {"client_max_window_bits": None, "server_max_window_bits": None},
        {},
    ]

    def make_offer_string(self, params: Params) -> str:
        offer = ["permessage-deflate"]

        if "client_max_window_bits" in params:
            if params["client_max_window_bits"] is None:
                offer.append("client_max_window_bits")
            else:
                offer.append(
                    "client_max_window_bits=%d" % params["client_max_window_bits"],
                )
        if "server_max_window_bits" in params:
            if params["server_max_window_bits"] is None:
                offer.append("server_max_window_bits")
            else:
                offer.append(
                    "server_max_window_bits=%d" % params["server_max_window_bits"],
                )
        if params.get("client_no_context_takeover", False):
            offer.append("client_no_context_takeover")
        if params.get("server_no_context_takeover", False):
            offer.append("server_no_context_takeover")

        return "; ".join(offer)

    def compare_params_to_string(
        self, params: Params, ext: wpext.PerMessageDeflate, param_string: str,
    ) -> None:
        if "client_max_window_bits" in params:
            if params["client_max_window_bits"] is None:
                bits = ext.client_max_window_bits
            else:
                bits = params["client_max_window_bits"]
            assert "client_max_window_bits=%d" % bits in param_string
        if "server_max_window_bits" in params:
            if params["server_max_window_bits"] is None:
                bits = ext.server_max_window_bits
            else:
                bits = params["server_max_window_bits"]
            assert "server_max_window_bits=%d" % bits in param_string
        if params.get("client_no_context_takeover", False):
            assert "client_no_context_takeover" in param_string
        if params.get("server_no_context_takeover", False):
            assert "server_no_context_takeover" in param_string

    @pytest.mark.parametrize("params", parameter_sets)
    def test_offer(self, params: Params) -> None:
        ext = wpext.PerMessageDeflate(**params)
        offer = ext.offer()
        offer = cast("str", offer)

        self.compare_params_to_string(params, ext, offer)

    @pytest.mark.parametrize("params", parameter_sets)
    def test_finalize(self, params: Params) -> None:
        ext = wpext.PerMessageDeflate()
        assert not ext.enabled()

        if "client_max_window_bits" in params:
            if params["client_max_window_bits"] is None:
                del params["client_max_window_bits"]
        if "server_max_window_bits" in params:
            if params["server_max_window_bits"] is None:
                del params["server_max_window_bits"]
        offer = self.make_offer_string(params)
        ext.finalize(offer)

        if params.get("client_max_window_bits", None):
            assert ext.client_max_window_bits == params["client_max_window_bits"]
        if params.get("server_max_window_bits", None):
            assert ext.server_max_window_bits == params["server_max_window_bits"]
        assert ext.client_no_context_takeover is params.get(
            "client_no_context_takeover", False,
        )
        assert ext.server_no_context_takeover is params.get(
            "server_no_context_takeover", False,
        )

        assert ext.enabled()

    def test_finalize_ignores_rubbish(self) -> None:
        ext = wpext.PerMessageDeflate()
        assert not ext.enabled()

        ext.finalize("i am the lizard queen; worship me")

        assert ext.enabled()

    @pytest.mark.parametrize("params", parameter_sets)
    def test_accept(self, params: Params) -> None:
        ext = wpext.PerMessageDeflate()
        assert not ext.enabled()

        offer = self.make_offer_string(params)
        response = ext.accept(offer)
        response = cast("str", response)

        if ext.client_no_context_takeover:
            assert "client_no_context_takeover" in response
        if ext.server_no_context_takeover:
            assert "server_no_context_takeover" in response
        if "client_max_window_bits" in params:
            if params["client_max_window_bits"] is None:
                bits = ext.client_max_window_bits
            else:
                bits = params["client_max_window_bits"]
            assert ext.client_max_window_bits == bits
            assert "client_max_window_bits=%d" % bits in response
        if "server_max_window_bits" in params:
            if params["server_max_window_bits"] is None:
                bits = ext.server_max_window_bits
            else:
                bits = params["server_max_window_bits"]
            assert ext.server_max_window_bits == bits
            assert "server_max_window_bits=%d" % bits in response

    def test_accept_ignores_rubbish(self) -> None:
        ext = wpext.PerMessageDeflate()
        assert not ext.enabled()

        ext.accept("i am the lizard queen; worship me")

        assert ext.enabled()

    def test_inbound_uncompressed_control_frame(self) -> None:
        payload = b"x" * 23

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        result = ext.frame_inbound_header(
            proto, fp.Opcode.PING, fp.RsvBits(False, False, False), len(payload),
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1

        data = ext.frame_inbound_payload_data(proto, payload)
        assert data == payload

        assert ext.frame_inbound_complete(proto, True) is None

    def test_inbound_compressed_control_frame(self) -> None:
        payload = b"x" * 23

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        result = ext.frame_inbound_header(
            proto, fp.Opcode.PING, fp.RsvBits(True, False, False), len(payload),
        )
        assert result == fp.CloseReason.PROTOCOL_ERROR

    def test_inbound_compressed_continuation_frame(self) -> None:
        payload = b"x" * 23

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        result = ext.frame_inbound_header(
            proto, fp.Opcode.CONTINUATION, fp.RsvBits(True, False, False), len(payload),
        )
        assert result == fp.CloseReason.PROTOCOL_ERROR

    def test_inbound_uncompressed_data_frame(self) -> None:
        payload = b"x" * 23

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        result = ext.frame_inbound_header(
            proto, fp.Opcode.BINARY, fp.RsvBits(False, False, False), len(payload),
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1

        data = ext.frame_inbound_payload_data(proto, payload)
        assert data == payload

        assert ext.frame_inbound_complete(proto, True) is None

    @pytest.mark.parametrize("client", [True, False])
    def test_client_inbound_compressed_single_data_frame(self, client: bool) -> None:
        payload = b"x" * 23
        compressed_payload = b"\xaa\xa8\xc0\n\x00\x00"

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])

        result = ext.frame_inbound_header(
            proto,
            fp.Opcode.BINARY,
            fp.RsvBits(True, False, False),
            len(compressed_payload),
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1

        data = ext.frame_inbound_payload_data(proto, compressed_payload)
        assert isinstance(data, bytes)
        data2 = ext.frame_inbound_complete(proto, True)
        assert isinstance(data2, bytes)
        assert data + data2 == payload

    @pytest.mark.parametrize("client", [True, False])
    def test_client_inbound_compressed_multiple_data_frames(self, client: bool) -> None:
        payload = b"x" * 23
        compressed_payload = b"\xaa\xa8\xc0\n\x00\x00"
        split = 3
        data = b""

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])

        result = ext.frame_inbound_header(
            proto, fp.Opcode.BINARY, fp.RsvBits(True, False, False), split,
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1
        result2 = ext.frame_inbound_payload_data(proto, compressed_payload[:split])
        assert not isinstance(result2, fp.CloseReason)
        data += result2
        assert ext.frame_inbound_complete(proto, False) is None

        result3 = ext.frame_inbound_header(
            proto,
            fp.Opcode.CONTINUATION,
            fp.RsvBits(False, False, False),
            len(compressed_payload) - split,
        )
        assert isinstance(result3, fp.RsvBits)
        assert result3.rsv1
        result4 = ext.frame_inbound_payload_data(proto, compressed_payload[split:])
        assert not isinstance(result4, fp.CloseReason)
        data += result4

        result5 = ext.frame_inbound_complete(proto, True)
        assert isinstance(result5, bytes)
        data += result5

        assert data == payload

    @pytest.mark.parametrize("client", [True, False])
    def test_client_decompress_after_uncompressible_frame(self, client: bool) -> None:
        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])

        # A PING frame
        ext.frame_inbound_header(
            proto, fp.Opcode.PING, fp.RsvBits(False, False, False), 0,
        )
        result2 = ext.frame_inbound_payload_data(proto, b"")
        assert not isinstance(result2, fp.CloseReason)
        assert ext.frame_inbound_complete(proto, True) is None

        # A compressed TEXT frame
        payload = b"x" * 23
        compressed_payload = b"\xaa\xa8\xc0\n\x00\x00"

        result3 = ext.frame_inbound_header(
            proto,
            fp.Opcode.TEXT,
            fp.RsvBits(True, False, False),
            len(compressed_payload),
        )
        assert isinstance(result3, fp.RsvBits)
        assert result3.rsv1
        result4 = ext.frame_inbound_payload_data(proto, compressed_payload)
        assert result4 == payload

        result5 = ext.frame_inbound_complete(proto, True)
        assert not isinstance(result5, fp.CloseReason)

    def test_inbound_bad_zlib_payload(self) -> None:
        compressed_payload = b"x" * 23

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        result = ext.frame_inbound_header(
            proto,
            fp.Opcode.BINARY,
            fp.RsvBits(True, False, False),
            len(compressed_payload),
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1
        result2 = ext.frame_inbound_payload_data(proto, compressed_payload)
        assert result2 is fp.CloseReason.INVALID_FRAME_PAYLOAD_DATA

    def test_inbound_bad_zlib_decoder_end_state(self) -> None:
        compressed_payload = b"x" * 23

        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        result = ext.frame_inbound_header(
            proto,
            fp.Opcode.BINARY,
            fp.RsvBits(True, False, False),
            len(compressed_payload),
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1

        class FailDecompressor:
            def decompress(self, data: bytes) -> bytes:
                return b""

            def flush(self) -> None:
                raise zlib.error()

        ext._decompressor = cast("zlib._Decompress", FailDecompressor())
        result2 = ext.frame_inbound_complete(proto, True)

        assert result2 is fp.CloseReason.INVALID_FRAME_PAYLOAD_DATA

    @pytest.mark.parametrize(
        "client,no_context_takeover",
        [(True, True), (True, False), (False, True), (False, False)],
    )
    def test_decompressor_reset(self, client: bool, no_context_takeover: bool) -> None:
        if client:
            args = {"server_no_context_takeover": no_context_takeover}
        else:
            args = {"client_no_context_takeover": no_context_takeover}
        ext = wpext.PerMessageDeflate(**args)
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])

        result = ext.frame_inbound_header(
            proto, fp.Opcode.BINARY, fp.RsvBits(True, False, False), 0,
        )
        assert isinstance(result, fp.RsvBits)
        assert result.rsv1

        assert ext._decompressor is not None

        result2 = ext.frame_inbound_complete(proto, True)
        assert not isinstance(result2, fp.CloseReason)

        if no_context_takeover:
            assert ext._decompressor is None
        else:
            assert ext._decompressor is not None

        result3 = ext.frame_inbound_header(
            proto, fp.Opcode.BINARY, fp.RsvBits(True, False, False), 0,
        )
        assert isinstance(result3, fp.RsvBits)
        assert result3.rsv1

        assert ext._decompressor is not None

    def test_outbound_uncompressible_opcode(self) -> None:
        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=True, extensions=[ext])

        rsv = fp.RsvBits(False, False, False)
        payload = b"x" * 23

        rsv, data = ext.frame_outbound(proto, fp.Opcode.PING, rsv, payload, True)

        assert rsv.rsv1 is False
        assert data == payload

    @pytest.mark.parametrize("client", [True, False])
    def test_outbound_compress_single_frame(self, client: bool) -> None:
        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])

        rsv = fp.RsvBits(False, False, False)
        payload = b"x" * 23
        compressed_payload = b"\xaa\xa8\xc0\n\x00\x00"

        rsv, data = ext.frame_outbound(proto, fp.Opcode.BINARY, rsv, payload, True)

        assert rsv.rsv1 is True
        assert data == compressed_payload

    @pytest.mark.parametrize("client", [True, False])
    def test_outbound_compress_multiple_frames(self, client: bool) -> None:
        ext = wpext.PerMessageDeflate()
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])

        rsv = fp.RsvBits(False, False, False)
        payload = b"x" * 23
        split = 12
        compressed_payload = b"\xaa\xa8\xc0\n\x00\x00"

        rsv, data = ext.frame_outbound(
            proto, fp.Opcode.BINARY, rsv, payload[:split], False,
        )
        assert rsv.rsv1 is True

        rsv = fp.RsvBits(False, False, False)
        rsv, more_data = ext.frame_outbound(
            proto, fp.Opcode.CONTINUATION, rsv, payload[split:], True,
        )
        assert rsv.rsv1 is False
        assert data + more_data == compressed_payload

    @pytest.mark.parametrize(
        "client,no_context_takeover",
        [(True, True), (True, False), (False, True), (False, False)],
    )
    def test_compressor_reset(self, client: bool, no_context_takeover: bool) -> None:
        if client:
            args = {"client_no_context_takeover": no_context_takeover}
        else:
            args = {"server_no_context_takeover": no_context_takeover}
        ext = wpext.PerMessageDeflate(**args)
        ext._enabled = True
        proto = fp.FrameProtocol(client=client, extensions=[ext])
        rsv = fp.RsvBits(False, False, False)

        rsv, data = ext.frame_outbound(proto, fp.Opcode.BINARY, rsv, b"", False)
        assert rsv.rsv1 is True
        assert ext._compressor is not None

        rsv = fp.RsvBits(False, False, False)
        rsv, data = ext.frame_outbound(proto, fp.Opcode.CONTINUATION, rsv, b"", True)
        assert rsv.rsv1 is False
        if no_context_takeover:
            assert ext._compressor is None
        else:
            assert ext._compressor is not None

        rsv = fp.RsvBits(False, False, False)
        rsv, data = ext.frame_outbound(proto, fp.Opcode.BINARY, rsv, b"", False)
        assert rsv.rsv1 is True
        assert ext._compressor is not None

    def test_control_frames_between_compressed_fragments(self) -> None:
        # Control frames may be interleaved within a fragmented message
        # (RFC 6455, Section 5.4); they must not disturb the compression
        # state of the message in progress.
        client_ext, server_ext = _negotiated_extensions()
        client = Connection(CLIENT, extensions=[client_ext])
        server = Connection(SERVER, extensions=[server_ext])

        server.receive_data(
            client.send(TextMessage("before-", message_finished=False)),
        )
        server.receive_data(client.send(Ping(payload=b"interleaved")))
        server.receive_data(client.send(TextMessage("after")))
        events = list(server.events())

        assert isinstance(events[1], Ping)
        texts = [event for event in events if isinstance(event, TextMessage)]
        assert "".join(event.data for event in texts) == "before-after"
        assert texts[-1].message_finished
        assert server.state is ConnectionState.OPEN

    def test_control_frames_between_uncompressed_fragments(self) -> None:
        client = Connection(CLIENT)  # no extensions negotiated
        server = Connection(SERVER)

        server.receive_data(
            client.send(TextMessage("before-", message_finished=False)),
        )
        server.receive_data(client.send(Ping(payload=b"interleaved")))
        server.receive_data(client.send(TextMessage("after")))
        events = list(server.events())

        texts = [event for event in events if isinstance(event, TextMessage)]
        assert "".join(event.data for event in texts) == "before-after"
        assert texts[-1].message_finished
        assert server.state is ConnectionState.OPEN

    @pytest.mark.parametrize("params", parameter_sets)
    def test_repr(self, params: Params) -> None:
        ext = wpext.PerMessageDeflate(**params)
        self.compare_params_to_string(params, ext, repr(ext))


class TestPerMessageDeflateMessageSizeLimit:
    def _pair(
        self, max_message_size: int | None,
    ) -> tuple[Connection, Connection, wpext.PerMessageDeflate]:
        client_ext, server_ext = _negotiated_extensions()
        client = Connection(CLIENT, extensions=[client_ext])
        server = Connection(
            SERVER, extensions=[server_ext], max_message_size=max_message_size,
        )
        return client, server, server_ext

    def test_small_compressed_frame_cannot_expand_past_the_limit(self) -> None:
        # The payload is highly compressible: a few tens of KB on the wire
        # expand to tens of MB once inflated.
        client, server, _ = self._pair(max_message_size=1024)
        payload = b"a" * (50 * 1024 * 1024)

        wire = client.send(BytesMessage(payload))
        assert len(wire) < 64 * 1024

        server.receive_data(wire)
        events = list(server.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is fp.CloseReason.MESSAGE_TOO_BIG
        assert server.state is ConnectionState.REMOTE_CLOSING

    def test_decompression_is_bounded_by_the_remaining_budget(self) -> None:
        client, server, server_ext = self._pair(max_message_size=4096)
        spy = _RecordingDecompressor(zlib.decompressobj(-15))
        server_ext._decompressor = cast("zlib._Decompress", spy)

        wire = client.send(BytesMessage(b"b" * (1024 * 1024)))
        server.receive_data(wire)
        events = list(server.events())

        assert isinstance(events[0], CloseConnection)
        assert events[0].code is fp.CloseReason.MESSAGE_TOO_BIG
        # No single decompress() call ever inflated more than the limit.
        assert spy.max_output_chunk <= 4096

    def test_message_at_the_limit_is_accepted(self) -> None:
        client, server, _ = self._pair(max_message_size=1000)
        payload = b"q" * 1000
        server.receive_data(client.send(BytesMessage(payload)))
        events = list(server.events())
        assert len(events) == 1
        assert isinstance(events[0], BytesMessage)
        assert events[0].data == payload
        assert server.state is ConnectionState.OPEN

    def test_uncompressed_frame_is_still_measured(self) -> None:
        client, server, _ = self._pair(max_message_size=10)
        # Random data does not compress, so the wire frame is roughly as
        # large as the message itself.
        payload = b"\x1b\x82\xf3\x00\x9a\xcd\x77\x45\xbe\x61\x0d"
        server.receive_data(client.send(BytesMessage(payload)))
        events = list(server.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is fp.CloseReason.MESSAGE_TOO_BIG

    def test_context_takeover_keeps_delivered_messages_intact(self) -> None:
        client_ext, server_ext = _negotiated_extensions()
        # Context takeover must be negotiated for this test to mean anything.
        assert client_ext.client_no_context_takeover is False
        assert server_ext.client_no_context_takeover is False

        client = Connection(CLIENT, extensions=[client_ext])
        server = Connection(
            SERVER, extensions=[server_ext], max_message_size=1024,
        )

        first_payload = b"context-takeover-payload-" * 10
        server.receive_data(client.send(BytesMessage(first_payload)))
        first_events = list(server.events())
        assert b"".join(event.data for event in first_events) == first_payload
        assert server.state is ConnectionState.OPEN

        # The second, over-limit message fatally closes the connection...
        server.receive_data(
            client.send(BytesMessage(b"z" * (1024 * 1024))),
        )
        second_events = list(server.events())
        assert len(second_events) == 1
        assert isinstance(second_events[0], CloseConnection)
        assert second_events[0].code is fp.CloseReason.MESSAGE_TOO_BIG
        assert server.state is ConnectionState.REMOTE_CLOSING

        # ...but the content of the message already delivered is untouched.
        assert b"".join(event.data for event in first_events) == first_payload

    def test_fragmented_compressed_message_accumulates(self) -> None:
        client, server, _ = self._pair(max_message_size=20)
        first = b"aaaaaa"
        second = b"bbbbbbbbbbbbbbb"  # 6 + 15 = 21 bytes reassembled
        server.receive_data(
            client.send(BytesMessage(first, message_finished=False)),
        )
        first_events = list(server.events())
        assert all(isinstance(event, BytesMessage) for event in first_events)
        server.receive_data(
            client.send(BytesMessage(second, message_finished=True)),
        )
        events = list(server.events())
        assert len(events) == 1
        assert isinstance(events[0], CloseConnection)
        assert events[0].code is fp.CloseReason.MESSAGE_TOO_BIG

    def test_no_limit_leaves_decompression_unbounded(self) -> None:
        client, server, _ = self._pair(max_message_size=None)
        payload = b"w" * (1024 * 1024)
        server.receive_data(client.send(BytesMessage(payload)))
        events = list(server.events())
        assert b"".join(event.data for event in events) == payload
        assert server.state is ConnectionState.OPEN

    def test_zlib_error_with_a_limit_still_reports_1007(self) -> None:
        # A corrupt stream must surface as INVALID_FRAME_PAYLOAD_DATA (1007),
        # not be mistaken for an over-limit message, even when a limit is set.
        class ExplodingDecompressor:
            def decompress(self, data: bytes, max_length: int | None = None) -> bytes:
                raise zlib.error()

            def flush(self) -> bytes:
                raise zlib.error()

            @property
            def unconsumed_tail(self) -> bytes:
                return b""

        _, _, server_ext = self._pair(max_message_size=1024)
        proto = fp.FrameProtocol(
            client=True, extensions=[server_ext], max_message_size=1024,
        )
        server_ext._decompressor = cast("zlib._Decompress", ExplodingDecompressor())
        server_ext._inbound_compressed = True
        server_ext._inbound_is_compressible = True

        result = server_ext._inbound_decompress(proto, b"anything")
        assert result is fp.CloseReason.INVALID_FRAME_PAYLOAD_DATA
