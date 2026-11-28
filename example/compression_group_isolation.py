"""
A terminal demo of compression group isolation.

Two confidential groups of messages ("alice" and "bob") share a single
WebSocket connection that negotiated permessage-deflate with context
takeover. Without isolation, one shared compression context means the
compressed bytes of one group's message depend on every message sent
before it -- including the other group's. With isolation enabled, each
message may only reuse the compression history accumulated since its
group was most recently entered.

Run with: python example/compression_group_isolation.py
"""
from __future__ import annotations

from wsproto import ConnectionType, WSConnection
from wsproto.events import AcceptConnection, Ping, Request, TextMessage
from wsproto.extensions import PerMessageDeflate
from wsproto.utilities import LocalProtocolError

ALICE_SEED = "alice: shared-prefix " * 8
BOB_VARIANTS = ["alice: shared-prefix stolen-token", "bob: nothing in common"]
ALICE_PROBE = "alice: shared-prefix stolen-token"  # identical in both runs


def unmasked_payload(wire: bytes) -> bytes:
    """Return the payload of a single-frame message, mask removed."""
    length = wire[1] & 0x7F
    offset = 2
    if length == 126:
        length = int.from_bytes(wire[2:4], "big")
        offset = 4
    if wire[1] & 0x80:  # masked (client) frame
        key = wire[offset : offset + 4]
        offset += 4
        return bytes(b ^ key[i % 4] for i, b in enumerate(wire[offset : offset + length]))
    return wire[offset : offset + length]


def handshaked_pair(isolation: bool) -> tuple[WSConnection, WSConnection]:
    """A client/server pair with permessage-deflate, upgraded for real."""
    client = WSConnection(ConnectionType.CLIENT, compression_group_isolation=isolation)
    server = WSConnection(ConnectionType.SERVER, compression_group_isolation=isolation)
    server.receive_data(
        client.send(
            Request(host="localhost", target="/", extensions=[PerMessageDeflate()]),
        ),
    )
    next(server.events())  # the Request
    client.receive_data(server.send(AcceptConnection(extensions=[PerMessageDeflate()])))
    next(client.events())  # the AcceptConnection
    return client, server


def alice_probe_payload(isolation: bool, bob_content: str) -> bytes:
    """Alice's probe message, compressed after bob_content was sent."""
    client, _ = handshaked_pair(isolation)
    if isolation:
        client.send(TextMessage(ALICE_SEED, compression_group="alice"))
        client.send(TextMessage(bob_content, compression_group="bob"))
        wire = client.send(TextMessage(ALICE_PROBE, compression_group="alice"))
    else:
        client.send(TextMessage(ALICE_SEED))
        client.send(TextMessage(bob_content))
        wire = client.send(TextMessage(ALICE_PROBE))
    return unmasked_payload(wire)


def demo_cross_group_isolation() -> None:
    print("=" * 72)
    print("1) Cross-group isolation of compressed payloads")
    print("=" * 72)
    print(f"Alice's probe message is always: {ALICE_PROBE!r}")
    print("Bob sends a different message in each run.\n")
    for isolation in (False, True):
        payloads = [alice_probe_payload(isolation, bob) for bob in BOB_VARIANTS]
        leaked = payloads[0] != payloads[1]
        print(f"  compression_group_isolation={isolation!s:5}  "
              f"alice's payload: {payloads[0].hex()} vs {payloads[1].hex()}")
        print(f"    -> alice's compressed bytes {'CHANGE' if leaked else 'are IDENTICAL'}"
              f" when bob's content changes"
              f"{'  (cross-group leak!)' if leaked else '  (isolated)'}\n")


def demo_rejected_continuation() -> None:
    print("=" * 72)
    print("2) A rejected continuation leaves the original message sendable")
    print("=" * 72)
    client, server = handshaked_pair(isolation=True)
    server.receive_data(
        client.send(
            TextMessage("part-one-", message_finished=False, compression_group="alice"),
        ),
    )
    print("  sent first fragment of 'alice' message: 'part-one-'")
    try:
        client.send(TextMessage("part-two", compression_group="bob"))
    except LocalProtocolError as exc:
        print(f"  wrong-group continuation rejected: {exc}")
    print("  ...no bytes were emitted, fragmentation and compression history")
    print("     are untouched, so the original message can be finished:")
    server.receive_data(client.send(Ping(payload=b"still-alive")))
    server.receive_data(
        client.send(TextMessage("part-two", compression_group="alice")),
    )
    for event in server.events():
        if isinstance(event, TextMessage):
            finished = "final" if event.message_finished else "fragment"
            print(f"  server received {finished}: {event.data!r}")
        else:
            print(f"  server received {type(event).__name__}: {event.payload!r}")


if __name__ == "__main__":
    demo_cross_group_isolation()
    print()
    demo_rejected_continuation()
