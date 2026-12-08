"""Read published evidence packets and maintain their discovery index."""

import json
import re
from pathlib import Path

from app.datasets.evidence import EVIDENCE_ROOT
from app.infrastructure.artifacts import atomic_json
from app.schemas.contracts import EvidencePacket


class EvidencePacketNotFound(ValueError):
    pass


def packet_path(packet_id: str, *, root: Path = EVIDENCE_ROOT) -> Path:
    if not re.fullmatch(r'[a-f0-9]{24}', packet_id):
        raise ValueError('Invalid evidence packet ID')
    path = root / packet_id / 'packet.json'
    if not path.is_file():
        raise EvidencePacketNotFound('Evidence packet not found')
    return path


def load_packet(packet_id: str, *, root: Path = EVIDENCE_ROOT) -> EvidencePacket:
    path = packet_path(packet_id, root=root)
    try:
        packet = EvidencePacket.model_validate_json(path.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise EvidencePacketNotFound('Evidence packet not found') from exc
    if packet.packet_id != packet_id:
        raise ValueError('Evidence packet ID differs from its directory')
    return packet


def read_evidence_index(*, root: Path = EVIDENCE_ROOT) -> dict:
    try:
        return json.loads((root / 'index.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {'packets': [], 'association_audits': [], 'errors': []}


def register_packet(packet: EvidencePacket, *, root: Path = EVIDENCE_ROOT) -> None:
    """Record one prepared packet. The preparation coordinator serializes writers."""
    index = read_evidence_index(root=root)
    if any(row['packet_id'] == packet.packet_id for row in index['packets']):
        return
    index['packets'].append({
        'packet_id': packet.packet_id,
        'context': packet.context,
        'timestamp': packet.frame_timestamp_micros,
        'object_id': packet.target_object_id,
        'category': packet.target.category,
        'views': len(packet.views),
        'candidate_count': len(packet.candidates),
        'same_class_count': packet.contrast.same_class_count,
        'contrast_status': packet.contrast.status,
        'ready_for_generation': packet.ready_for_generation,
        'warnings': packet.warnings,
    })
    index['scope'] = 'prepared targets; complete track coverage is in the versioned catalog'
    atomic_json(root / 'index.json', index)
