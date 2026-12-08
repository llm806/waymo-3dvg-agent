"""Read-only access to already-built evidence; opening the UI never calls a model."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Request
from fastapi.responses import FileResponse, Response

from app.schemas.contracts import EvidencePacket
from app.datasets.evidence import EVIDENCE_ROOT, ROOT
from app.datasets.evidence_store import EvidencePacketNotFound, load_packet, read_evidence_index
from app.infrastructure.artifacts import checked_asset
from app.routers.dependencies import accepts_gzip
from app.schemas.training_contracts import SceneManifest

router = APIRouter(prefix="/api/evidence", tags=["evidence"])
PacketId = Annotated[str, Path(pattern=r"^[a-f0-9]{24}$")]


@router.get("")
def index() -> dict:
    value = read_evidence_index(root=EVIDENCE_ROOT)
    for item in value["packets"]:
        saved = packet(item["packet_id"])
        if (item["context"], item["timestamp"], item["object_id"]) != (
                saved.context, saved.frame_timestamp_micros, saved.target_object_id):
            raise HTTPException(409, "Evidence index identity differs from saved packet")
        item["source_file"] = saved.provenance.get("components", {}).get("lidar_box", {}).get("file")
    return value


@router.get("/{packet_id}", response_model=EvidencePacket)
def packet(packet_id: PacketId) -> EvidencePacket:
    try:
        return load_packet(packet_id, root=EVIDENCE_ROOT)
    except EvidencePacketNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/{packet_id}/assets/{name}")
def asset(packet_id: PacketId, name: str) -> FileResponse:
    evidence = packet(packet_id)
    if name not in evidence.provenance["artifact_sha256"]:
        raise HTTPException(404, "Unknown evidence asset")
    try:
        return FileResponse(checked_asset(EVIDENCE_ROOT / packet_id,name,evidence.provenance['artifact_sha256'][name]))
    except ValueError as exc:
        raise HTTPException(409,str(exc)) from exc


@router.get("/{packet_id}/inspection", response_model=dict)
def inspection(packet_id: PacketId, request: Request, preview_only: bool = False) -> dict | Response:
    from app.datasets.inspection import inspect_packet, scene_preview
    try:
        if not preview_only:
            evidence = packet(packet_id)
            if not evidence.scene:
                raise HTTPException(409, "Official scene not prepared")
            return inspect_packet(packet_id, evidence.scene.manifest_sha256)
        # Recheck the preview's input versions before honoring a browser validator.
        etag, body, compressed = scene_preview(packet_id)
        headers = {'Cache-Control': 'private, no-cache', 'ETag': etag, 'Vary': 'Accept-Encoding'}
        validators = request.headers.get('if-none-match', '').split(',')
        if any(value.strip().removeprefix('W/') in {'*', etag[2:]} for value in validators):
            return Response(status_code=304, headers=headers)
        if accepts_gzip(request):
            body = compressed
            headers['Content-Encoding'] = 'gzip'
        return Response(body, media_type='application/json', headers=headers)
    except EvidencePacketNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/{packet_id}/links")
def links(packet_id: PacketId) -> dict:
    evidence = packet(packet_id)
    sources = {}
    if evidence.scene:
        try:
            manifest = checked_asset(ROOT, evidence.scene.manifest_path, evidence.scene.manifest_sha256)
            sources = SceneManifest.model_validate_json(manifest.read_text(encoding='utf-8')).source_components
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    from app.datasets.sample_links import sample_links
    return sample_links(evidence, sources)


@router.get("/{packet_id}/scene-assets/{name}")
def scene_asset(packet_id: PacketId, name: str) -> FileResponse:
    evidence = packet(packet_id)
    if not evidence.scene:
        raise HTTPException(404, "Scene not prepared")
    try:
        manifest = checked_asset(ROOT, evidence.scene.manifest_path, evidence.scene.manifest_sha256)
        scene = SceneManifest.model_validate_json(manifest.read_text(encoding="utf-8"))
        image = next((c.image for c in scene.cameras if c.image.path == name), None)
        if image is None:
            raise HTTPException(404, "Unknown scene image")
        return FileResponse(checked_asset(manifest.parent, image.path, image.sha256))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
