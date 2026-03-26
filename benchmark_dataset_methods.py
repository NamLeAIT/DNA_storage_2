from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import bz2
import lzma
import math
import os
import statistics
import tarfile
import time
import traceback
import zipfile
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

import compressors_v2
from utils_bits_v2 import read_bytes, zlib_wrap

try:
    import dna_codec
except Exception:
    dna_codec = None


# ----------------------------
# Domain routing
# ----------------------------

EXTENSION_DOMAIN_OVERRIDES: Dict[str, str] = {
    # layered image
    ".psd": "layered_image",
    ".psb": "layered_image",
    ".xcf": "layered_image",
    ".ai": "layered_image",
    # cad native
    ".dwg": "cad_native",
    ".dgn": "cad_native",
    ".ipt": "cad_native",
    ".iam": "cad_native",
    ".sldprt": "cad_native",
    ".sldasm": "cad_native",
    ".catpart": "cad_native",
    ".catproduct": "cad_native",
    # cad exchange
    ".dxf": "cad_exchange",
    ".step": "cad_exchange",
    ".stp": "cad_exchange",
    ".iges": "cad_exchange",
    ".igs": "cad_exchange",
    # mesh 3d
    ".obj": "mesh_3d",
    ".stl": "mesh_3d",
    ".ply": "mesh_3d",
    ".fbx": "mesh_3d",
    ".gltf": "mesh_3d",
    ".glb": "mesh_3d",
}

METHODS_BY_DOMAIN: Dict[str, List[str]] = {
    "image": [
        "image_keep",
        "png_lossless",
        "webp_lossless",
        "webp_q50",
        "webp_q60",
        "webp_q70",
        "webp_q80",
        "webp_q90",
        "jpeg_q50",
        "jpeg_q60",
        "jpeg_q70",
        "jpeg_q80",
        "jpeg_q90",
    ],
    "layered_image": ["layered_keep", "layered_zip1", "layered_zip6", "layered_zip9", "layered_gzip9"],
    "text": ["text_keep", "gzip1", "gzip6", "gzip9"],
    "audio": ["audio_keep", "flac", "opus_32", "opus_64", "opus_96", "mp3_96", "mp3_128", "mp3_192", "aac_96", "aac_128"],
    "video": ["video_keep", "h264_crf23", "h264_crf28", "vp9_crf30", "vp9_crf36", "av1_crf32", "av1_crf38"],
    "document": ["pdf_keep", "document_keep", "ooxml_keep", "ooxml_rezip9"],
    "archive": ["archive_keep"],
    "binary": ["binary_keep", "binary_gzip1", "binary_gzip6", "binary_gzip9"],
    "cad_native": ["cad_keep", "cad_zip1", "cad_zip6", "cad_zip9", "cad_gzip9"],
    "cad_exchange": ["cad_keep", "cad_gzip1", "cad_gzip6", "cad_gzip9", "cad_xz6"],
    "mesh_3d": ["mesh_keep", "mesh_gzip1", "mesh_gzip6", "mesh_gzip9", "mesh_xz6"],
    "other": ["other_keep"],
}


@dataclass
class RunConfig:
    input_root: str
    output_dir: str
    recurse: bool = True
    allow_external_ffmpeg: bool = False
    with_dna: bool = False
    zlib_policy: str = "auto"
    scheme_name: str = "rotation2"
    mode_codec: str = "TABLE"
    seed: str = "ACGTACGT"
    init_dimer: str = "AT"
    prepend_one: bool = True
    whiten: bool = False
    target_gc: float = 0.50
    w_gc: float = 1.0
    w_motif: float = 1.0
    ks: Tuple[int, ...] = (4, 6)
    max_files: int = 0
    include_ext: Tuple[str, ...] = ()
    exclude_ext: Tuple[str, ...] = ()


def resolve_domain(path: str, raw_bytes: bytes) -> str:
    ext = Path(path).suffix.lower()
    if ext in EXTENSION_DOMAIN_OVERRIDES:
        return EXTENSION_DOMAIN_OVERRIDES[ext]
    try:
        dom = compressors_v2.detect_domain(path, raw_bytes)
        return str(dom or "other")
    except Exception:
        return "other"


# ----------------------------
# Encoding helpers
# ----------------------------


def _zip_deflate_single_file_bytes(raw: bytes, arcname: str, level: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=int(level)) as zf:
        zf.writestr(arcname, raw)
    return buf.getvalue()


def _gzip_bytes(raw: bytes, level: int) -> bytes:
    return gzip.compress(raw, compresslevel=int(level))


def _tar_xz_single_file_bytes(raw: bytes, arcname: str, preset: int = 6) -> bytes:
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        info = tarfile.TarInfo(name=arcname)
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    tar_bytes = tar_buf.getvalue()
    return lzma.compress(tar_bytes, format=lzma.FORMAT_XZ, preset=int(preset))


def _rezip_zip_container(raw: bytes, level: int = 9) -> bytes:
    src = io.BytesIO(raw)
    out = io.BytesIO()
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(
        out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=int(level)
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            zi = zipfile.ZipInfo(info.filename)
            zi.date_time = info.date_time
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.comment = info.comment
            zi.create_system = info.create_system
            zi.external_attr = info.external_attr
            zi.internal_attr = info.internal_attr
            zi.flag_bits = info.flag_bits
            zi.extra = info.extra
            zout.writestr(zi, data)
    return out.getvalue()


def _is_ooxml_bytes(path: str, raw: bytes) -> bool:
    ext = Path(path).suffix.lower()
    if ext in {".docx", ".pptx", ".xlsx", ".epub"}:
        return True
    try:
        m = compressors_v2.detect_magic(raw)
        return bool(m and getattr(m, "kind", None) in {"docx", "pptx", "xlsx", "epub"})
    except Exception:
        return False


def encode_method(domain: str, method: str, input_path: str, raw_bytes: bytes, allow_external_ffmpeg: bool) -> Tuple[bytes, Dict[str, Any]]:
    arcname = Path(input_path).name or "payload.bin"

    # Image
    if domain == "image":
        if method == "image_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method == "png_lossless":
            return compressors_v2._encode_image_png(raw_bytes), {"domain": domain, "method": method, "policy": "png_lossless", "lossy": False}
        if method == "webp_lossless":
            return compressors_v2._encode_image_webp(raw_bytes, quality=100, lossless=True, allow_external_ffmpeg=allow_external_ffmpeg), {"domain": domain, "method": method, "policy": "webp_lossless", "lossy": False}
        if method.startswith("webp_q"):
            q = int(method.split("q", 1)[1])
            return compressors_v2._encode_image_webp(raw_bytes, quality=q, lossless=False, allow_external_ffmpeg=allow_external_ffmpeg), {"domain": domain, "method": method, "policy": "webp_lossy", "lossy": True, "webp_quality": q}
        if method.startswith("jpeg_q"):
            q = int(method.split("q", 1)[1])
            return compressors_v2._encode_image_jpeg(raw_bytes, quality=q), {"domain": domain, "method": method, "policy": "jpeg_lossy", "lossy": True, "jpeg_quality": q}

    # Layered image
    if domain == "layered_image":
        if method == "layered_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("layered_zip"):
            lvl = int(method.replace("layered_zip", ""))
            return _zip_deflate_single_file_bytes(raw_bytes, arcname, lvl), {"domain": domain, "method": method, "policy": f"zip_deflate_{lvl}", "lossy": False, "zip_level": lvl}
        if method == "layered_gzip9":
            return _gzip_bytes(raw_bytes, 9), {"domain": domain, "method": method, "policy": "gzip", "lossy": False, "gzip_level": 9}

    # Text
    if domain == "text":
        if method == "text_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("gzip"):
            lvl = int(method.replace("gzip", ""))
            return _gzip_bytes(raw_bytes, lvl), {"domain": domain, "method": method, "policy": "gzip", "lossy": False, "gzip_level": lvl}

    # Audio
    if domain == "audio":
        if method == "audio_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method == "flac":
            return compressors_v2._encode_audio_flac(input_path, allow_external_ffmpeg=allow_external_ffmpeg), {"domain": domain, "method": method, "policy": "flac", "lossy": False}
        if method.startswith("opus_"):
            br = int(method.split("_", 1)[1])
            return compressors_v2._encode_audio_opus(input_path, allow_external_ffmpeg=allow_external_ffmpeg, bitrate_kbps=br), {"domain": domain, "method": method, "policy": "opus_ogg", "lossy": True, "opus_bitrate_kbps": br}
        if method.startswith("mp3_"):
            br = int(method.split("_", 1)[1])
            return compressors_v2._encode_audio_mp3(input_path, allow_external_ffmpeg=allow_external_ffmpeg, bitrate_kbps=br), {"domain": domain, "method": method, "policy": "mp3", "lossy": True, "mp3_bitrate_kbps": br}
        if method.startswith("aac_"):
            br = int(method.split("_", 1)[1])
            return compressors_v2._encode_audio_aac_m4a(input_path, allow_external_ffmpeg=allow_external_ffmpeg, bitrate_kbps=br), {"domain": domain, "method": method, "policy": "aac_m4a", "lossy": True, "aac_bitrate_kbps": br}

    # Video
    if domain == "video":
        if method == "video_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("h264_crf"):
            crf = int(method.replace("h264_crf", ""))
            return compressors_v2._encode_video_h264_mp4(input_path, allow_external_ffmpeg=allow_external_ffmpeg, crf=crf), {"domain": domain, "method": method, "policy": "mp4_h264", "lossy": True, "crf": crf}
        if method.startswith("vp9_crf"):
            crf = int(method.replace("vp9_crf", ""))
            return compressors_v2._encode_video_vp9_webm(input_path, allow_external_ffmpeg=allow_external_ffmpeg, crf=crf), {"domain": domain, "method": method, "policy": "webm_vp9", "lossy": True, "crf": crf}
        if method.startswith("av1_crf"):
            crf = int(method.replace("av1_crf", ""))
            return compressors_v2._encode_video_av1_mkv(input_path, allow_external_ffmpeg=allow_external_ffmpeg, crf=crf), {"domain": domain, "method": method, "policy": "mkv_av1", "lossy": True, "crf": crf}

    # Document
    if domain == "document":
        if method in {"pdf_keep", "document_keep", "ooxml_keep"}:
            return raw_bytes, {"domain": domain, "method": method, "policy": method, "lossy": False}
        if method == "ooxml_rezip9":
            if not _is_ooxml_bytes(input_path, raw_bytes):
                raise ValueError("ooxml_rezip9 only applies to OOXML-like ZIP containers")
            return _rezip_zip_container(raw_bytes, level=9), {"domain": domain, "method": method, "policy": "ooxml_rezip", "lossy": False, "zip_level": 9}

    # Archive
    if domain == "archive":
        if method == "archive_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}

    # Binary
    if domain == "binary":
        if method == "binary_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("binary_gzip"):
            lvl = int(method.replace("binary_gzip", ""))
            return _gzip_bytes(raw_bytes, lvl), {"domain": domain, "method": method, "policy": "binary_gzip", "lossy": False, "gzip_level": lvl}

    # CAD native
    if domain == "cad_native":
        if method == "cad_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("cad_zip"):
            lvl = int(method.replace("cad_zip", ""))
            return _zip_deflate_single_file_bytes(raw_bytes, arcname, lvl), {"domain": domain, "method": method, "policy": f"cad_zip_deflate_{lvl}", "lossy": False, "zip_level": lvl}
        if method == "cad_gzip9":
            return _gzip_bytes(raw_bytes, 9), {"domain": domain, "method": method, "policy": "cad_gzip", "lossy": False, "gzip_level": 9}

    # CAD exchange
    if domain == "cad_exchange":
        if method == "cad_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("cad_gzip"):
            lvl = int(method.replace("cad_gzip", ""))
            return _gzip_bytes(raw_bytes, lvl), {"domain": domain, "method": method, "policy": "cad_gzip", "lossy": False, "gzip_level": lvl}
        if method == "cad_xz6":
            return _tar_xz_single_file_bytes(raw_bytes, arcname, preset=6), {"domain": domain, "method": method, "policy": "cad_xz", "lossy": False, "xz_preset": 6}

    # Mesh 3D
    if domain == "mesh_3d":
        if method == "mesh_keep":
            return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}
        if method.startswith("mesh_gzip"):
            lvl = int(method.replace("mesh_gzip", ""))
            return _gzip_bytes(raw_bytes, lvl), {"domain": domain, "method": method, "policy": "mesh_gzip", "lossy": False, "gzip_level": lvl}
        if method == "mesh_xz6":
            return _tar_xz_single_file_bytes(raw_bytes, arcname, preset=6), {"domain": domain, "method": method, "policy": "mesh_xz", "lossy": False, "xz_preset": 6}

    # Other
    if domain == "other" and method == "other_keep":
        return raw_bytes, {"domain": domain, "method": method, "policy": "keep", "lossy": False}

    raise ValueError(f"Unsupported method '{method}' for domain '{domain}'")


# ----------------------------
# Benchmark core
# ----------------------------


def iter_files(root: str, recurse: bool = True) -> Iterable[str]:
    root_path = Path(root)
    if recurse:
        for p in root_path.rglob("*"):
            if p.is_file():
                yield str(p)
    else:
        for p in root_path.glob("*"):
            if p.is_file():
                yield str(p)


def dataset_name_for(path: str, root: str) -> str:
    rel = Path(path).resolve().relative_to(Path(root).resolve())
    return rel.parts[0] if len(rel.parts) > 1 else "_root"


def maybe_compute_dna_stats(zlib_stream: bytes, cfg: RunConfig) -> Dict[str, Any]:
    if not cfg.with_dna or dna_codec is None:
        return {"dna_len_nt": None, "bits_per_nt_est": None, "dna_encode_sec": None}

    from utils_bits_v2 import bytes_to_bitstring

    bits = bytes_to_bitstring(zlib_stream)
    if bits == "":
        bits = "0"
    t0 = time.time()
    dna, digits = dna_codec.encode_bits_to_dna(
        bits,
        scheme_name=cfg.scheme_name,
        mode=cfg.mode_codec,
        seed=cfg.seed,
        init_dimer=cfg.init_dimer,
        prepend_one=cfg.prepend_one,
        whiten=cfg.whiten,
        target_gc=cfg.target_gc,
        w_gc=cfg.w_gc,
        w_motif=cfg.w_motif,
        ks=cfg.ks,
    )
    dt = time.time() - t0
    bits_per_nt = (len(bits) / max(1, len(dna))) if dna else None
    return {
        "dna_len_nt": len(dna),
        "bits_per_nt_est": bits_per_nt,
        "dna_encode_sec": dt,
        "digits_len": len(digits) if isinstance(digits, list) else None,
    }


def benchmark_file(path: str, cfg: RunConfig) -> List[Dict[str, Any]]:
    raw = read_bytes(path)
    domain = resolve_domain(path, raw)
    methods = list(METHODS_BY_DOMAIN.get(domain, ["other_keep"]))
    input_size = len(raw)
    dataset = dataset_name_for(path, cfg.input_root)
    rows: List[Dict[str, Any]] = []

    for method in methods:
        t0 = time.time()
        try:
            rep_bytes, rep_meta = encode_method(domain, method, path, raw, cfg.allow_external_ffmpeg)
            encode_sec = time.time() - t0
            zlib_stream, zmeta = zlib_wrap(rep_bytes, policy=cfg.zlib_policy)
            dna_stats = maybe_compute_dna_stats(zlib_stream, cfg)

            rep_size = len(rep_bytes)
            zlib_size = len(zlib_stream)
            output_pct = (zlib_size / input_size * 100.0) if input_size else None
            rep_pct = (rep_size / input_size * 100.0) if input_size else None
            compression_x = (input_size / zlib_size) if zlib_size else None
            rep_x = (input_size / rep_size) if rep_size else None
            rows.append({
                "dataset": dataset,
                "file_path": path,
                "file_name": Path(path).name,
                "ext": Path(path).suffix.lower(),
                "domain": domain,
                "method": method,
                "policy": rep_meta.get("policy"),
                "lossy": bool(rep_meta.get("lossy", False)),
                "status": "ok",
                "error": "",
                "input_size_bytes": input_size,
                "rep_size_bytes": rep_size,
                "zlib_size_bytes": zlib_size,
                "rep_over_input_pct": rep_pct,
                "output_over_input_pct": output_pct,
                "compression_factor_x": compression_x,
                "rep_factor_x": rep_x,
                "encode_sec": encode_sec,
                "zlib_policy": cfg.zlib_policy,
                "zlib_inner_policy": (zmeta.get("policy") if isinstance(zmeta, dict) else None),
                **dna_stats,
            })
        except Exception as exc:
            rows.append({
                "dataset": dataset,
                "file_path": path,
                "file_name": Path(path).name,
                "ext": Path(path).suffix.lower(),
                "domain": domain,
                "method": method,
                "policy": None,
                "lossy": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "input_size_bytes": input_size,
                "rep_size_bytes": None,
                "zlib_size_bytes": None,
                "rep_over_input_pct": None,
                "output_over_input_pct": None,
                "compression_factor_x": None,
                "rep_factor_x": None,
                "encode_sec": time.time() - t0,
                "zlib_policy": cfg.zlib_policy,
                "zlib_inner_policy": None,
                "dna_len_nt": None,
                "bits_per_nt_est": None,
                "dna_encode_sec": None,
                "digits_len": None,
            })
    # mark best successful method per file
    ok_rows = [r for r in rows if r["status"] == "ok" and r["zlib_size_bytes"] is not None]
    if ok_rows:
        best = min(ok_rows, key=lambda r: (r["zlib_size_bytes"], r["rep_size_bytes"], str(r["method"])))
        best_method = best["method"]
        for r in rows:
            r["is_best_for_file"] = (r["status"] == "ok" and r["method"] == best_method)
            if r["status"] == "ok" and best.get("zlib_size_bytes"):
                r["delta_vs_best_pct"] = ((r["zlib_size_bytes"] - best["zlib_size_bytes"]) / best["zlib_size_bytes"] * 100.0)
            else:
                r["delta_vs_best_pct"] = None
    else:
        for r in rows:
            r["is_best_for_file"] = False
            r["delta_vs_best_pct"] = None
    return rows


# ----------------------------
# Reporting
# ----------------------------


def summarize(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return {
            "summary_dataset_domain_method": pd.DataFrame(),
            "summary_dataset_method": pd.DataFrame(),
            "best_per_file": pd.DataFrame(),
        }

    group_cols_1 = ["dataset", "domain", "method", "policy", "lossy"]
    group_cols_2 = ["dataset", "method", "policy", "lossy"]

    agg_map = {
        "file_path": pd.Series.nunique,
        "is_best_for_file": "sum",
        "output_over_input_pct": ["mean", "median", "min", "max"],
        "compression_factor_x": ["mean", "median"],
        "rep_over_input_pct": "mean",
        "encode_sec": "mean",
        "dna_len_nt": "mean",
    }

    s1 = ok.groupby(group_cols_1, dropna=False).agg(agg_map).reset_index()
    s1.columns = [
        "dataset", "domain", "method", "policy", "lossy",
        "files_ok", "wins",
        "mean_output_pct", "median_output_pct", "min_output_pct", "max_output_pct",
        "mean_compression_x", "median_compression_x",
        "mean_rep_pct", "mean_encode_sec", "mean_dna_len_nt"
    ]
    s1["runs_ok"] = ok.groupby(group_cols_1, dropna=False).size().values
    s1 = s1[["dataset", "domain", "method", "policy", "lossy", "files_ok", "runs_ok", "wins", "mean_output_pct", "median_output_pct", "min_output_pct", "max_output_pct", "mean_compression_x", "median_compression_x", "mean_rep_pct", "mean_encode_sec", "mean_dna_len_nt"]]
    s1 = s1.sort_values(["dataset", "domain", "median_output_pct", "wins", "method"], ascending=[True, True, True, False, True])

    s2 = ok.groupby(group_cols_2, dropna=False).agg(agg_map).reset_index()
    s2.columns = [
        "dataset", "method", "policy", "lossy",
        "files_ok", "wins",
        "mean_output_pct", "median_output_pct", "min_output_pct", "max_output_pct",
        "mean_compression_x", "median_compression_x",
        "mean_rep_pct", "mean_encode_sec", "mean_dna_len_nt"
    ]
    s2["runs_ok"] = ok.groupby(group_cols_2, dropna=False).size().values
    s2 = s2[["dataset", "method", "policy", "lossy", "files_ok", "runs_ok", "wins", "mean_output_pct", "median_output_pct", "min_output_pct", "max_output_pct", "mean_compression_x", "median_compression_x", "mean_rep_pct", "mean_encode_sec", "mean_dna_len_nt"]]
    s2 = s2.sort_values(["dataset", "median_output_pct", "wins", "method"], ascending=[True, True, False, True])

    best_per_file = ok[ok["is_best_for_file"]].copy()
    best_per_file = best_per_file.sort_values(["dataset", "domain", "file_name"])

    return {
        "summary_dataset_domain_method": s1,
        "summary_dataset_method": s2,
        "best_per_file": best_per_file,
    }



def save_outputs(df: pd.DataFrame, summaries: Dict[str, pd.DataFrame], cfg: RunConfig) -> Dict[str, str]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detailed_csv = out_dir / "benchmark_detailed.csv"
    df.to_csv(detailed_csv, index=False, encoding="utf-8-sig")

    paths = {"detailed_csv": str(detailed_csv)}
    for name, frame in summaries.items():
        p = out_dir / f"{name}.csv"
        frame.to_csv(p, index=False, encoding="utf-8-sig")
        paths[name] = str(p)

    config_json = out_dir / "benchmark_config.json"
    config_json.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    paths["config_json"] = str(config_json)

    # lightweight markdown report
    md = out_dir / "README_benchmark.md"
    lines = [
        "# Dataset benchmark summary",
        "",
        f"- Input root: `{cfg.input_root}`",
        f"- Files benchmarked: `{df['file_path'].nunique()}`",
        f"- Runs attempted: `{len(df)}`",
        f"- Successful runs: `{int((df['status'] == 'ok').sum())}`",
        f"- Failed runs: `{int((df['status'] == 'error').sum())}`",
        f"- DNA stats enabled: `{cfg.with_dna}`",
        "",
        "## Output files",
    ]
    for key, value in paths.items():
        lines.append(f"- {key}: `{value}`")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["readme_md"] = str(md)
    return paths


# ----------------------------
# CLI
# ----------------------------


def parse_args() -> RunConfig:
    ap = argparse.ArgumentParser(description="Benchmark all compression methods across datasets using the current DNA pipeline codebase.")
    ap.add_argument("input_root", help="Root folder containing one or more dataset folders, or files directly.")
    ap.add_argument("--output-dir", default="benchmark_results", help="Directory for CSV/JSON summary files.")
    ap.add_argument("--no-recurse", action="store_true", help="Only scan the top level of input_root.")
    ap.add_argument("--allow-external-ffmpeg", action="store_true", help="Enable audio/video transcodes that rely on ffmpeg.")
    ap.add_argument("--with-dna", action="store_true", help="Also run exact DNA encode to collect dna_len_nt for each successful method.")
    ap.add_argument("--zlib-policy", default="auto", choices=["auto", "stored", "compress"], help="zlib_wrap policy used for scoring before DNA.")
    ap.add_argument("--scheme-name", default="rotation2")
    ap.add_argument("--mode-codec", default="TABLE")
    ap.add_argument("--seed", default="ACGTACGT")
    ap.add_argument("--init-dimer", default="AT")
    ap.add_argument("--prepend-one", action="store_true", default=True)
    ap.add_argument("--no-prepend-one", dest="prepend_one", action="store_false")
    ap.add_argument("--whiten", action="store_true")
    ap.add_argument("--target-gc", type=float, default=0.50)
    ap.add_argument("--w-gc", type=float, default=1.0)
    ap.add_argument("--w-motif", type=float, default=1.0)
    ap.add_argument("--ks", default="4,6", help="Comma-separated ks for DNA codec, e.g. 4,6")
    ap.add_argument("--max-files", type=int, default=0, help="Limit number of files for a quick smoke test. 0 means all files.")
    ap.add_argument("--include-ext", default="", help="Optional comma-separated extension whitelist, e.g. .pdf,.txt")
    ap.add_argument("--exclude-ext", default="", help="Optional comma-separated extension blacklist.")
    ns = ap.parse_args()
    ks = tuple(int(x.strip()) for x in str(ns.ks).split(",") if x.strip())
    include_ext = tuple(x.strip().lower() for x in str(ns.include_ext).split(",") if x.strip())
    exclude_ext = tuple(x.strip().lower() for x in str(ns.exclude_ext).split(",") if x.strip())
    return RunConfig(
        input_root=ns.input_root,
        output_dir=ns.output_dir,
        recurse=not ns.no_recurse,
        allow_external_ffmpeg=ns.allow_external_ffmpeg,
        with_dna=ns.with_dna,
        zlib_policy=ns.zlib_policy,
        scheme_name=ns.scheme_name,
        mode_codec=ns.mode_codec,
        seed=ns.seed,
        init_dimer=ns.init_dimer,
        prepend_one=ns.prepend_one,
        whiten=ns.whiten,
        target_gc=ns.target_gc,
        w_gc=ns.w_gc,
        w_motif=ns.w_motif,
        ks=ks,
        max_files=ns.max_files,
        include_ext=include_ext,
        exclude_ext=exclude_ext,
    )



def main() -> None:
    cfg = parse_args()
    all_files = []
    for p in iter_files(cfg.input_root, recurse=cfg.recurse):
        ext = Path(p).suffix.lower()
        if cfg.include_ext and ext not in cfg.include_ext:
            continue
        if cfg.exclude_ext and ext in cfg.exclude_ext:
            continue
        all_files.append(p)
    all_files.sort()
    if cfg.max_files > 0:
        all_files = all_files[: cfg.max_files]

    if not all_files:
        raise SystemExit("No files found matching the requested filters.")

    all_rows: List[Dict[str, Any]] = []
    errors: List[Tuple[str, str]] = []

    for idx, path in enumerate(all_files, start=1):
        print(f"[{idx}/{len(all_files)}] Benchmarking {path}")
        try:
            rows = benchmark_file(path, cfg)
            all_rows.extend(rows)
        except Exception as exc:
            errors.append((path, f"{type(exc).__name__}: {exc}"))
            print(f"  ERROR: {exc}")
            traceback.print_exc()

    if not all_rows:
        raise SystemExit("All runs failed before producing any benchmark rows.")

    df = pd.DataFrame(all_rows)
    summaries = summarize(df)
    paths = save_outputs(df, summaries, cfg)

    print("\nDone.")
    for key, value in paths.items():
        print(f"- {key}: {value}")
    if errors:
        print(f"- top-level file failures: {len(errors)}")


if __name__ == "__main__":
    main()
