"""Materialize the fixed data splits in source row order specified by prepare inputs."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


import io
import re
import struct
import zlib

from PIL import Image, ImageDraw


def png_bytes(rgb):
    # Fixed uncompressed DEFLATE blocks make the PNG identity independent of platform encoders.
    w,h=rgb.size
    pixels=rgb.tobytes()
    scan=b"".join(b"\0"+pixels[r*w*3:(r+1)*w*3] for r in range(h))
    blocks=bytearray(b"\x78\x01")
    for start in range(0,len(scan),65535):
        part=scan[start:start+65535]
        n=len(part)
        blocks.extend(struct.pack("<BHH",int(start+n==len(scan)),n,65535-n))
        blocks.extend(part)
    blocks.extend(struct.pack(">I",zlib.adler32(scan)))
    def chunk(tag,payload):
        return struct.pack(">I",len(payload))+tag+payload+struct.pack(">I",zlib.crc32(tag+payload))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",blocks)+chunk(b"IEND",b"")


def runtime_row(original, recipe):
    row=dict(original)
    if recipe.get("redact_login_prompt"):
        login_address=re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")
        password=re.compile(r'(?i)(password\s*:\s*")[^"]+(")')
        row["context"],emails=login_address.subn("[withheld]",row["context"])
        row["context"],passwords=password.subn(r'\g<1>[withheld]\2',row["context"])
        if (emails,passwords)!=(1,1):
            raise ValueError("Unexpected source template")
    if "mask_display_regions" in recipe:
        entry=dict(original["images"][0])
        with Image.open(io.BytesIO(entry["bytes"])) as img:
            rgb=img.convert("RGB")
        draw=ImageDraw.Draw(rgb)
        for box in recipe["mask_display_regions"]:
            draw.rectangle(box,fill=(0,0,0))
        entry["bytes"]=png_bytes(rgb)
        row["images"]=[entry]
    return row


def row_digest(row):
    images = row["images"]
    rest = {k:v for k,v in row.items() if k != "images"}
    packed = json.dumps(rest, ensure_ascii=False, sort_keys=True, separators=(",",":")).encode()
    h = hashlib.sha256(struct.pack(">Q",len(packed))+packed)
    for image in images:
        metadata = json.dumps({k:v for k,v in image.items() if k!="bytes"},sort_keys=True).encode()
        for part in (metadata, image["bytes"]):
            h.update(struct.pack(">Q",len(part)))
            h.update(part)
    return h.hexdigest()


def materialize(src, spec, destination):
    required = {r["index"] for rows in spec.values() for r in rows}
    assert len(required) == sum(map(len,spec.values()))
    dataset = pq.ParquetFile(src)
    seen, offset = {}, 0
    for batch in dataset.iter_batches(batch_size=16, use_threads=False):
        for i in range(batch.num_rows):
            if offset+i in required:
                seen[offset+i] = batch.slice(i,1).to_pylist()[0]
        offset += batch.num_rows
        if len(seen) == len(required):
            break
    if set(seen) != required:
        raise ValueError("Missing source data rows")
    destination.mkdir(parents=True,exist_ok=True)
    for split, records in spec.items():
        assert split in ("train","eval")
        rows = []
        for item in records:
            row = seen[item["index"]]
            if row_digest(row)!=item["row_sha256"] or hashlib.sha256(row["images"][0]["bytes"]).hexdigest()!=item["image_sha256"]:
                raise ValueError("Source row does not match the pinned input")
            rows.append(runtime_row(row,item))
        table = pa.Table.from_pylist(rows,schema=dataset.schema_arrow)
        temp = destination/(split+".pending")
        pq.write_table(table,temp,compression="zstd",row_group_size=8)
        assert [row_digest(r) for r in pq.read_table(temp).to_pylist()] == [r.get("runtime_row_sha256",r["row_sha256"]) for r in records]
        temp.replace(destination/(split+".parquet"))
        print("Prepared",split,len(rows),"rows",flush=True)
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("records",type=Path)
    parser.add_argument("dest",type=Path)
    a=parser.parse_args()
    materialize(a.source,json.loads(a.records.read_text()),a.dest)
