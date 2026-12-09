// Minimal read-only HDF5 reader: enough to pull float32 datasets out of a Keras .h5 file
// without h5py. Supports superblock v0/v1, v1 object headers (with continuation blocks),
// old-style groups (symbol table + v1 B-tree + local heap), and contiguous or compact
// little-endian float32 (and int64) datasets. Anything else throws instead of guessing.
// Spec: https://docs.hdfgroup.org/hdf5/latest/_f_m_t3.html

export function readH5(buffer) {
  const buf = buffer instanceof ArrayBuffer ? buffer : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  const sig = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];
  sig.forEach((b, i) => { if (u8[i] !== b) throw new Error('not an HDF5 file'); });
  const version = u8[8];
  if (version > 1) throw new Error(`unsupported superblock version ${version}`);
  const O = u8[13], L = u8[14];
  if (O !== 8 || L !== 8) throw new Error('only 8-byte offsets/lengths supported');
  const u64 = (p) => { const lo = dv.getUint32(p, true), hi = dv.getUint32(p + 4, true); return hi * 2 ** 32 + lo; };
  const ascii = (p, n) => String.fromCharCode(...u8.subarray(p, p + n));
  const cstr = (p) => { let e = p; while (u8[e]) e++; return ascii(p, e - p); };
  const rootEntry = 24 + 4 * O + (version === 1 ? 4 : 0);

  function messages(addr) {
    if (u8[addr] !== 1) throw new Error(`unsupported object header version ${u8[addr]} at ${addr}`);
    const n = dv.getUint16(addr + 2, true);
    const size = dv.getUint32(addr + 8, true);
    const out = [];
    const blocks = [[addr + 16, size]];
    while (blocks.length && out.length < n) {
      const [start, len] = blocks.shift();
      let p = start;
      while (p + 8 <= start + len && out.length < n) {
        const type = dv.getUint16(p, true), msize = dv.getUint16(p + 2, true);
        const body = p + 8;
        if (type === 0x10) blocks.push([u64(body), u64(body + O)]);
        out.push({ type, body, size: msize });
        p = body + msize;
      }
    }
    return out;
  }

  function groupLinks(btree, heap) {
    if (ascii(heap, 4) !== 'HEAP') throw new Error('bad local heap');
    const data = u64(heap + 8 + 2 * L);
    const links = [];
    const walk = (node) => {
      if (ascii(node, 4) !== 'TREE') throw new Error('bad B-tree node');
      const level = u8[node + 5], used = dv.getUint16(node + 6, true);
      let p = node + 8 + 2 * O + L; // skip key 0
      for (let i = 0; i < used; i++) {
        const child = u64(p);
        p += O + L;
        if (level > 0) { walk(child); continue; }
        if (ascii(child, 4) !== 'SNOD') throw new Error('bad symbol node');
        const nsym = dv.getUint16(child + 6, true);
        for (let s = 0; s < nsym; s++) {
          const e = child + 8 + s * (2 * O + 24);
          links.push({ name: cstr(data + u64(e)), addr: u64(e + O) });
        }
      }
    };
    walk(btree);
    return links;
  }

  function dataset(msgs) {
    const space = msgs.find((m) => m.type === 0x1), dtype = msgs.find((m) => m.type === 0x3), layout = msgs.find((m) => m.type === 0x8);
    if (!space || !dtype || !layout) return null;
    const sv = u8[space.body], rank = u8[space.body + 1];
    const dimStart = space.body + (sv === 1 ? 8 : 4);
    const shape = Array.from({ length: rank }, (_, i) => u64(dimStart + i * L));
    const cls = u8[dtype.body] & 0x0f, bits0 = u8[dtype.body + 1], esize = dv.getUint32(dtype.body + 4, true);
    const lv = u8[layout.body];
    let addr, nbytes, lclass;
    if (lv === 3) {
      lclass = u8[layout.body + 1];
      if (lclass === 1) { addr = u64(layout.body + 2); nbytes = u64(layout.body + 2 + O); }
      else if (lclass === 0) { nbytes = dv.getUint16(layout.body + 2, true); addr = layout.body + 4; }
    } else if (lv === 1 || lv === 2) {
      const dims = u8[layout.body + 1];
      lclass = u8[layout.body + 2];
      if (lclass === 1) { addr = u64(layout.body + 8); nbytes = esize * shape.reduce((a, b) => a * b, 1); }
      else if (lclass === 0) { const q = layout.body + 8 + dims * 4; nbytes = dv.getUint32(q, true); addr = q + 4; }
    }
    const count = shape.reduce((a, b) => a * b, 1);
    const info = { shape, dtypeClass: cls, elementSize: esize, layout: lclass, offset: addr, bytes: nbytes };
    if (cls === 1 && esize === 4 && !(bits0 & 1) && (lclass === 0 || lclass === 1) && addr !== undefined) {
      if (nbytes < count * 4) throw new Error('dataset truncated');
      info.data = new Float32Array(buf.slice(addr, addr + count * 4));
    }
    if (cls === 0 && esize === 8 && !(bits0 & 1) && (lclass === 0 || lclass === 1) && addr !== undefined) {
      const signed = (bits0 & 8) !== 0;
      info.data = Array.from({ length: count }, (_, i) => Number(signed ? dv.getBigInt64(addr + 8 * i, true) : dv.getBigUint64(addr + 8 * i, true)));
    }
    return info;
  }

  const datasets = {};
  const visit = (addr, path, seen) => {
    if (seen.has(addr)) return;
    seen.add(addr);
    const msgs = messages(addr);
    const st = msgs.find((m) => m.type === 0x11);
    if (st) {
      for (const link of groupLinks(u64(st.body), u64(st.body + O))) visit(link.addr, path ? `${path}/${link.name}` : link.name, seen);
      return;
    }
    const d = dataset(msgs);
    if (d) datasets[path] = d;
  };
  visit(u64(rootEntry + O), '', new Set());
  return datasets;
}
