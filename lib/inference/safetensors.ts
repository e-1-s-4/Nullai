/**
 * Safetensors random-access parser.
 * Reads header + individual tensor slices without loading the entire 578 MB file into JS heap.
 */

export type SafetensorDtype = 'F32' | 'F16' | 'BF16' | 'I64' | 'I32' | 'U8';

export interface TensorMeta {
  dtype: SafetensorDtype;
  shape: number[];
  data_offsets: [number, number];
}

export interface RandomAccessSource {
  readonly byteLength: number;
  readBytes(offset: number, length: number): Promise<Uint8Array> | Uint8Array;
}

export class ArrayBufferSource implements RandomAccessSource {
  private readonly view: Uint8Array;
  public readonly byteLength: number;

  constructor(buffer: ArrayBuffer | Uint8Array) {
    this.view = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    this.byteLength = this.view.byteLength;
  }

  readBytes(offset: number, length: number): Uint8Array {
    return this.view.subarray(offset, offset + length);
  }
}

export class SafetensorsFile {
  public readonly headerLength: number;
  public readonly dataStart: number;
  public readonly tensors: Record<string, TensorMeta>;
  private readonly source: RandomAccessSource;

  private constructor(
    source: RandomAccessSource,
    headerLength: number,
    tensors: Record<string, TensorMeta>
  ) {
    this.source = source;
    this.headerLength = headerLength;
    this.dataStart = 8 + headerLength;
    this.tensors = tensors;
  }

  public static async open(source: RandomAccessSource): Promise<SafetensorsFile> {
    if (source.byteLength < 8) {
      throw new Error(`Invalid safetensors file: size ${source.byteLength} < 8 bytes`);
    }
    const prefix = await source.readBytes(0, 8);
    const view = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength);
    const lo = view.getUint32(0, true);
    const hi = view.getUint32(4, true);
    if (hi !== 0 || lo > 64 * 1024 * 1024) {
      throw new Error(`Invalid safetensors header length: lo=${lo}, hi=${hi}`);
    }
    const headerLength = lo;
    const headerBytes = await source.readBytes(8, headerLength);
    const headerJson = new TextDecoder('utf-8').decode(headerBytes);
    const parsed = JSON.parse(headerJson) as Record<string, unknown>;
    const tensors: Record<string, TensorMeta> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (k === '__metadata__' || k === '__proto__' || k === 'constructor' || k === 'prototype') continue;
      tensors[k] = v as TensorMeta;
    }
    return new SafetensorsFile(source, headerLength, tensors);
  }

  public getMeta(name: string): TensorMeta {
    const meta = this.tensors[name];
    if (!meta) {
      throw new Error(`Missing tensor in safetensors: ${name}`);
    }
    return meta;
  }

  public async readTensorRaw(name: string): Promise<Uint8Array> {
    const meta = this.getMeta(name);
    const [start, end] = meta.data_offsets;
    if (
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      start < 0 ||
      end < start
    ) {
      throw new Error(`Invalid tensor data_offsets for ${name}: [${start}, ${end}]`);
    }
    const len = end - start;
    const absOffset = this.dataStart + start;
    if (absOffset + len > this.source.byteLength) {
      throw new Error(
        `Tensor ${name} out of bounds: ${absOffset}+${len} > ${this.source.byteLength}`
      );
    }
    return this.source.readBytes(absOffset, len);
  }

  public async readFloat32(name: string): Promise<Float32Array> {
    const meta = this.getMeta(name);
    if (meta.dtype !== 'F32') {
      throw new Error(`Expected F32 for ${name}, got ${meta.dtype}`);
    }
    const raw = await this.readTensorRaw(name);
    // Ensure 4-byte aligned copy for Float32Array
    if (raw.byteOffset % 4 === 0 && raw.byteLength === raw.buffer.byteLength) {
      return new Float32Array(raw.buffer);
    }
    const copy = new Uint8Array(raw.byteLength);
    copy.set(raw);
    return new Float32Array(copy.buffer);
  }

  public async readInt32(name: string): Promise<Int32Array> {
    const meta = this.getMeta(name);
    if (meta.dtype !== 'I32') {
      throw new Error(`Expected I32 for ${name}, got ${meta.dtype}`);
    }
    const raw = await this.readTensorRaw(name);
    if (raw.byteOffset % 4 === 0 && raw.byteLength === raw.buffer.byteLength) {
      return new Int32Array(raw.buffer);
    }
    const copy = new Uint8Array(raw.byteLength);
    copy.set(raw);
    return new Int32Array(copy.buffer);
  }

  public async readInt64AsBigInt(name: string): Promise<BigInt64Array> {
    const meta = this.getMeta(name);
    if (meta.dtype !== 'I64') {
      throw new Error(`Expected I64 for ${name}, got ${meta.dtype}`);
    }
    const raw = await this.readTensorRaw(name);
    if (raw.byteOffset % 8 === 0 && raw.byteLength === raw.buffer.byteLength) {
      return new BigInt64Array(raw.buffer);
    }
    const copy = new Uint8Array(raw.byteLength);
    copy.set(raw);
    return new BigInt64Array(copy.buffer);
  }

  public async readInt64AsUint32(name: string): Promise<Uint32Array> {
    const i64 = await this.readInt64AsBigInt(name);
    const out = new Uint32Array(i64.length);
    for (let i = 0; i < i64.length; i++) {
      out[i] = Number(i64[i]);
    }
    return out;
  }
}
