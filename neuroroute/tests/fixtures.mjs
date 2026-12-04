import { readFile } from "node:fs/promises";
import { inflateSync } from "node:zlib";

const assets = new URL("../dist/assets/", import.meta.url);

function paeth(left, above, diagonal) {
  const prediction = left + above - diagonal;
  const distances = [left, above, diagonal].map(value => Math.abs(prediction - value));
  return [left, above, diagonal][distances.indexOf(Math.min(...distances))];
}

// Decode the bundled RGB PNG fixture so the CLI and browser analyze the same input.
function rgbFixture(png) {
  const width = png.readUInt32BE(16);
  const height = png.readUInt32BE(20);
  if (png[24] !== 8 || png[25] !== 2 || png[28] !== 0) throw new Error("Expected an 8-bit non-interlaced RGB PNG.");
  const blocks = [];
  for (let offset = 8; offset < png.length;) {
    const size = png.readUInt32BE(offset);
    if (png.toString("ascii", offset + 4, offset + 8) === "IDAT") blocks.push(png.subarray(offset + 8, offset + 8 + size));
    offset += 12 + size;
  }
  const data = inflateSync(Buffer.concat(blocks));
  const stride = width * 3;
  const decoded = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const start = y * (stride + 1);
    const filter = data[start];
    for (let x = 0; x < stride; x++) {
      const index = y * stride + x;
      const left = x < 3 ? 0 : decoded[index - 3];
      const above = y === 0 ? 0 : decoded[index - stride];
      const diagonal = x < 3 || y === 0 ? 0 : decoded[index - stride - 3];
      const adjustment = [0, left, above, (left + above) >> 1, paeth(left, above, diagonal)][filter];
      decoded[index] = data[start + 1 + x] + adjustment;
    }
  }
  const rgb = [];
  for (let y = 0; y < 36; y++) {
    for (let x = 0; x < 36; x++) {
      const index = Math.floor((y + 0.5) * height / 36) * stride + Math.floor((x + 0.5) * width / 36) * 3;
      rgb.push([...decoded.subarray(index, index + 3)]);
    }
  }
  return { type: "image", width, height, rgb };
}
function sampleFixture(wav) {
  const sampleRate = wav.readUInt32LE(24);
  const sampleCount = wav.readUInt32LE(40) / 2;
  if (wav.readUInt16LE(22) !== 1 || wav.readUInt16LE(34) !== 16) throw new Error("Expected a mono 16-bit PCM fixture.");
  const samples = Float32Array.from({ length: sampleCount }, (_, index) => wav.readInt16LE(44 + index * 2) / 32768);
  return { type: "audio", sampleRate, samples, duration: sampleCount / sampleRate };
}
export async function fixtures() {
  const [png, wav] = await Promise.all([readFile(new URL("blue-sample.png", assets)), readFile(new URL("tone-sample.wav", assets))]);
  return { image: rgbFixture(png), audio: sampleFixture(wav) };
}
