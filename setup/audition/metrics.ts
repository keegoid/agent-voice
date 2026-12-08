/** Audio metrics for voice auditions: WAV decode, pitch (F0), and word error rate. */
import { readFileSync } from "node:fs"

export type Wav = { rate: number; x: Float32Array }

export function decodeWav(buf: Uint8Array): Wav {
  const v = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const ascii = (o: number) => String.fromCharCode(buf[o], buf[o + 1], buf[o + 2], buf[o + 3])
  if (ascii(0) !== "RIFF" || ascii(8) !== "WAVE") throw new Error("not a WAV file")
  let rate = 0, bits = 0, format = 0, channels = 1
  for (let off = 12; off + 8 <= buf.length; ) {
    const id = ascii(off), size = v.getUint32(off + 4, true), body = off + 8
    if (id === "fmt ") {
      format = v.getUint16(body, true); channels = v.getUint16(body + 2, true)
      rate = v.getUint32(body + 4, true); bits = v.getUint16(body + 14, true)
    } else if (id === "data") {
      const step = (bits / 8) * channels, n = Math.floor(Math.min(size, buf.length - body) / step), x = new Float32Array(n)
      for (let i = 0; i < n; i++) {
        const p = body + i * step
        x[i] = format === 3 ? v.getFloat32(p, true) : bits === 16 ? v.getInt16(p, true) / 32768 : bits === 32 ? v.getInt32(p, true) / 2147483648 : 0
      }
      return { rate, x }
    }
    off = body + size + (size % 2)
  }
  throw new Error("WAV has no data chunk")
}

export const readWav = (path: string) => decodeWav(new Uint8Array(readFileSync(path)))

/** F0 per voiced 40 ms frame (10 ms hop) by normalized autocorrelation, 75-400 Hz. */
export function pitchTrack({ rate, x }: Wav): number[] {
  if (!Number.isFinite(rate) || rate < 8000) throw new Error(`unusable WAV sample rate: ${rate}`)
  const win = Math.round(rate * 0.04), hop = Math.round(rate * 0.01)
  const lo = Math.floor(rate / 400), hi = Math.ceil(rate / 75), out: number[] = []
  for (let s = 0; s + win + hi < x.length; s += hop) {
    let e = 0
    for (let i = 0; i < win; i++) e += x[s + i] * x[s + i]
    if (e / win < 1e-4) continue // silence
    let best = 0, lag = 0
    for (let L = lo; L <= hi; L++) {
      let c = 0
      for (let i = 0; i < win; i++) c += x[s + i] * x[s + i + L]
      if (c > best) { best = c; lag = L }
    }
    if (lag && best / e > 0.5) out.push(rate / lag) // voiced
  }
  return out
}

const quantile = (sorted: number[], q: number) => (sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] : 0)

export function pitchStats(wav: Wav) {
  const f0 = pitchTrack(wav).sort((a, b) => a - b)
  return { median_f0: Math.round(quantile(f0, 0.5)), p90_f0: Math.round(quantile(f0, 0.9)), voiced_frames: f0.length }
}

export const seconds = ({ rate, x }: Wav) => +(x.length / rate).toFixed(2)

const words = (s: string) => s.toLowerCase().replace(/[^a-z0-9' ]+/g, " ").split(/\s+/).filter(Boolean)

/** Word error rate of a transcript against the line that was spoken. */
export function wer(reference: string, hypothesis: string): number {
  const r = words(reference), h = words(hypothesis)
  if (!r.length) return h.length ? 1 : 0
  let prev = Array.from({ length: h.length + 1 }, (_, j) => j)
  for (let i = 1; i <= r.length; i++) {
    const cur = [i]
    for (let j = 1; j <= h.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1))
    prev = cur
  }
  return +(prev[h.length] / r.length).toFixed(3)
}
