import { expect, test } from "bun:test"
import { compare, type Audition, type LineMetrics } from "./gate"
import { decodeWav, pitchStats, pitchTrack, wer } from "./metrics"

function toneWav(hz: number, secs = 1, rate = 24000): Uint8Array {
  const n = secs * rate, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf), w = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)))
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true)
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true)
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true)
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.round(Math.sin((2 * Math.PI * hz * i) / rate) * 12000), true)
  return new Uint8Array(buf)
}

test("pitch estimator reads a 220 Hz tone as 220 ± 5 Hz", () => {
  const s = pitchStats(decodeWav(toneWav(220)))
  expect(Math.abs(s.median_f0 - 220)).toBeLessThanOrEqual(5)
  expect(s.voiced_frames).toBeGreaterThan(50)
})

test("silence has no voiced frames", () => {
  expect(pitchStats(decodeWav(toneWav(220, 1))).voiced_frames).toBeGreaterThan(0)
  const silent = toneWav(220); silent.fill(0, 44)
  expect(pitchStats(decodeWav(silent)).voiced_frames).toBe(0)
})

test("wer counts word edits against the spoken line", () => {
  expect(wer("Done. Old tabs need one reload.", "Done, old tabs need one reload")).toBe(0)
  expect(wer("old tabs need one reload", "all tabs need one reload")).toBe(0.2)
})

const line = (l: string, median_f0: number, p90_f0 = 350, w = 0): LineMetrics => ({ line: l, median_f0, p90_f0, voiced_frames: 200, seconds: 4, rtf: 0.26, wer: w })
const aud = (lines: LineMetrics[]): Audition => ({ voice: "fig_warm_deadpan", lines })

// Per-line medians measured 2026-11-21: approved mlx-audio 0.5.7 vs rejected 0.6.7 ("too cute").
const OLD = [253, 224, 240, 300, 250, 304, 258, 270]
const OLD_P90 = [353, 333, 308, 400, 338, 375, 387, 369]
const NEW = [255, 279, 312, 247, 316, 273, 276, 300]
const NEW_P90 = [353, 353, 393, 270, 393, 348, 375, 375]
const baseline = aud(OLD.map((f, i) => line(`l${i}`, f, OLD_P90[i])))

test("the rejected 0.6.7 voice fails the gate on pitch", () => {
  const v = compare(baseline, aud(NEW.map((f, i) => line(`l${i}`, f, NEW_P90[i]))))
  expect(v.pass).toBe(false)
  expect(v.failures.join(" ")).toContain("pitch higher on 5 of 8 lines")
})

test("the approved voice passes against itself, and small jitter is tolerated", () => {
  expect(compare(baseline, baseline).pass).toBe(true)
  const jitter = aud(OLD.map((f, i) => line(`l${i}`, f + (i % 2 ? 8 : -6), OLD_P90[i] + 5)))
  expect(compare(baseline, jitter).pass).toBe(true)
})

test("an across-the-board peak rise or worse intelligibility fails", () => {
  expect(compare(baseline, aud(OLD.map((f, i) => line(`l${i}`, f, OLD_P90[i] + 20)))).failures.join(" ")).toContain("peaks higher")
  expect(compare(baseline, aud(OLD.map((f, i) => line(`l${i}`, f, OLD_P90[i], 0.1)))).failures.join(" ")).toContain("intelligibility worse")
})

test("a different line set or voice cannot pass", () => {
  expect(compare(baseline, aud(OLD.map((f, i) => line(`other${i}`, f, OLD_P90[i])))).pass).toBe(false)
  expect(compare(baseline, { ...baseline, voice: "cool_street_deadpan" }).pass).toBe(false)
})

test("pitch analysis refuses a malformed sample rate instead of looping", () => {
  expect(() => pitchTrack({ rate: 0, x: new Float32Array(16000) } as any)).toThrow(/sample rate/)
})
