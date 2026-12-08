/**
 * The audition gate: does a candidate still sound like the approved voice?
 *
 * Calibrated on 2026-11-21, when mlx-audio 0.6.7 passed WER, speed, spectral
 * centroid and loudness checks but Keegan rejected fig_warm_deadpan as "too
 * cute, anime sounding". The measurable signature was pitch: median F0 up
 * 18-72 Hz on 5 of 8 lines and higher peaks. Passing this gate is necessary,
 * not sufficient; Keegan's ear is the final check for any voice change.
 */
export type LineMetrics = {
  line: string
  median_f0: number
  p90_f0: number
  voiced_frames: number
  seconds: number
  rtf: number
  wer: number
}

export type Audition = { voice: string; server?: string; mlx_audio?: string; created_at?: string; lines: LineMetrics[] }

export const LIMITS = {
  /** Median pitch rise (Hz) that counts as a higher line. */
  medianRiseHz: 10,
  /** How many lines may rise that much before the voice counts as shifted up. */
  maxRisenLines: 4,
  /** Rise (Hz) in the mean of per-line p90 pitch. */
  meanP90RiseHz: 15,
  /** Rise in mean word error rate. */
  meanWerRise: 0.05,
}

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / (xs.length || 1)

export function compare(baseline: Audition, candidate: Audition, limits = LIMITS) {
  const failures: string[] = []
  const notes: string[] = []
  if (baseline.voice !== candidate.voice) failures.push(`voice differs: baseline ${baseline.voice}, candidate ${candidate.voice}`)
  const byLine = new Map(baseline.lines.map((l) => [l.line, l]))
  const pairs = candidate.lines.flatMap((c) => (byLine.has(c.line) ? [[byLine.get(c.line)!, c] as const] : []))
  if (pairs.length !== baseline.lines.length) failures.push(`lines differ from the baseline (${pairs.length} of ${baseline.lines.length} matched)`)

  const risen = pairs.filter(([b, c]) => c.median_f0 - b.median_f0 > limits.medianRiseHz)
  const shift = Math.round(mean(pairs.map(([b, c]) => c.median_f0 - b.median_f0)))
  if (risen.length > limits.maxRisenLines)
    failures.push(`pitch higher on ${risen.length} of ${pairs.length} lines (> +${limits.medianRiseHz} Hz each; mean shift ${shift >= 0 ? "+" : ""}${shift} Hz)`)
  const p90Rise = Math.round(mean(pairs.map(([, c]) => c.p90_f0)) - mean(pairs.map(([b]) => b.p90_f0)))
  if (p90Rise > limits.meanP90RiseHz) failures.push(`pitch peaks higher: mean p90 +${p90Rise} Hz (limit +${limits.meanP90RiseHz})`)
  const werRise = +(mean(pairs.map(([, c]) => c.wer)) - mean(pairs.map(([b]) => b.wer))).toFixed(3)
  if (werRise > limits.meanWerRise) failures.push(`intelligibility worse: mean WER +${werRise} (limit +${limits.meanWerRise})`)

  notes.push(`median pitch shift ${shift >= 0 ? "+" : ""}${shift} Hz, lines risen ${risen.length}/${pairs.length}, p90 shift ${p90Rise >= 0 ? "+" : ""}${p90Rise} Hz, WER shift ${werRise >= 0 ? "+" : ""}${werRise}`)
  const timed = pairs.filter(([, c]) => c.rtf > 0)
  if (timed.length) notes.push(`real-time factor ${mean(timed.map(([b]) => b.rtf)).toFixed(2)} -> ${mean(timed.map(([, c]) => c.rtf)).toFixed(2)}`)
  return { pass: failures.length === 0, failures, notes }
}
