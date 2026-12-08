#!/usr/bin/env bun
/**
 * audition.ts — checks that a TTS change still sounds like the approved voice.
 *
 * Renders a fixed set of lines from an agent-voice server, measures each clip
 * (pitch, length, speed, and Whisper word error rate), and compares the result
 * with the stored baseline for that voice. Exit 1 means the voice moved; exit 0
 * means the numbers held, and the A/B play script it writes is the last step:
 * a voice change ships only after Keegan listens.
 *
 *   bun audition/audition.ts --server http://127.0.0.1:8881 \
 *       [--reference http://127.0.0.1:8880] [--voice fig_warm_deadpan]
 *   bun audition/audition.ts --server http://127.0.0.1:8880 --write-baseline
 *   bun audition/audition.ts --from-clips DIR --label new   (measure saved NN-<label>.wav clips)
 */
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync, chmodSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { compare, type Audition, type LineMetrics } from "./gate"
import { decodeWav, pitchStats, seconds, wer } from "./metrics"

export const LINES = [
  "Done. Old tabs need one reload to pick it up.",
  "Fixed and tested. The bridge survives LifeOS upgrades now.",
  "Nothing to sync. Live agent-voice already has it all, and the rest only touches setup.sh's Claude config.",
  "Pushed and signed. The ISA stays on your machine only.",
  "Commit two b c one e five seven is verified on GitHub, and the pull request has one approval.",
  "Starting the audit of forty seven files. I'll speak again at the boundary, around nine thirty.",
  "Make setup the fix after every upgrade: own the shim, carry the patches, refuse what it doesn't recognize.",
  "Models are current. M L X audio is five hundred seventy six commits behind, with real Qwen fixes worth taking.",
]

const HERE = dirname(new URL(import.meta.url).pathname)
const arg = (name: string, fallback?: string) => {
  const i = process.argv.indexOf(name)
  return i >= 0 ? process.argv[i + 1] : fallback
}
const flag = (name: string) => process.argv.includes(name)

async function speak(server: string, voice: string, line: string): Promise<{ wav: Uint8Array; ms: number }> {
  const t0 = performance.now()
  const res = await fetch(`${server}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: line, voice, response_format: "wav" }),
    signal: AbortSignal.timeout(300_000),
  })
  if (!res.ok) throw new Error(`${server} speech ${res.status}: ${await res.text()}`)
  return { wav: new Uint8Array(await res.arrayBuffer()), ms: performance.now() - t0 }
}

async function transcribe(stt: string, wav: Uint8Array): Promise<string> {
  const form = new FormData()
  form.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav")
  form.append("language", "en")
  const res = await fetch(`${stt}/v1/audio/transcriptions`, { method: "POST", body: form, signal: AbortSignal.timeout(300_000) })
  if (!res.ok) throw new Error(`${stt} transcription ${res.status}`)
  return String((await res.json()).text ?? "").trim()
}

async function measure(wav: Uint8Array, line: string, ms: number, stt: string): Promise<LineMetrics> {
  const decoded = decodeWav(wav)
  const secs = seconds(decoded)
  return { line, ...pitchStats(decoded), seconds: secs, rtf: ms && secs ? +(ms / 1000 / secs).toFixed(2) : 0, wer: wer(line, await transcribe(stt, wav)) }
}

async function render(server: string, stt: string, voice: string, out: string, label: string): Promise<Audition> {
  const lines: LineMetrics[] = []
  for (const [i, line] of LINES.entries()) {
    const { wav, ms } = await speak(server, voice, line)
    writeFileSync(join(out, `${String(i + 1).padStart(2, "0")}-${label}.wav`), wav)
    lines.push(await measure(wav, line, ms, stt))
    process.stderr.write(".")
  }
  process.stderr.write("\n")
  const health = await fetch(`${server}/v1/health`).then((r) => r.json()).catch(() => ({}))
  return { voice, server, mlx_audio: health?.mlx_audio_version, created_at: new Date().toISOString(), lines }
}

async function fromClips(dir: string, label: string, stt: string, voice: string): Promise<Audition> {
  const lines: LineMetrics[] = []
  for (const [i, line] of LINES.entries()) {
    const wav = new Uint8Array(readFileSync(join(dir, `${String(i + 1).padStart(2, "0")}-${label}.wav`)))
    lines.push(await measure(wav, line, 0, stt))
  }
  return { voice, created_at: new Date().toISOString(), lines }
}

// candidate is the clip path for line $i: rendered clips live in out/, --from-clips clips stay where they are.
function writePlayScript(out: string, hasReference: boolean, candidate = '"$i-candidate.wav"'): string {
  const path = join(out, "play.sh")
  const body = hasReference
    ? `for i in 01 02 03 04 05 06 07 08; do say -r 220 "Line $i. A."; afplay "$i-reference.wav"; say -r 220 "B."; afplay ${candidate}; done`
    : `for i in 01 02 03 04 05 06 07 08; do say -r 220 "Line $i."; afplay ${candidate}; done`
  writeFileSync(path, `#!/bin/bash\n# A = current approved voice, B = candidate.\ncd "$(dirname "$0")" || exit 1\n${body}\n`)
  chmodSync(path, 0o755)
  return path
}

async function main() {
  const voice = arg("--voice", "fig_warm_deadpan")!
  const server = arg("--server", "http://127.0.0.1:8880")!
  const stt = arg("--stt", "http://127.0.0.1:8880")!
  const reference = arg("--reference")
  const baselinePath = arg("--baseline", join(HERE, "baselines", `${voice}.json`))!
  const out = arg("--out") ?? mkdtempSync(join(tmpdir(), "audition-"))
  mkdirSync(out, { recursive: true })

  const candidate = flag("--from-clips") ? await fromClips(arg("--from-clips")!, arg("--label", "candidate")!, stt, voice) : await render(server, stt, voice, out, "candidate")
  writeFileSync(join(out, "candidate.json"), JSON.stringify(candidate, null, 2) + "\n")

  if (flag("--write-baseline")) {
    mkdirSync(dirname(baselinePath), { recursive: true })
    writeFileSync(baselinePath, JSON.stringify(candidate, null, 2) + "\n")
    console.log(`Baseline written: ${baselinePath}`)
    return 0
  }
  if (!existsSync(baselinePath)) {
    console.error(`No baseline at ${baselinePath}. Record one from the approved voice with --write-baseline.`)
    return 2
  }
  if (reference) await render(reference, stt, voice, out, "reference")

  const verdict = compare(JSON.parse(readFileSync(baselinePath, "utf8")) as Audition, candidate)
  for (const n of verdict.notes) console.log(`  ${n}`)
  for (const f of verdict.failures) console.log(`  FAIL  ${f}`)
  if (!verdict.pass) {
    console.log(`Audition FAILED: ${voice} no longer matches its approved baseline. Clips: ${out}`)
    return 1
  }
  const clips = flag("--from-clips") ? resolve(arg("--from-clips")!) : undefined
  // Single-quote the clip dir and label for the shell; only "$i" stays live so the loop picks each line.
  const sq = (v: string) => `'${v.replaceAll("'", `'\\''`)}'`
  const candidateClip = clips ? `${sq(clips + "/")}"$i"${sq(`-${arg("--label", "candidate")}.wav`)}` : undefined
  const play = writePlayScript(out, !!reference, candidateClip)
  console.log(`Audition passed the numbers. Final gate is Keegan's ear: ${play}`)
  return 0
}

if (import.meta.main) process.exit(await main())
