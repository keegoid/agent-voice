#!/usr/bin/env bun
/**
 * voice-shim.ts — bridges LifeOS speech to local agent-voice.
 *
 * LifeOS hooks POST /notify to LIFEOS_VOICE_URL (this shim, :31339); Pulse's
 * own voice is Fish-only. Each message is spoken through `agent-speak`, so it
 * shares the voice lock every other agent uses (no overlap with Codex or
 * Hermes), its pronunciation rules, and its default voice.
 *
 * Messages play in arrival order. POST /voice/stop stops what is playing and
 * drops the queue (LifeOS voice mode calls it when the principal starts
 * talking).
 *
 * Installed and kept current by agent-voice-setup (setup.sh). Config via env
 * from the launchd plist: VOICE_SHIM_PORT (31339), AGENT_SPEAK (path),
 * AGENT_VOICE_VOICE (voice name), VOICE_SHIM_LOG_DIR.
 */
import { spawn, type ChildProcess } from "node:child_process"
import { appendFileSync, mkdirSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"

/** Removes performance tags: [direction], [pause], <emphasis>…</emphasis>. Keeps the words. */
export function spokenText(raw: string): string {
  return raw
    .replace(/\[[^\]]*\]/g, " ")
    .replace(/<\/?[a-z][a-z-]*>/gi, "")
    .replace(/\s+/g, " ")
    .trim()
}

/** The shim's own TMPDIR: agent-voice-summary makes its WAV dir here, so stop can tell our audio from other agents'. */
export const SHIM_TMPDIR = join(process.env.AGENT_VOICE_HOME ?? join(homedir(), ".agent-voice"), "lifeos", "tmp")

/** pkill -f pattern for the afplay agent-voice-summary starts on a WAV under tmpDir, and nothing else. */
export function summaryAfplayPattern(tmpDir: string): string {
  const dir = tmpDir.replace(/\/+$/, "").replace(/[.*+?^${}()|[\]\\]/g, (c) => "\\" + c)
  return dir + "/agent-voice-summary\\.[A-Za-z0-9]+/summary\\.wav$"
}

export type Speaker = (text: string) => ChildProcess

export function createShim(opts: { speak: Speaker; log?: (line: string) => void; silence?: () => void }) {
  const log = opts.log ?? (() => {})
  // agent-voice-summary runs afplay in its own session, so ending our process
  // group leaves the audio playing; stop also ends that afplay. Only afplay
  // playing a WAV under the shim's own TMPDIR is stopped, never other agents' audio.
  const stopPattern = summaryAfplayPattern(SHIM_TMPDIR)
  const silence = opts.silence ?? (() => { try { spawn("pkill", ["-f", stopPattern], { stdio: "ignore" }) } catch {} })
  const queue: string[] = []
  let current: ChildProcess | null = null
  let draining = false

  async function drain() {
    if (draining) return
    draining = true
    while (queue.length) {
      const text = queue.shift()!
      await new Promise<void>((resolve) => {
        try {
          current = opts.speak(text)
        } catch (e) {
          log(`ERR spawn ${e}`)
          resolve()
          return
        }
        current.on("exit", () => resolve())
        current.on("error", (e) => { log(`ERR ${e}`); resolve() })
      })
      current = null
    }
    draining = false
  }

  function stop() {
    queue.length = 0
    const c = current
    if (c?.pid) {
      try { process.kill(-c.pid, "SIGTERM") } catch { try { c.kill("SIGTERM") } catch {} }
      silence()
    }
  }

  async function handle(req: Request): Promise<Response> {
    const url = new URL(req.url)
    if (url.pathname === "/health") return Response.json({ ok: true, service: "voice-shim", engine: "agent-voice", queued: queue.length, playing: !!current })
    if (req.method === "POST" && url.pathname === "/voice/stop") {
      stop()
      log("stop")
      return Response.json({ status: "success", message: "Stopped" })
    }
    if (req.method === "POST" && url.pathname.startsWith("/notify")) {
      let message = ""
      try { message = String((await req.json())?.message ?? "") } catch { /* ignore */ }
      const text = spokenText(message)
      if (text) {
        queue.push(text)
        log(`notify: ${text.slice(0, 80)}`)
        void drain()
      }
      return Response.json({ status: "success", message: "Notification sent" })
    }
    return new Response("not found", { status: 404 })
  }

  return { handle, stop, get queued() { return queue.length } }
}

/** Runs agent-speak synchronously in its own process group so /voice/stop can end playback. */
export function agentSpeak(bin: string, voice: string | undefined): Speaker {
  return (text) =>
    spawn(bin, [text], {
      detached: true,
      stdio: "ignore",
      env: {
        ...process.env,
        AGENT_VOICE_SPEAK_SYNC: "1",
        AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS: process.env.AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS ?? "30",
        AGENT_VOICE_SPEAKER_LABEL_ENABLED: "0",
        TMPDIR: SHIM_TMPDIR,
        ...(voice ? { AGENT_VOICE_VOICE: voice } : {}),
      },
    })
}

if (import.meta.main) {
  const port = Number(process.env.VOICE_SHIM_PORT ?? 31339)
  const bin = process.env.AGENT_SPEAK ?? join(homedir(), ".local/bin/agent-speak")
  const voice = process.env.AGENT_VOICE_VOICE || undefined
  const logDir = process.env.VOICE_SHIM_LOG_DIR ?? join(homedir(), ".agent-voice/logs")
  mkdirSync(logDir, { recursive: true })
  mkdirSync(SHIM_TMPDIR, { recursive: true })
  const log = (line: string) => appendFileSync(join(logDir, "voice-shim.log"), `${new Date().toISOString()} ${line}\n`)
  const shim = createShim({ speak: agentSpeak(bin, voice), log })
  Bun.serve({ hostname: "127.0.0.1", port, fetch: shim.handle }) // localhost only
  log(`voice-shim up on :${port} via ${bin} (${voice ?? "agent-speak default"})`)
}
