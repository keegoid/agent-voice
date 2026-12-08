import { expect, test } from "bun:test"
import { spawn } from "node:child_process"
import { createShim, spokenText, summaryAfplayPattern } from "./voice-shim"

const post = (path: string, body?: unknown) =>
  new Request(`http://127.0.0.1${path}`, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) })

test("spokenText drops performance tags and keeps the words", () => {
  expect(spokenText("[dry] Yes, it <emphasis>can</emphasis> detect it. [pause] Done.")).toBe("Yes, it can detect it. Done.")
  expect(spokenText("[🎯 focused]")).toBe("")
})

test("messages play one at a time, in arrival order", async () => {
  const played: string[] = []
  let active = 0, maxActive = 0
  const shim = createShim({
    speak: (text) => {
      played.push(text); active++; maxActive = Math.max(maxActive, active)
      const p = spawn("sleep", ["0.05"])
      p.on("exit", () => active--)
      return p
    },
  })
  for (const m of ["one", "two", "three"]) await shim.handle(post("/notify", { message: m }))
  await Bun.sleep(400)
  expect(played).toEqual(["one", "two", "three"])
  expect(maxActive).toBe(1)
})

test("/voice/stop ends playback, silences audio, and drops the queue", async () => {
  const played: string[] = []
  let silenced = 0
  const shim = createShim({
    speak: (text) => { played.push(text); return spawn("sleep", ["5"], { detached: true }) },
    silence: () => { silenced++ },
  })
  await shim.handle(post("/notify", { message: "long one" }))
  await shim.handle(post("/notify", { message: "never" }))
  const started = Date.now()
  const res = await shim.handle(post("/voice/stop"))
  expect(res.status).toBe(200)
  await Bun.sleep(150)
  expect(played).toEqual(["long one"])
  expect(shim.queued).toBe(0)
  expect(silenced).toBe(1)
  expect(Date.now() - started).toBeLessThan(2000)
})

test("empty or tag-only messages are accepted but not spoken", async () => {
  const played: string[] = []
  const shim = createShim({ speak: (t) => { played.push(t); return spawn("true") } })
  expect((await shim.handle(post("/notify", { message: "[pause]" }))).status).toBe(200)
  expect((await shim.handle(post("/notify", "not json"))).status).toBe(200)
  await Bun.sleep(50)
  expect(played).toEqual([])
})

test("health reports the engine; unknown paths 404", async () => {
  const shim = createShim({ speak: () => spawn("true") })
  expect(await (await shim.handle(new Request("http://127.0.0.1/health"))).json()).toMatchObject({ ok: true, engine: "agent-voice" })
  expect((await shim.handle(new Request("http://127.0.0.1/nope"))).status).toBe(404)
})

test("stop only targets afplay under the shim's own TMPDIR", () => {
  const re = new RegExp(summaryAfplayPattern("/Users/me/.agent-voice/lifeos/tmp/"))
  expect(re.test("/usr/bin/afplay /Users/me/.agent-voice/lifeos/tmp/agent-voice-summary.Ab12Cd/summary.wav")).toBe(true)
  expect(re.test("/usr/bin/afplay /var/folders/xz/T/agent-voice-summary.Ab12Cd/summary.wav")).toBe(false)
  expect(re.test("/usr/bin/afplay /Users/me/Music/song.mp3")).toBe(false)
  expect(new RegExp(summaryAfplayPattern("/tmp/a.b(c)")).test("afplay /tmp/a.b(c)/agent-voice-summary.X1/summary.wav")).toBe(true)
  expect(new RegExp(summaryAfplayPattern("/tmp/a.b(c)")).test("afplay /tmp/aXb(c)/agent-voice-summary.X1/summary.wav")).toBe(false)
})
