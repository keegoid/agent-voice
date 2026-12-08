import { describe, expect, test, beforeEach } from "bun:test"
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { PATCHES, applyEdit, register, run } from "./voice-patches"

// Minimal stand-ins for the upstream LifeOS files: only the anchored lines matter.
const PRISTINE: Record<string, string> = {
  "LIFEOS/PULSE/endpoint.ts": `/** endpoint */\nexport const PULSE_BASE = process.env.PULSE_URL ?? "http://127.0.0.1:31337"\n`,
  "hooks/PromptProcessing.hook.ts": `import { isDesktopChannel } from './lib/notification-channel';\nimport { PULSE_BASE } from '../LIFEOS/PULSE/endpoint';\nawait fetch(\`\${PULSE_BASE}/notify\`, {});\nconst other = \`\${PULSE_BASE}/api\`;\n`,
  "hooks/EventLogger.hook.ts": `import { PULSE_BASE } from '../LIFEOS/PULSE/endpoint';\npost: (message) => postIntentVoice(PULSE_BASE, message),\n`,
  "hooks/handlers/VoiceNotification.ts": `import { PULSE_BASE } from '../../LIFEOS/PULSE/endpoint';\nconst response = await fetch(\`\${PULSE_BASE}/notify\`, {});\n`,
  "hooks/VoiceMode.hook.ts": `import { PULSE_BASE } from "../LIFEOS/PULSE/endpoint";\nconst stop = () => fetch(\`\${PULSE_BASE}/voice/stop\`, {});\n`,
  "LIFEOS/TOOLS/lifeos.ts": `import { PULSE_BASE } from "../PULSE/endpoint";\nasync function notifyVoice(message: string) {\n  // Fire and forget\n  const identity = await getIdentity();\n}\n`,
}

let root: string
const write = (rel: string, text: string) => { mkdirSync(dirname(join(root, rel)), { recursive: true }); writeFileSync(join(root, rel), text) }
const read = (rel: string) => readFileSync(join(root, rel), "utf8")

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "voice-patches-"))
  for (const [rel, text] of Object.entries(PRISTINE)) write(rel, text)
})

describe("apply", () => {
  test("patches every pristine file and leaves unrelated lines alone", () => {
    const out = run(root, { write: true })
    expect(out.map((s) => s.state)).toEqual(PATCHES.map(() => "patched"))
    const pp = read("hooks/PromptProcessing.hook.ts")
    expect(pp).toContain("import { PULSE_BASE, VOICE_BASE } from '../LIFEOS/PULSE/endpoint';")
    expect(pp).toContain("${VOICE_BASE}/notify")
    expect(pp).toContain("const other = `${PULSE_BASE}/api`;") // non-voice use untouched
    expect(read("hooks/VoiceMode.hook.ts")).toContain('import { PULSE_BASE, VOICE_BASE } from "../LIFEOS/PULSE/endpoint";')
    expect(read("LIFEOS/PULSE/endpoint.ts")).toContain("export const VOICE_BASE = process.env.LIFEOS_VOICE_URL ?? PULSE_BASE")
    const launcher = read("LIFEOS/TOOLS/lifeos.ts")
    expect(launcher.indexOf("${voiceBase}/notify")).toBeGreaterThan(launcher.indexOf("async function notifyVoice"))
    expect(launcher.indexOf("${voiceBase}/notify")).toBeLessThan(launcher.indexOf("// Fire and forget"))
  })

  test("is idempotent: a second run is byte-identical and reports applied", () => {
    run(root, { write: true })
    const before = Object.keys(PRISTINE).map(read)
    const out = run(root, { write: true })
    expect(out.every((s) => s.state === "applied")).toBe(true)
    expect(Object.keys(PRISTINE).map(read)).toEqual(before)
  })

  test("dry run plans but writes nothing", () => {
    const out = run(root, { write: false })
    expect(out.every((s) => s.state === "would-patch")).toBe(true)
    for (const [rel, text] of Object.entries(PRISTINE)) expect(read(rel)).toBe(text)
  })

  test("a moved anchor refuses the whole file, names it, and changes nothing", () => {
    const drifted = PRISTINE["hooks/VoiceMode.hook.ts"].replace("/voice/stop", "/voice/halt")
    write("hooks/VoiceMode.hook.ts", drifted)
    const out = run(root, { write: true })
    const vm = out.find((s) => s.id === "voice-split:VoiceMode")!
    expect(vm.state).toBe("refused")
    expect(vm.detail).toContain("/voice/stop")
    expect(read("hooks/VoiceMode.hook.ts")).toBe(drifted) // import not half-applied
    expect(out.filter((s) => s.state === "patched")).toHaveLength(PATCHES.length - 1)
  })

  test("an ambiguous anchor refuses rather than guessing", () => {
    write("hooks/handlers/VoiceNotification.ts", PRISTINE["hooks/handlers/VoiceNotification.ts"] + "fetch(`${PULSE_BASE}/notify`)\n")
    expect(run(root, { write: true }).find((s) => s.id === "voice-split:VoiceNotification")!.state).toBe("refused")
  })

  test("a missing file is reported, not created", () => {
    const fresh = mkdtempSync(join(tmpdir(), "voice-patches-empty-"))
    expect(run(fresh, { write: true }).every((s) => s.state === "no-file")).toBe(true)
  })

  test("addImport extends an import that already names other bindings", () => {
    const r = applyEdit(`import { PULSE_BASE, OTHER } from "../PULSE/endpoint";\n`, { kind: "addImport", module: "PULSE/endpoint", name: "VOICE_BASE" })
    expect("text" in r && r.text).toBe(`import { PULSE_BASE, OTHER, VOICE_BASE } from "../PULSE/endpoint";\n`)
  })
})

describe("register", () => {
  test("upserts our entries by id and keeps foreign entries untouched", () => {
    const foreign = { id: "focus-echo:lifeos-launch", file: "LIFEOS/TOOLS/lifeos.ts", description: "x", markers: ["LOCAL PATCH focus-echo"] }
    const stale = { id: "voice-split:endpoint", file: "LIFEOS/PULSE/endpoint.ts", description: "old", markers: ["old"] }
    write("LIFEOS/USER/CONFIG/LocalPatches.json", JSON.stringify({ _docs: "keep me", patches: [foreign, stale] }))
    expect(register(root, { write: true })).toBe(true)
    const doc = JSON.parse(read("LIFEOS/USER/CONFIG/LocalPatches.json"))
    expect(doc._docs).toBe("keep me")
    expect(doc.patches[0]).toEqual(foreign)
    expect(doc.patches.find((p: any) => p.id === "voice-split:endpoint").markers).toEqual(["export const VOICE_BASE", "LIFEOS_VOICE_URL"])
    expect(doc.patches.some((p: any) => p.id === "voice-split:env")).toBe(true)
    expect(register(root, { write: true })).toBe(false) // second run is a no-op
  })
})
