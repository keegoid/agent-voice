#!/usr/bin/env bun
/**
 * voice-patches.ts — keeps LifeOS speech routed to local agent-voice across
 * LifeOS upgrades.
 *
 * LifeOS posts spoken output to Pulse, whose voice is Fish-only. The
 * "voice-split" patches send it to VOICE_BASE (LIFEOS_VOICE_URL, the
 * agent-voice shim) instead. An upgrade can overwrite any patched file, so
 * this tool re-applies the patches by anchor:
 *
 *   - a patch whose markers are all present is left alone (idempotent);
 *   - every anchor in a file is validated before that file is written, and an
 *     anchor that is missing or ambiguous refuses the whole file, naming it;
 *   - only the anchored text changes; the rest of the file is byte-identical.
 *
 * It also registers each patch in LIFEOS/USER/CONFIG/LocalPatches.json so
 * LifeOS's UpgradeVerify (check 4) flags a regression after an upgrade.
 *
 * Usage: bun voice-patches.ts <check|apply> [--root DIR] [--dry-run] [--quiet]
 *   check   report each patch; exit 1 on any patch that is not applied
 *   apply   apply what is missing; exit 2 if any file was refused
 */
import { existsSync, readFileSync, writeFileSync, renameSync, mkdirSync } from "node:fs"
import { homedir } from "node:os"
import { dirname, join } from "node:path"

export type Edit =
  | { kind: "addImport"; module: string; name: string }
  | { kind: "replace"; find: string; replace: string }
  | { kind: "insertAfterLine"; line: string; text: string }

export type Patch = {
  id: string
  file: string
  description: string
  markers: string[]
  edits: Edit[]
}

const GREETING = [
  "  // LOCAL PATCH (agent-voice-setup): greeting goes to the voice shim like the closers; Pulse voice is Fish-only and silent here.",
  "  // The launcher runs in the user's shell, before Claude Code applies settings.json `env`,",
  "  // so LIFEOS_VOICE_URL is usually unset here; read it from settings.json instead.",
  "  let voiceBase = VOICE_BASE;",
  "  if (voiceBase === PULSE_BASE) {",
  "    try {",
  '      const s = JSON.parse(readFileSync(join(getClaudeDir(), "settings.json"), "utf-8"));',
  "      const u = s?.env?.LIFEOS_VOICE_URL;",
  '      if (typeof u === "string" && u.trim()) voiceBase = u.trim();',
  "    } catch {}",
  "  }",
  "  if (voiceBase !== PULSE_BASE) {",
  "    fetch(`${voiceBase}/notify`, {",
  '      method: "POST",',
  '      headers: { "Content-Type": "application/json" },',
  "      body: JSON.stringify({ message }),",
  "      signal: AbortSignal.timeout(10000),",
  "    }).catch(() => {});",
  "    return;",
  "  }",
].join("\n")

const VOICE_BASE_DECL = [
  "",
  "// LOCAL PATCH (agent-voice-setup): spoken output goes to com.keegoid.voice-shim",
  "// (-> agent-voice :8880), not Pulse, whose voice is Fish-only. Unset = Pulse.",
  "// Re-apply after a LifeOS upgrade with: setup.sh --lifeos-only",
  "export const VOICE_BASE = process.env.LIFEOS_VOICE_URL ?? PULSE_BASE",
].join("\n")

const BACKUP = "~/.agent-voice/backups/ (per setup run)"

export const PATCHES: Patch[] = [
  {
    id: "voice-split:endpoint",
    file: "LIFEOS/PULSE/endpoint.ts",
    description: "export VOICE_BASE (LIFEOS_VOICE_URL, falls back to PULSE_BASE)",
    markers: ["export const VOICE_BASE", "LIFEOS_VOICE_URL"],
    edits: [{ kind: "insertAfterLine", line: "export const PULSE_BASE = ", text: VOICE_BASE_DECL }],
  },
  {
    id: "voice-split:PromptProcessing",
    file: "hooks/PromptProcessing.hook.ts",
    description: "/notify via VOICE_BASE",
    markers: ["${VOICE_BASE}/notify"],
    edits: [
      { kind: "addImport", module: "PULSE/endpoint", name: "VOICE_BASE" },
      { kind: "replace", find: "${PULSE_BASE}/notify", replace: "${VOICE_BASE}/notify" },
    ],
  },
  {
    id: "voice-split:EventLogger",
    file: "hooks/EventLogger.hook.ts",
    description: "intent voice via VOICE_BASE",
    markers: ["postIntentVoice(VOICE_BASE"],
    edits: [
      { kind: "addImport", module: "PULSE/endpoint", name: "VOICE_BASE" },
      { kind: "replace", find: "postIntentVoice(PULSE_BASE", replace: "postIntentVoice(VOICE_BASE" },
    ],
  },
  {
    id: "voice-split:VoiceNotification",
    file: "hooks/handlers/VoiceNotification.ts",
    description: "/notify via VOICE_BASE",
    markers: ["${VOICE_BASE}/notify"],
    edits: [
      { kind: "addImport", module: "PULSE/endpoint", name: "VOICE_BASE" },
      { kind: "replace", find: "${PULSE_BASE}/notify", replace: "${VOICE_BASE}/notify" },
    ],
  },
  {
    id: "voice-split:VoiceMode",
    file: "hooks/VoiceMode.hook.ts",
    description: "/voice/stop via VOICE_BASE",
    markers: ["${VOICE_BASE}/voice/stop"],
    edits: [
      { kind: "addImport", module: "PULSE/endpoint", name: "VOICE_BASE" },
      { kind: "replace", find: "${PULSE_BASE}/voice/stop", replace: "${VOICE_BASE}/voice/stop" },
    ],
  },
  {
    id: "voice-split:lifeos-greeting",
    file: "LIFEOS/TOOLS/lifeos.ts",
    description: "startup catchphrase via VOICE_BASE shim",
    markers: ["${voiceBase}/notify", "LIFEOS_VOICE_URL"],
    edits: [
      { kind: "addImport", module: "PULSE/endpoint", name: "VOICE_BASE" },
      { kind: "insertAfterLine", line: "async function notifyVoice(message: string) {", text: GREETING },
    ],
  },
]

/** settings.json is merged by setup.sh with jq; this entry only lets UpgradeVerify see it. */
export const SETTINGS_ENTRY = {
  id: "voice-split:env",
  file: "settings.json",
  description: "LIFEOS_VOICE_URL points at the shim (written by agent-voice-setup)",
  markers: ["LIFEOS_VOICE_URL", "31339"],
}

const count = (hay: string, needle: string) => (needle ? hay.split(needle).length - 1 : 0)

const IMPORT_RE = /import \{([^}]*)\} from (['"])([^'"]*)\2;?/g

/** Applies one edit to text, or returns an error. Never partially applies. */
export function applyEdit(text: string, edit: Edit): { text: string } | { error: string } {
  switch (edit.kind) {
    case "addImport": {
      const hits = [...text.matchAll(IMPORT_RE)].filter((m) => m[3].endsWith(edit.module))
      if (hits.length !== 1) return { error: `import from '…${edit.module}' found ${hits.length} times (need 1)` }
      const m = hits[0]
      const names = m[1].split(",").map((s) => s.trim()).filter(Boolean)
      if (names.includes(edit.name)) return { text }
      const updated = m[0].replace(`{${m[1]}}`, `{ ${[...names, edit.name].join(", ")} }`)
      return { text: text.slice(0, m.index!) + updated + text.slice(m.index! + m[0].length) }
    }
    case "replace": {
      if (count(text, edit.find) === 0 && count(text, edit.replace) >= 1) return { text }
      const n = count(text, edit.find)
      if (n !== 1) return { error: `"${edit.find}" found ${n} times (need 1)` }
      return { text: text.replace(edit.find, () => edit.replace) }
    }
    case "insertAfterLine": {
      if (text.includes(edit.text)) return { text }
      const lines = text.split("\n")
      const idx = lines.flatMap((l, i) => (l.startsWith(edit.line) ? [i] : []))
      if (idx.length !== 1) return { error: `line starting "${edit.line}" found ${idx.length} times (need 1)` }
      lines.splice(idx[0] + 1, 0, ...edit.text.split("\n"))
      return { text: lines.join("\n") }
    }
  }
}

export type Status = { id: string; file: string; state: "applied" | "missing" | "refused" | "patched" | "would-patch" | "no-file"; detail?: string }

export function isApplied(text: string, p: Pick<Patch, "markers">) {
  return p.markers.every((m) => text.includes(m))
}

/** Plans (and with write=true performs) every patch. Files are grouped so one refusal leaves the file untouched. */
export function run(root: string, opts: { write: boolean; patches?: Patch[] }): Status[] {
  const patches = opts.patches ?? PATCHES
  const out: Status[] = []
  const byFile = new Map<string, Patch[]>()
  for (const p of patches) byFile.set(p.file, [...(byFile.get(p.file) ?? []), p])

  for (const [file, group] of byFile) {
    const path = join(root, file)
    if (!existsSync(path)) {
      for (const p of group) out.push({ id: p.id, file, state: "no-file" })
      continue
    }
    const original = readFileSync(path, "utf8")
    let text = original
    const pending: Patch[] = []
    let refusal: string | undefined
    for (const p of group) {
      if (isApplied(text, p)) { out.push({ id: p.id, file, state: "applied" }); continue }
      for (const e of p.edits) {
        const r = applyEdit(text, e)
        if ("error" in r) { refusal = `${p.id}: ${r.error}`; break }
        text = r.text
      }
      if (refusal) break
      if (!isApplied(text, p)) { refusal = `${p.id}: edits ran but markers still missing`; break }
      pending.push(p)
    }
    if (refusal) {
      for (const p of group) if (!out.some((s) => s.id === p.id)) out.push({ id: p.id, file, state: "refused", detail: refusal })
      continue
    }
    if (pending.length && opts.write) {
      const tmp = `${path}.agent-voice-setup.tmp`
      writeFileSync(tmp, text)
      renameSync(tmp, path)
    }
    for (const p of pending) out.push({ id: p.id, file, state: opts.write ? "patched" : "would-patch" })
  }
  return out
}

/** Upserts our entries into LocalPatches.json by id, leaving every other entry as it was. */
export function register(root: string, opts: { write: boolean }): boolean {
  const reg = join(root, "LIFEOS/USER/CONFIG/LocalPatches.json")
  const doc = existsSync(reg) ? JSON.parse(readFileSync(reg, "utf8")) : { patches: [] }
  const list: any[] = Array.isArray(doc.patches) ? doc.patches : []
  const ours = [...PATCHES.map(({ id, file, description, markers }) => ({ id, file, description, markers, backup: BACKUP })), { ...SETTINGS_ENTRY, backup: BACKUP }]
  let changed = false
  for (const entry of ours) {
    const i = list.findIndex((e) => e?.id === entry.id)
    if (i === -1) { list.push(entry); changed = true; continue }
    if (JSON.stringify(list[i]) !== JSON.stringify(entry)) { list[i] = entry; changed = true }
  }
  if (changed && opts.write) {
    doc.patches = list
    mkdirSync(dirname(reg), { recursive: true })
    const tmp = `${reg}.agent-voice-setup.tmp`
    writeFileSync(tmp, JSON.stringify(doc, null, 2) + "\n")
    renameSync(tmp, reg)
  }
  return changed
}

function main(argv: string[]) {
  const cmd = argv[0]
  const flag = (n: string) => argv.includes(n)
  const rootIdx = argv.indexOf("--root")
  const root = rootIdx >= 0 ? argv[rootIdx + 1] : process.env.CLAUDE_CONFIG_DIR ?? join(homedir(), ".claude")
  const quiet = flag("--quiet")
  if (cmd !== "check" && cmd !== "apply") {
    console.error("usage: voice-patches.ts <check|apply> [--root DIR] [--dry-run] [--quiet]")
    process.exit(64)
  }
  const write = cmd === "apply" && !flag("--dry-run")
  const statuses = run(root, { write: cmd === "apply" && write })
  if (cmd === "check") for (const s of statuses) if (s.state === "would-patch") s.state = "missing"
  const regChanged = cmd === "apply" ? register(root, { write }) : false

  const bad = statuses.filter((s) => s.state !== "applied" && s.state !== "patched" && s.state !== "would-patch")
  for (const s of statuses) {
    if (quiet && (s.state === "applied")) continue
    console.log(`  ${s.state.toUpperCase().padEnd(11)} ${s.id}  ${s.file}${s.detail ? `  (${s.detail})` : ""}`)
  }
  if (cmd === "apply" && regChanged) console.log(`  ${write ? "REGISTERED" : "WOULD-REGISTER"}  LIFEOS/USER/CONFIG/LocalPatches.json`)
  if (!quiet || bad.length) console.log(`Summary: ${statuses.length} voice patches, ${bad.length} not applied`)
  if (bad.some((s) => s.state === "refused" || s.state === "no-file")) process.exit(2)
  if (bad.length) process.exit(1)
}

if (import.meta.main) main(process.argv.slice(2))
