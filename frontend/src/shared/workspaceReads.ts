import { readPollingJson } from './annotationDisplay.ts'

// Tab-local display reads only. Component cancellation detaches the consumer
// while a bounded HTTP request can finish for the next visit to the same URL.
type Entry = { value?: unknown; saved: number; pending?: Promise<unknown> }
const entries = new Map<string, Entry>()

export function workspaceSnapshot<T>(key: string): T | undefined {
  const entry = entries.get(key)
  if (entry && Date.now() - entry.saved < 60000) return entry.value as T
}

export async function readWorkspaceJson<T>(url: string, freshMs: number, key = url): Promise<T> {
  let entry = entries.get(key)
  if (entry?.pending) return entry.pending as Promise<T>
  if (entry?.value !== undefined && Date.now() - entry.saved < freshMs) return entry.value as T
  entry ??= { saved: 0 }
  const current = entry
  entries.delete(key)
  entries.set(key, current)
  if (entries.size > 10) entries.delete(entries.keys().next().value!)
  current.pending = readPollingJson(url, new AbortController().signal, 30000).then(value => {
    current.value = value
    current.saved = Date.now()
    return value
  }).finally(() => { current.pending = undefined })
  return current.pending as Promise<T>
}

export function invalidateWorkspaceReads() {
  entries.clear()
}

export async function workspaceMutation(url: string, options: RequestInit) {
  invalidateWorkspaceReads()
  try { return await fetch(url, options) }
  finally { invalidateWorkspaceReads() }
}
