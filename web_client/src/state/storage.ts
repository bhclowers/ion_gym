// Browser storage, per origin: Source's Simple or Advanced choice, and the
// preferences and layout this browser kept before they moved to the
// engine's preference profiles (read once, to carry them over; store.ts).
// Every read and write is wrapped: storage can be absent, blocked or full,
// and the client then runs on its defaults and says so (the problem is
// returned, never swallowed).

export type StorageResult<T> = { ok: true; value: T } | { ok: false; problem: string };

function storage(): Storage {
  // Accessing window.localStorage itself throws when storage is blocked.
  const s = globalThis.localStorage;
  if (s === undefined || s === null) throw new Error("this browser offers no local storage");
  return s;
}

export function readJson(key: string): StorageResult<unknown | null> {
  try {
    const text = storage().getItem(key);
    if (text === null) return { ok: true, value: null };
    try {
      return { ok: true, value: JSON.parse(text) as unknown };
    } catch (e) {
      return { ok: false, problem: `stored ${key} is not JSON (${String(e)})` };
    }
  } catch (e) {
    return { ok: false, problem: `cannot read ${key} from browser storage (${String(e)})` };
  }
}

export function writeJson(key: string, value: unknown): StorageResult<null> {
  try {
    storage().setItem(key, JSON.stringify(value));
    return { ok: true, value: null };
  } catch (e) {
    return { ok: false, problem: `cannot save ${key} to browser storage (${String(e)})` };
  }
}
